# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The TensorPack layer-view machinery — slicing derived from pack geometry.

The leading-dim-stacked ABI tensors *are* the materialized tensor pack: a
stacks pack (``AttnStacks`` & co.) groups the stacked params, and one
layer's operands are the per-field ``pl.slice`` views. This module derives
those slice statements from the pack declarations instead of hand-writing
them:

- The **view pack** (``AttnHead`` & co.) declares the per-layer geometry:
  every leaf field carries a concrete ``pl.Tensor[[shape], dtype]``
  annotation describing the sliced value it will hold. Nested packs give
  the grouping the driver consumes (``*h0.qkv``).
- The **stacks pack** declares the stacked fields (dim 0 dynamic). A
  view's flattened leaves map onto a contiguous run of stacks fields
  (optionally anchored at ``first=``); rank, dtype, and the non-stacked
  dims are cross-validated so the two declarations cannot drift apart.
- :func:`layer_view` emits one ``@pl.expand``-equivalent entrance per
  (stacks, view) pair: ``<field> = pl.slice(s.<field>, [shape],
  [layer * shape[0], 0, ...])`` per leaf in run order, then the nested
  pack construction. The body is prepared through the public entrance
  foundation (``TracedCallable.from_string``) and executed at every
  occurrence via ``current_trace().expand`` — same contract as
  ``@pl.expand``, source-generated instead of hand-written.

Why source generation instead of a generic slicing loop: bindings are a
compared fact. A loop body rebinds one local (one ``AssignStmt`` target),
while the hand-written bodies bind one local per field — only generated
source reproduces the per-field binding structure. (The retired
IR-equality oracle enforced this; the current verifier's RAW level
still compares pre-pass structure.) The generated
source is kept on the wrapper as ``__source__`` for inspection.
"""

import dataclasses
from typing import Any, Iterator

import pypto.language as pl
from pypto.language.entrance import TracedCallable, current_trace

from packs import Pack

__all__ = ["layer_view", "view_leaves"]


def _pack_fields(cls: type) -> list[dataclasses.Field[Any]]:
    fields = dataclasses.fields(cls)
    if not fields:
        raise TypeError(f"{cls.__name__} has no dataclass fields")
    return list(fields)


def _leaf_geometry(annotation: Any, where: str) -> tuple[list[int], Any]:
    """Extract the concrete per-layer ``(shape, dtype)`` from a leaf annotation."""
    if isinstance(annotation, type) or isinstance(annotation, str):
        raise TypeError(
            f"{where}: leaf annotation must be a concrete pl.Tensor[[shape], dtype], "
            f"got {annotation!r} — a bare class or string carries no geometry"
        )
    if not isinstance(annotation, pl.Tensor):
        raise TypeError(f"{where}: leaf annotation must be a pl.Tensor instance, got {annotation!r}")
    shape = annotation.shape
    dtype = annotation.dtype
    if shape is None or dtype is None or not shape:
        raise TypeError(f"{where}: leaf annotation {annotation!r} has no shape/dtype")
    for dim in shape:
        # defensive: leaf shapes cross a trust boundary (annotation data can
        # carry non-int dims at runtime) -- the isinstance is load-bearing even
        # though the static type says int
        if not isinstance(dim, int) or dim <= 0:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(
                f"{where}: leaf shape {shape!r} must be concrete positive ints "
                "(dynamic dims belong on the stacks pack, never on a view leaf)"
            )
    return list(shape), dtype


def view_leaves(view_cls: type) -> list[tuple[str, list[int], Any]]:
    """Flatten one view pack class into ``[(field name, shape, dtype)]`` leaves.

    Nested packs flatten recursively in field order; the flattened order is
    the slice-statement order of the generated body.
    """
    out: list[tuple[str, list[int], Any]] = []
    for f in _pack_fields(view_cls):
        where = f"{view_cls.__name__}.{f.name}"
        if isinstance(f.type, type) and issubclass(f.type, Pack):
            out.extend(view_leaves(f.type))
        else:
            shape, dtype = _leaf_geometry(f.type, where)
            out.append((f.name, shape, dtype))
    return out


def _stacks_run(stacks_cls: type, leaves: list[tuple[str, list[int], Any]], first: str | None) -> list[str]:
    """The contiguous stacks-field run a view's leaves map onto (field names).

    Cross-validates each pair: equal rank, equal dtype, equal non-stacked
    dims (``Any`` on the stacks side matches anything). A mismatch is a
    declaration drift between the stacks pack and the view pack — loud,
    never a silent mis-slice.
    """
    fields = _pack_fields(stacks_cls)
    names = [f.name for f in fields]
    start = names.index(first) if first is not None else 0
    run = fields[start : start + len(leaves)]
    if len(run) != len(leaves):
        raise ValueError(
            f"{stacks_cls.__name__}: view needs {len(leaves)} fields from {first or names[start]!r}, "
            f"only {len(run)} remain"
        )
    for (leaf_name, shape, dtype), sf in zip(leaves, run):
        where = f"{stacks_cls.__name__}.{sf.name} <-> view leaf {leaf_name}"
        st = sf.type
        if not isinstance(st, pl.Tensor) or st.shape is None:
            raise TypeError(f"{where}: stacks field annotation must be a pl.Tensor, got {st!r}")
        if len(st.shape) != len(shape):
            raise TypeError(f"{where}: rank mismatch ({len(st.shape)} != {len(shape)})")
        if st.dtype != dtype:
            raise TypeError(f"{where}: dtype mismatch ({st.dtype} != {dtype})")
        for sd, vd in zip(st.shape[1:], shape[1:]):
            if sd is not Any and sd != vd:
                raise TypeError(f"{where}: non-stacked dim mismatch ({st.shape} vs {shape})")
    return [sf.name for sf in run]


def _ctor_src(cls: type, names: Iterator[str], top: bool) -> str:
    """The nested pack-construction expression, consuming stacks names in leaf order."""
    args = []
    for f in _pack_fields(cls):
        if isinstance(f.type, type) and issubclass(f.type, Pack):
            args.append(_ctor_src(f.type, names, top=False))
        else:
            args.append(next(names))
    rendered = ", ".join((f"{f.name}={a}" if top else a) for f, a in zip(_pack_fields(cls), args))
    return f"{cls.__name__}({rendered})"


def _view_source(
    name: str,
    run: list[str],
    leaves: list[tuple[str, list[int], Any]],
    view_cls: type,
    doc: str | None,
    stride_exprs: dict[str, str] | None = None,
) -> str:
    """Generate the expansion body: one slice binding per leaf, then the construction.

    ``stride_exprs`` optionally spells a leaf's dim-0 stride as a source
    expression (``"H * HEAD_DIM"``) instead of the folded ``shape[0]``
    literal — used where the historical hand-written slice factored the
    stride, so the emitted expression tree matches the IR-equality oracle.
    """
    stride_exprs = stride_exprs or {}
    lines = [f"def {name}(s, layer):"]
    if doc:
        lines.append(f"    {doc!r}")
    for (_, shape, _), fname in zip(leaves, run):
        shape_src = "[" + ", ".join(str(d) for d in shape) + "]"
        stride = stride_exprs.get(fname, str(shape[0]))
        offset = "[" + ", ".join([f"layer * {stride}"] + ["0"] * (len(shape) - 1)) + "]"
        lines.append(f"    {fname} = pl.slice(s.{fname}, {shape_src}, {offset})")
    lines.append("    return " + _ctor_src(view_cls, iter(run), top=True))
    return "\n".join(lines) + "\n"


def layer_view(
    name: str,
    stacks_cls: type,
    view_cls: type,
    *,
    env: dict[str, Any],
    first: str | None = None,
    doc: str | None = None,
    stride_exprs: dict[str, str] | None = None,
) -> Any:
    """Build one layer-view expansion over ``stacks_cls`` returning ``view_cls``.

    The generated body slices every view leaf from its stacks field (dim-0
    offset ``layer * shape[0]``, zeros elsewhere) and constructs the nested
    view pack — byte-for-byte the statement shape the hand-written bodies
    used, so the IR-equality oracle sees the same program. ``env`` is the
    defining module's globals (the generated source resolves ``pl`` and the
    pack classes there); ``first`` anchors the view's field run on the
    stacks class (defaults to its first field). ``stride_exprs`` overrides
    selected leaves' dim-0 stride with a factored source expression. The
    wrapper rejects host calls, matching ``@pl.expand``.
    """
    leaves = view_leaves(view_cls)
    run = _stacks_run(stacks_cls, leaves, first)
    source = _view_source(name, run, leaves, view_cls, doc, stride_exprs)
    body = TracedCallable.from_string(source, name=name, filename=f"<tensor_pack:{name}>", environment=env)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        trace = current_trace()
        if trace is None:
            raise TypeError(
                f"{name}() requires an active trace — layer views execute at each "
                "occurrence inside a traced kernel; a host call is rejected"
            )
        return trace.expand(body, args=args, kwargs=kwargs)

    wrapper.__name__ = name
    wrapper.__qualname__ = name
    wrapper.__doc__ = doc
    # the generated body's source: a dynamic attribute by design (inspection surface)
    wrapper.__source__ = source  # pyright: ignore[reportFunctionMemberAccess]
    return wrapper
