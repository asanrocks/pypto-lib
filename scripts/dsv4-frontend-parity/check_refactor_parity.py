# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refactor-corpus IR verifier: ``refactor-v4-pro`` vs ``tracing-v4-pro``.

The verification ladder for the DeepSeek refactor (2026-09, see the parity
README):

    v4-pro (AST, frozen) --semantics--> tracing-v4-pro --IR equality--> refactor-v4-pro

The semantics rung is owned elsewhere (``check_entrance_parity.py``'s
two-tier split plus the device goldens). This script is the quick IR rung.

**The compared surface is the exposed ABI, not internal boundaries.** The
only contract is what the outside world (pypto-serving, the device CI's
``run_jit``) calls: the entrance kernels. Internal structure -- module
groupings, ``pl.jit.inline`` boundaries, single-layer test wrappers -- is
implementation detail, verified only through its effect on the entrance
programs. The sweep therefore:

- **compares only the entrance cases** (``ENTRANCE_MODULES`` -- the
  end-to-end megakernel drivers whose ``__main__``s are the serving ABI),
  two-tier: strict pre-pass structural equality, then (on DIFFER only) a
  cleanup prefix (InlineFunctions + ConvertToSSA + Simplify +
  NormalizeStmtStructure + FlattenCallExpr -- the Default tensor prefix
  minus unroll/ctrl-flow) and re-compare, converging to EQUAL_CANONICAL.
  Both verdicts are equally green -- the tier is diagnostic, not a
  severity ranking: EQUAL says the pre-pass programs already match,
  EQUAL_CANONICAL says they match through the canonical form (internal
  boundaries and binding shape are soft by design, so boundary refactors
  are *expected* to land EQUAL_CANONICAL). The prefix inlines
  ``FunctionType::Inline`` callees into the entry on both sides and drops
  the dead standalones, so the corpus is free to merge, split, or drop
  them as long as the inlined entry converges;
- **builds every other module's cases as inventory** (INFO rows, never
  compared -- their ``__main__``s are internal validation harnesses, not
  ABI); and
- **checks coverage programmatically**: every function in the baseline
  universe must be reachable from the entrance set, directly or through
  gap wrappers whose own callees are covered (a fixpoint -- a genuinely
  uncovered kernel fails the gate with its name; no naked eyes, no name
  heuristics). The entrance set must be selected so the tests exercise
  all kernels: e.g. ``prefill_fwd`` covers the downstream prefill
  kernels but no decode kernel -- both fwd drivers (plus the MTP pair)
  are needed.

Determinism survives the prefix: of the two known post-pass entropy
sites (INVESTIGATION-postpass-nondeterminism.md) the InlineFunctions
var-suffix permutation is absorbed by the comparer's auto-mapping and
the scope-outline result-tuple permutation lives in passes the prefix
never runs. No flake-retry machinery, deterministic, single-process.

``--module X`` builds and compares that one module's cases as if it were
an entrance (iteration mode -- coverage is skipped); the default sweep
checks the entrance net and the coverage contract.

The build is **side-major, import-once**: all of one corpus, then all of
the other, with the side's corpus modules kept in ``sys.modules`` across
its ``__main__`` runs (each module's own file still executes fresh per
run -- it is the unit under test; only sibling *reuse* changes). The
per-main purge set is the EP-sensitive family (config/moe/gate/
expert_routed/expert_shared -- moe.py mutates config at import from
sys.argv, and several mains bind post-mutation values), everything else
is imported and traced once per side. The former per-main purge
re-traced 82% of 902 decoration traces on byte-identical source, ~60%
of the sweep wall time; the merged discipline runs the full net in
~39s. Validated verdict-identical (module, case, verdict, detail) on
the full net.

Fixture execution is **shape-only by default**: the corpus ``__main__``s
run under torch's meta device, so fixtures carry shapes/dtypes but no
data and no allocation. Nothing here has a reader for the data -- jit
entrances trace from annotation facades (the ``ir.Function`` exists
before any tensor; the lazy lane bridges the annotation itself), the
comparator consumes ``name``/``shape``/``dtype`` (+ scalar values), and
``run_jit`` is intercepted before ``create_tensor`` ever runs. Scalar
reads (``item``/``int``/``tolist``) yield 0 -- exactly the values the
former zeros-stub produced. ``--real-fixtures`` restores materialized
CPU fixtures (the pre-meta mode: RNG stubbed to zeros, ~8.6 GB per side,
~65 min CPU per sweep) for cross-checking the shape-only mode.

Calibration contract: on the verbatim initial copy every entrance case must
be EQUAL. Live-only, no manifest pinning — a refactor whose result needs
pinning has failed.

Run (host only — no NPU, no ptoas):

    <pypto-worktree>/.venv/bin/python check_refactor_parity.py [--module moe] [--real-fixtures]
"""

import argparse
import os
import pathlib
import sys
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))  # reuse the entrance checker's machinery

import check_entrance_parity as CEP  # noqa: E402
from pypto.pypto_core.ir import IRMutator  # noqa: E402

LIB_ROOT = SCRIPT_DIR.parents[1]
BASELINE_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"
CANDIDATE_DIR = LIB_ROOT / "models" / "deepseek" / "refactor-v4-pro"

SIDES = (("baseline", BASELINE_DIR), ("candidate", CANDIDATE_DIR))

# The compared ABI: the end-to-end megakernel drivers the outside world
# calls. Their downstream closure must cover every kernel (checked by the
# coverage fixpoint below) — prefill_fwd covers the prefill tree but no
# decode kernel, hence both fwd drivers plus the MTP pair.
ENTRANCE_MODULES = ("decode_fwd", "prefill_fwd", "decode_mtp", "prefill_mtp", "lm_head")

# Kernel modules are byte-identical between the corpora (the mirror stages —
# see the refactor corpus README). The deliberate exceptions: the four
# orchestration modules + moe.py (the refactor side carries the step-expansion
# structure and the moe pack-unpack call sites — Default-pipeline divergences
# vs AST, not mirrorable without golden debt; moe.py additionally mutates
# config at import, the last-sweep scope), the tracing-only verify_parity.py
# script, and the refactor-only layering/tensor_pack view machinery (the
# tracing FWDs slice inline). A module outside this set drifting between the
# corpora is a lockstep regression: a unit landed on one side only and
# silently gave up tier-1. Extend this set only as a conscious policy decision.
LOCKSTEP_EXEMPT = frozenset({
    "decode_fwd", "decode_layer", "decode_mtp",
    "prefill_fwd", "prefill_layer", "prefill_mtp",
    "moe", "verify_parity", "layering", "tensor_pack",
})


def _lockstep_drift() -> list[str]:
    """Kernel modules present in both corpora but not byte-identical (or
    present on one side only), outside the deliberate-exception set."""
    drifted: list[str] = []
    names = {p.name for p in BASELINE_DIR.glob("*.py")} | {
        p.name for p in CANDIDATE_DIR.glob("*.py")
    }
    for name in sorted(names):
        stem = name[:-3] if name.endswith(".py") else name
        if name.startswith("_") or stem in LOCKSTEP_EXEMPT:
            continue
        base, cand = BASELINE_DIR / name, CANDIDATE_DIR / name
        if not (base.exists() and cand.exists()) or base.read_bytes() != cand.read_bytes():
            drifted.append(stem)
    return drifted


class _Tier2Folder(IRMutator):
    """The tier-2 folds the cleanup prefix lacks (both symmetric, sound):

    1. ``tensor.dim(var, axis)`` folds to the operand's declared extent —
       the same fold the tracing frontend's bind hook performs on bound
       facades (a runtime dim read must return the static extent; symbol or
       ConstInt). Inline-callee sub-kernel traces keep the dim call, the
       expansion's bind hook folds it — tier 2 normalizes both spellings.
    2. Var->Var copy lets (alias lets) fold away: a single-def assign whose
       value is a bare Var is dropped and its uses substituted. An
       expansion's returned value binds at the call site through one such
       copy, and SSA re-materializes loop-exit versions as more. Copy
       folding is a pass concern by the language contract; this is its
       minimal tier-2 form. Never fires on multi-def (mutable) names or
       params.
    """

    def __init__(self) -> None:
        super().__init__()
        from pypto.pypto_core import ir

        self._ir = ir
        self._subst: dict[int, Any] = {}

    def visit_call(self, op: Any) -> Any:
        op = super().visit_call(op)
        ir = self._ir
        if op.op.name != "tensor.dim" or len(op.args) != 2:
            return op
        base, axis = op.args[0], op.args[1]
        if not isinstance(base, ir.Var) or not isinstance(axis, ir.ConstInt):
            return op
        t = base.type
        if not isinstance(t, ir.TensorType):
            return op
        a = axis.value
        if a < 0:
            a += len(t.shape)
        if not 0 <= a < len(t.shape):
            return op
        ext = t.shape[a]
        if isinstance(ext, (ir.Var, ir.ConstInt)):
            return ext  # the declared extent: symbol or compile-time constant
        return op

    def collect(self, fn: Any) -> None:
        ir = self._ir
        defs: dict[int, int] = {}
        copies: dict[int, Any] = {}

        def walk(stmt: Any) -> None:
            if isinstance(stmt, ir.AssignStmt):
                defs[stmt.var.unique_id] = defs.get(stmt.var.unique_id, 0) + 1
                if isinstance(stmt.value, ir.Var):
                    copies[stmt.var.unique_id] = (stmt.var, stmt.value)
            for attr in ("body", "then_body", "else_body"):
                child = getattr(stmt, attr, None)
                if isinstance(child, ir.Stmt):
                    walk(child)
            if isinstance(stmt, ir.SeqStmts):
                for child in stmt.stmts:
                    walk(child)

        walk(fn.body)
        param_ids = {p.unique_id for p in fn.params}
        changed = True
        # resolve copy chains (x = y, y = z) to their final target
        targets = {
            uid: target
            for uid, (var, target) in copies.items()
            if defs[uid] == 1 and uid not in param_ids and uid != target.unique_id
        }
        while changed:
            changed = False
            for uid, target in list(targets.items()):
                t = targets.get(target.unique_id)
                if t is not None and t.unique_id != uid:
                    targets[uid] = t
                    changed = True
        for uid, target in targets.items():
            self._subst[uid] = target

    def visit_var(self, op: Any) -> Any:
        return self._subst.get(op.unique_id, op)

    def visit_assign_stmt(self, op: Any) -> Any:
        from pypto.pypto_core import ir

        if op.var.unique_id in self._subst and isinstance(op.value, ir.Var):
            return ir.SeqStmts([], op.span)
        return super().visit_assign_stmt(op)


def _fold_alias_lets(prog: Any) -> Any:
    # pass 1: fold dim reads — inline-callee traces keep ``x = tensor.dim(t, a)``
    # as statements; folding to the declared extent turns them into alias lets
    folder = _Tier2Folder()
    prog = folder.visit_program(prog)
    # pass 2: collect and fold the alias lets (including the ones pass 1 made)
    folder2 = _Tier2Folder()
    for fn in CEP._fn_map(prog).values():
        folder2.collect(fn)
    if folder2._subst:
        # visit_program rebuilds functions with mutated bodies (the Python
        # Function binding cannot assign .body directly)
        return folder2.visit_program(prog)
    return prog


def _canon(prog: Any) -> Any:
    """Run the cleanup prefix on *prog*: the Default pipeline's tensor prefix
    minus unroll_loops/ctrl_flow_transform (loop and branch structure stay
    compared facts), same pass objects in the same relative order the real
    pipeline would run them. A fresh pipeline per program — pass objects may
    carry per-run state, and this path is rare (tier-2 only)."""
    from pypto.pypto_core import passes as pl_passes

    _fold_alias_lets(prog)
    pipeline = pl_passes.PassPipeline()
    for factory in (
        pl_passes.inline_functions,
        pl_passes.convert_to_ssa,
        pl_passes.simplify,
        pl_passes.normalize_stmt_structure,
        pl_passes.flatten_call_expr,
    ):
        pipeline.add_pass(factory())
    prog = pipeline.run(prog)
    # SSA re-materializes loop-exit version copies (x_ssa = x_rv); fold those too
    return _fold_alias_lets(prog)


def _stub_value_randomization() -> None:
    """The ``--real-fixtures`` mode: materialized CPU tensors with the RNG
    stubbed to zeros (the pre-shape-only verifier). Kept for cross-checking
    the default shape-only mode — it costs ~8.6 GB per side and ~65 min of
    CPU per sweep for data nothing in this verifier reads.
    """
    import torch

    def _zeros(*args: Any, **kwargs: Any) -> Any:
        size = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) else args
        return torch.zeros(*size, dtype=kwargs.get("dtype"))

    def _randint(*args: Any, **kwargs: Any) -> Any:
        # randint(low, high, size): the value range is fixture-only; zeros are
        # a valid dummy for IR purposes (never used as a shape or an index)
        size = args[2:] or kwargs.get("size", ())
        if len(size) == 1 and isinstance(size[0], (tuple, list)):
            size = size[0]
        return torch.zeros(*size, dtype=kwargs.get("dtype", torch.int64))

    torch.randn = _zeros
    torch.rand = _zeros
    torch.randint = _randint


def _install_shape_only_execution() -> None:
    """The default mode: run every torch factory on the meta device.

    Fixtures carry exact shapes/dtypes and no data — the description layer
    the jit and the comparator actually consume. Fixture math still runs
    (shape logic that derives from computed values keeps working), but on
    shape-only tensors it costs nothing. Scalar reads (``item``, ``int()``,
    ``float()``, ``bool()``, ``tolist``) yield 0/0.0/False/[0...] — the
    values the zeros-stub world already produced, so baked ScalarSpec
    values and value-dependent control flow take the same path as under
    ``--real-fixtures``.

    Two patches carry the semantics: ``bincount`` has no meta kernel, and
    the corpus's only use is ``bincount(randint(0, N), minlength=N)`` —
    bounded by ``minlength``, so the result shape is data-independent. Any
    fixture op whose *output shape* genuinely depends on data (``nonzero``,
    unbounded ``bincount``) fails loudly on meta rather than silently
    mis-shaping. The C-level ``__int__``/``__float__``/``__bool__`` slots
    bypass a patched ``.item``, so all four are patched. The patches stay
    for the process — the comparison never needs a real tensor.
    """
    import torch

    orig = {n: getattr(torch, n) for n in
            ("zeros", "ones", "empty", "randn", "rand", "randint", "full",
             "arange", "linspace", "tensor", "as_tensor", "eye", "bincount")}
    _empty = orig["empty"]

    def _size_of(args):
        s = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) else args
        return (s,) if isinstance(s, int) else tuple(s)

    def _meta(size, dtype):
        return _empty(size, dtype=dtype, device="meta")

    def _z(*a, **k):
        return _meta(_size_of(a), k.get("dtype"))

    def _randint(*a, **k):
        size = a[2:] or k.get("size", ())
        if len(size) == 1 and isinstance(size[0], (tuple, list)):
            size = size[0]
        return _meta(size, k.get("dtype", torch.int64))

    def _full(*a, **k):
        return _meta(_size_of(a[:-1]) if len(a) > 1 else _size_of(a[:1]), k.get("dtype"))

    def _arange(*a, **k):
        if len(a) == 1:
            start, stop, step = 0, a[0], 1
        elif len(a) == 2:
            start, stop, step = a[0], a[1], 1
        else:
            start, stop, step = a[0], a[1], a[2]
        n = 0 if step == 0 else max(0, -(-(stop - start) // step))
        return _meta((n,), k.get("dtype"))

    def _linspace(*a, **k):
        steps = k.get("steps", a[2] if len(a) > 2 else 1)
        return _meta((int(steps),), k.get("dtype"))

    def _tensor(*a, **k):
        if a and isinstance(a[0], torch.Tensor):
            return _meta(a[0].shape, a[0].dtype)
        import numpy as np

        if a and isinstance(a[0], np.ndarray):
            return _meta(tuple(a[0].shape), torch.from_numpy(a[0]).dtype)

        def _cnt(x):
            if isinstance(x, (list, tuple)):
                if not x or not isinstance(x[0], (list, tuple)):
                    return (len(x),)
                return (len(x), *_cnt(x[0]))
            return ()

        return _meta(_cnt(a[0]) if a else (), k.get("dtype"))

    def _as_tensor(x, *a, **k):
        return _meta(x.shape, x.dtype) if isinstance(x, torch.Tensor) else _tensor(x, *a, **k)

    def _eye(*a, **k):
        return _meta((a[0], a[0]), k.get("dtype"))

    def _bincount(t, minlength=0, **k):
        if t.is_meta:
            return _meta((int(minlength),), torch.int64)
        return orig["bincount"](t, minlength=minlength, **k)

    torch.zeros = _z
    torch.ones = _z
    torch.empty = _z
    torch.randn = _z
    torch.rand = _z
    torch.randint = _randint
    torch.full = _full
    torch.arange = _arange
    torch.linspace = _linspace
    torch.tensor = _tensor
    torch.as_tensor = _as_tensor
    torch.eye = _eye
    torch.bincount = _bincount

    _item, _int = torch.Tensor.item, torch.Tensor.__int__
    _float, _bool, _tolist = torch.Tensor.__float__, torch.Tensor.__bool__, torch.Tensor.tolist

    def item(self):
        return 0 if self.is_meta else _item(self)

    def to_int(self):
        return 0 if self.is_meta else _int(self)

    def to_float(self):
        return 0.0 if self.is_meta else _float(self)

    def to_bool(self):
        return False if self.is_meta else _bool(self)

    def tolist(self, *a, **k):
        if not self.is_meta:
            return _tolist(self, *a, **k)
        n = 1
        for s in self.shape:
            n *= s
        return [0] * n

    torch.Tensor.item = item
    torch.Tensor.__int__ = to_int
    torch.Tensor.__float__ = to_float
    torch.Tensor.__bool__ = to_bool
    torch.Tensor.tolist = tolist


def _purge_corpus_modules() -> None:
    """Drop every module loaded from either corpus dir (plus the shared
    `config`) so the other corpus imports fresh."""
    dirs = (str(BASELINE_DIR), str(CANDIDATE_DIR))
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name == "config" or (f and any(d in f for d in dirs)):
            del sys.modules[name]
    for p in list(sys.path):
        if p in dirs:
            sys.path.remove(p)


def _build_side_cached(modules: list[str], corpus_dir: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    """Run every module's ``__main__`` for one side under a single import
    context: purge once, then keep the side's corpus modules in
    ``sys.modules`` across the runs. Programs are built right after each
    ``__main__`` (capture list and closure pool are per-run facts — only
    sibling *reuse* changes; each module's own file still executes fresh
    per run, it is the unit under test).

    The per-main purge set is the EP-sensitive family, nothing else.
    ``moe.py`` mutates the shared ``config`` module at import time
    (``config.FLASH = replace(FLASH, n_routed_experts=...//8*EP)`` etc.,
    derived from ``sys.argv``), so the modules that read those fields —
    moe itself, gate, expert_routed, expert_shared — bind order-dependent
    values that a purge-everything discipline reset per main. Purging just
    the family reproduces those bindings exactly (each ``__main__`` and
    each fresh ``moe.py`` exec sees a pristine config, one mutation, in
    the sweep's import order) while every order-insensitive sibling —
    attention, hc_*, rmsnorm, rope, indexer, compressor, ... — is imported
    and traced once per side (the former per-main purge re-traced 82% of
    the 902 decoration traces on byte-identical source, ~60% of the
    sweep wall time).
    """
    _purge_corpus_modules()
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(corpus_dir))
    os.chdir(corpus_dir)

    out: dict[str, list[dict[str, Any]]] = {}
    for module in modules:
        # The EP-sensitive family is purged before every main. Two reasons,
        # both load-bearing for verdict parity:
        # (1) moe.py's exec mutates config in place, and the compounding
        #     must not survive into a later moe.py exec;
        # (2) several files import moe *before* config (expert_routed,
        #     expert_shared, prefill_fwd, ...) — their ``__main__`` bound
        #     post-mutation config values because the fresh moe exec had
        #     already run. A cached moe would hand them pristine config and
        #     silently change their shapes. So every moe-importing main
        #     re-execs moe, exactly as the per-main-purge harness did.
        for name in ("config", "moe", "gate", "expert_routed", "expert_shared"):
            sys.modules.pop(name, None)
        capture = CEP._capture_mainends()
        mod_globals = CEP._run_module_main(module, corpus_dir)
        cases = [{"fn": c["fn"], "specs": c["specs"]} for c in capture if c["fn"] is not None]
        corpus_mods = [
            m
            for m in sys.modules.values()
            if getattr(m, "__file__", None) and str(corpus_dir) in str(m.__file__)
        ]

        recs: list[dict[str, Any]] = []
        for idx, case in enumerate(cases):
            fn = case["fn"]
            tier = "eager" if not hasattr(fn, "_param_names") else "lazy"
            rec: dict[str, Any] = {"case": idx, "tier": tier, "prog": None}
            try:
                if tier == "eager" and not CEP._specs_shapes_match(fn, case["specs"]):
                    rec.update(verdict="SKIP_SHAPE", detail="case shapes differ from eager annotations")
                else:
                    prog = CEP._build_tracing_program(case, mod_globals, corpus_mods)
                    rec.update(verdict="BUILT", detail=f"{len(CEP._fn_map(prog))} functions", prog=prog)
            except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
                rec.update(verdict="BUILD_ERROR", detail=f"{type(e).__name__}: {e}"[:200])
            recs.append(rec)
        out[module] = recs
    return out


_NON_CALL_WORDS = {"if", "while", "for", "return", "lambda", "not", "and", "or", "print", "range"}


def _called_names(fn: Any) -> set[str]:
    """The bare-name call targets of one function's printed body (kernel
    calls; dotted ``pl.*`` intrinsics, the ``def`` line, and local temps are
    excluded)."""
    import re

    body = "\n".join(
        ln for ln in fn.as_python().splitlines() if not ln.lstrip().startswith(("def ", "@"))
    )
    return {n for n in re.findall(r"(?<![\w.])([a-zA-Z_]\w*)\(", body) if n not in _NON_CALL_WORDS}


def _coverage_fixpoint(universe_fns: dict[str, Any], covered: set[str]) -> tuple[set[str], set[str]]:
    """Close the gap between the baseline universe and the entrance-reachable
    set. A gap function is an exempt wrapper iff every corpus function it
    calls is covered (or exempt) -- l3 wrappers and single-layer test drivers
    dissolve this way. What survives is genuinely uncovered: kernels no
    entrance reaches."""
    gap = set(universe_fns) - covered
    exempt: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name in sorted(gap):
            callees = _called_names(universe_fns[name]) & set(universe_fns)
            if callees <= (covered | exempt):
                exempt.add(name)
                gap.discard(name)
                changed = True
    return exempt, gap


def run_sweep(modules: list[str], compare_all: bool = False) -> int:
    print(f"{'module':<32} {'case':<5} {'tier':<6} {'verdict':<16} detail")
    print("-" * 114, flush=True)
    summary: dict[str, int] = {}
    universe_fns: dict[str, Any] = {}
    covered: set[str] = set()

    def row(module: str, rec: dict[str, Any]) -> None:
        print(
            f"{module:<32} {rec['case']:<5} {rec.get('tier', '?'):<6} "
            f"{rec['verdict']:<16} {rec.get('detail', '')[:70]}",
            flush=True,
        )
        summary[rec["verdict"]] = summary.get(rec["verdict"], 0) + 1

    # side-major build: all of one corpus, then all of the other; output
    # stays module-major (the tables are compared after both sides are built).
    sides: dict[str, dict[str, list[dict[str, Any]]] | None] = {}
    errors: list[str] = []
    for label, corpus_dir in SIDES:
        try:
            sides[label] = _build_side_cached(modules, corpus_dir)
        except SystemExit as e:  # argparse --help / guarded exits
            sides[label] = None
            errors.append(f"{label} side exited: {e}")

    for m in modules:
        is_entrance = compare_all or m in ENTRANCE_MODULES
        if any(sides[label] is None for label, _ in SIDES):
            row(m, {"case": 0, "tier": "?", "verdict": "RUN_ERROR" if is_entrance else "INFO",
                    "detail": "; ".join(errors)})
            continue
        base, cand = sides["baseline"].get(m, []), sides["candidate"].get(m, [])
        # inventory for the coverage contract (baseline side, every module)
        for rec in base:
            if rec.get("prog") is not None:
                universe_fns.update(CEP._fn_map(rec["prog"]))
                if is_entrance:
                    covered |= set(CEP._fn_map(rec["prog"]))
        if len(base) != len(cand):
            row(
                m,
                {
                    "case": 0,
                    "tier": "?",
                    "verdict": "RUN_ERROR" if is_entrance else "INFO",
                    "detail": f"case-count mismatch: baseline={len(base)} candidate={len(cand)}",
                },
            )
            continue
        for b, c in zip(base, cand):
            if not is_entrance:
                # inventory only: never compared, never fails the gate
                row(m, {"case": c["case"], "tier": c.get("tier", "?"), "verdict": "INFO",
                        "detail": f"inventory only (baseline {b['verdict']}, candidate {c['verdict']})"})
                continue
            if b["verdict"] != c["verdict"]:
                # a verdict flip between corpora is itself a refactor signal
                c.update(
                    verdict="DIFFER",
                    detail=(
                        f"verdict flip: baseline {b['verdict']} vs candidate {c['verdict']}"
                        f" ({b.get('detail', '')} / {c.get('detail', '')})"
                    )[:200],
                )
            elif b["verdict"] == "BUILT":
                res = CEP._compare_programs(b["prog"], c["prog"])
                if res["verdict"] == "DIFFER":
                    # tier 2: does a cleanup pass prefix normalize the difference?
                    try:
                        canon = CEP._compare_programs(_canon(b["prog"]), _canon(c["prog"]))
                    except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
                        canon = {"verdict": "DIFFER", "detail": f"cleanup error: {type(e).__name__}: {e}"}
                    if canon["verdict"] == "EQUAL":
                        res = {
                            "verdict": "EQUAL_CANONICAL",
                            "detail": f"canonical form equal: {res['detail']}",
                        }
                    else:
                        res = {
                            "verdict": "DIFFER",
                            "detail": f"{res['detail']} | after cleanup: {canon['detail']}",
                        }
                c.update(res)
            row(m, c)

    print("-" * 114)
    ok = summary and all(k in ("EQUAL", "EQUAL_CANONICAL", "SKIP_SHAPE", "INFO") for k in summary)
    if not compare_all and modules:
        exempt, gap = _coverage_fixpoint(universe_fns, covered)
        print(
            f"coverage: {len(covered)}/{len(universe_fns)} functions entrance-reachable; "
            f"{len(exempt)} exempt wrappers"
            + (f" ({', '.join(sorted(exempt))})" if exempt else "")
        )
        if gap:
            ok = False
            print(f"UNCOVERED (no entrance exercises these kernels): {', '.join(sorted(gap))}")
        drift = _lockstep_drift()
        if drift:
            ok = False
            print(
                f"LOCKSTEP DRIFT (kernel modules not byte-identical between corpora, "
                f"not in the deliberate set): {', '.join(drift)}"
            )
        else:
            print(f"lockstep: kernel modules byte-identical ({len(LOCKSTEP_EXEMPT)} deliberate exceptions)")
    green = summary.get("EQUAL", 0) + summary.get("EQUAL_CANONICAL", 0)
    print(
        f"TOTAL: {sum(summary.values())} cases: green={green} "
        + "(" + ", ".join(f"{k}={v}" for k, v in sorted(summary.items())) + ")"
    )
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--module", type=str, default=None, help="single corpus module (e.g. moe)")
    parser.add_argument(
        "--real-fixtures",
        action="store_true",
        help="materialized CPU fixtures with the RNG stubbed to zeros (the pre-shape-only mode; "
        "~9 GB RSS / ~65 min CPU per full sweep) — for cross-checking the default",
    )
    args = parser.parse_args()

    modules = [args.module] if args.module else CEP._module_names()
    compare_all = args.module is not None
    if args.real_fixtures:
        _stub_value_randomization()
    else:
        _install_shape_only_execution()
    return run_sweep(modules, compare_all=compare_all)


if __name__ == "__main__":
    raise SystemExit(main())
