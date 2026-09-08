# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Corpus reproduction: import sweep + staged branch + end-to-end compile.

Drives the deepseek v4-pro corpus (default ``models/deepseek/v4-pro``;
override with ``DSV4_CORPUS=<dir>``) through the tracing frontend:

* Stage 1 — import sweep: every module must import (``moe`` first — it
  freezes the EP config before sub-kernel imports; the ``golden`` package
  lives at the repo root, so both dirs go on ``sys.path``).
* Stage 2 — the value-specialization gap: ``gate``'s
  ``if layer_id < N_HASH_LAYERS:`` traced at decoration keeps BOTH lanes
  (``route_hash`` and ``route_sort``) as a staged compare reading the
  runtime kernel argument.
* Stage 3 — end-to-end: ``l3_moe`` + its callees through ``ir.compile`` with
  the corpus ``DistributedConfig``. The installed ptoas may be ahead of the
  branch pin (tcvt/tgather tightenings) — point ``PTOAS_ROOT`` at an
  accepted version to isolate toolchain skew from frontend behavior.

Output dir: ``DSV4_OUT_DIR`` (default a temp dir under /tmp).
Run with the pypto worktree's venv python.
"""

import os
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

LIB_ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS = pathlib.Path(os.environ.get("DSV4_CORPUS", LIB_ROOT / "models" / "deepseek" / "v4-pro"))
sys.path.insert(0, str(LIB_ROOT))  # the `golden` package lives at the repo root
sys.path.insert(0, str(CORPUS))
os.chdir(CORPUS)

from pypto.pypto_core import ir  # noqa: E402

print("=== Stage 1: import sweep (moe first — it freezes EP config) ===")
import moe  # noqa: E402

failed: list[tuple[str, str]] = []
imported: list[str] = []
for p in sorted(CORPUS.glob("*.py")):
    name = p.stem
    if name in imported or name == "moe":
        continue
    try:
        __import__(name)
        imported.append(name)
    except Exception as e:  # noqa: BLE001
        failed.append((name, f"{type(e).__name__}: {e}"))
imported.append("moe")
print(f"imported {len(imported)}/{len(list(CORPUS.glob('*.py')))} modules")
for name, err in failed:
    print(f"  FAIL {name}: {err}")
if not failed:
    print("  (no import failures)")

print()
print("=== Stage 2: the real staged branch (gate.py, layer_id) ===")
import gate as gate_mod  # noqa: E402

gate_fn = moe.gate  # the callee l3_moe reaches
assert isinstance(gate_fn, ir.Function), type(gate_fn)
text = gate_fn.as_python()
staged_lines = [ln for ln in text.splitlines() if ln.strip().startswith("if ") and "layer_id" in ln]
both_lanes = "route_hash" in text and "route_sort" in text
print(f"gate traced at decoration: {type(gate_fn).__name__}")
print(f"staged `if layer_id ...` lines: {len(staged_lines)}")
for ln in staged_lines:
    print(f"    {ln.strip()}")
print(f"both lanes survive (route_hash AND route_sort): {both_lanes}")
print("  -> the AST-era specializer bakes layer_id per call: route_sort is pruned there")

print()
print("=== Stage 3: end-to-end compile (l3_moe + callees) ===")
import expert_routed as _er  # noqa: E402
import expert_shared as _es  # noqa: E402
import hc_post as _hcp  # noqa: E402
import hc_pre as _hcpm  # noqa: E402
from pypto.ir.compile import compile as ir_compile  # noqa: E402
from pypto.ir.distributed_compiled_program import DistributedConfig  # noqa: E402

entry = moe.l3_moe
assert isinstance(entry, ir.Function), type(entry)
seen: dict[int, ir.Function] = {}
for mod in (moe, gate_mod, _hcp, _hcpm, _er, _es):
    for val in vars(mod).values():
        if isinstance(val, ir.Function) and id(val) not in seen and val is not entry:
            seen[id(val)] = val
functions = [entry, *seen.values()]
print(f"program: entry l3_moe + {len(seen)} callees ({', '.join(f.name for f in seen.values())})")
program = ir.Program(functions, "l3_moe", ir.Span("<dsv4-repro>", 1, 1))

ptoas_root = os.environ.get("PTOAS_ROOT", "(PATH default)")
out_dir = os.environ.get("DSV4_OUT_DIR", "/tmp/dsv4-repro-out")
print(f"PTOAS_ROOT = {ptoas_root}")
try:
    compiled = ir_compile(
        program,
        output_dir=out_dir,
        dump_passes=False,
        distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
    )
    print(f"COMPILE GREEN: {type(compiled).__name__}")
except Exception as e:  # noqa: BLE001
    print(f"COMPILE FAILED: {type(e).__name__}: {e}")
    print("--- last ptoas lines ---")
    log = pathlib.Path(out_dir) / "ptoas.log"
    if log.exists():
        print("\n".join(log.read_text().splitlines()[-25:]))
    raise SystemExit(1) from e
