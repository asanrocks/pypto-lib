# model-verify — the refactor verification method

This is the **sole method** for verifying DeepSeek v4-pro refactor work.
The previous verification ladder (the IR-edge checker, the entrance-parity
manifest, and their tier-2 Python folds) is retired; `verify.py` replaces
all of it with three comparison levels over the real compiler.

## The model

Two sibling corpora under `models/deepseek/`, born byte-identical from the
pure `pl.jit` port of v4-pro (commit `c3547a4`):

| Corpus | Role |
|---|---|
| `v4-pro-baseline` | trusted via on-device **goldens**; edited only through the mirror protocol |
| `v4-pro-refactored` | accumulates source improvements, verified against the baseline |

`tracing-v4-pro` and `refactor-v4-pro` are **frozen references**: the
committed optimizations there are the backlog being re-ported into
`v4-pro-refactored` (with fresh judgment — many old convergence
contortions were artifacts of the retired verifier, not taste).

## The check

    <pypto-worktree>/.venv/bin/python verify.py [modules...] [--baseline DIR] [--refactored DIR]

One eager trace per entrance megakernel pulls the whole downstream
callee closure. Entrances are **discovered from the corpus itself** — the
``run_jit(fn=l3_*)`` bindings each module's main declares — so the method
is model-agnostic: the same script verifies any same-shaped corpus pair
(``--baseline``/``--refactored``), e.g. a future `v4-flash` redo.
Comparison levels, cheapest first — `PASS@<level>` at the first match,
every level equally green:

| Level | Compares | Canonicalizer |
|---|---|---|
| RAW | pre-pass IR, per function, structural equality with auto-mapping | none |
| OPT | post-Default-pipeline IR, per function | the real C++ pipeline — no Python-side folds |
| PTOAS | `ptoas --emit-pto-ir` post-optimization dumps, per kernel, byte-compare | the backend optimizer — also absorbs codegen naming nondeterminism |

A FAIL prints every differing function with its owning module and
first-mismatch location, plus a module rollup.

## The protocol around it

- **Refactor round**: edit `v4-pro-refactored`, run `verify.py`. Green → done.
- **Structural divergence** (FAIL where the change is intended): mirror the
  change into `v4-pro-baseline`, re-run the baseline goldens until PASS,
  re-run `verify.py` — the corpora must return to lockstep. Baseline edits
  are the owner's explicit call, never made silently.
- **Comparator policy**: the absorption power is fixed (Default pipeline +
  ptoas). New divergence classes are resolved by mirroring or a baseline
  tweak — never by adding Python comparison folds. (The retired verifier
  accumulated ~200 lines of them; that debt is not inherited.)

## The goldens (device)

The baseline's trust anchor: `scripts/dsv4-frontend-parity/golden_tracing.py`
and `golden_tracing_modules.py`, run under `task-submit`. They currently
target `tracing-v4-pro`; repointing them at `v4-pro-baseline` and paying
per-entrance golden coverage is the outstanding prerequisite — until then
no verdict is anchored in device truth. See `run_golden_tracing.sh` for the
invocation shape.

## Known limitations (honest, not blocking)

- **OPT-level flake**: the Default pipeline is nondeterministic across
  processes (outlined result-tuple order; see
  `dsv4-frontend-parity/INVESTIGATION-postpass-nondeterminism.md`). A
  flaky OPT diff degrades gracefully — PTOAS is deterministic and absorbs
  the permutation.
- **Unassemblable kernels** block PTOAS evidence: fp8-quant-family kernels
  with dynamic `tile_buf` shapes fail to assemble on both sides under every
  ptoas version and memory-planner pairing. The PTOAS level reports them as
  *skipped* and refuses to claim PASS over them. Root cause chain: the
  traced-lane `fn.compile` port (pypto-2), then the kernels themselves.
- **Coverage**: the discovered entrance set (the corpus's own
  ``run_jit(fn=l3_*)`` declarations) covers every kernel — each entrance
  pulls its whole downstream closure; a module argument maps to its
  covering entrances.
