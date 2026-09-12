# model-verify — the refactor verification method

This is the **sole method** for verifying DeepSeek v4-pro refactor work.
The previous verification ladder (the IR-edge checker, the entrance-parity
manifest, and their tier-2 Python folds) is retired; `verify.py` replaces
all of it with three comparison levels over the real compiler.

## The model

Two live corpora under `models/deepseek/`:

| Corpus | Role |
|---|---|
| `tracing-v4-pro` | the **baseline** — trusted via on-device **goldens**; edited only through the mirror protocol |
| `refactor-v4-pro` | the **refactored corpus** — accumulates source improvements, verified against the baseline |

(`v4-pro`, the AST corpus, stays frozen as the historical reference.)
The pair was born as a verbatim tracing port and has been kept in lockstep
by the earlier mirror rounds; the smoke baseline is green through the
ladder. A temporal fork pair (`v4-pro-baseline`/`-refactored`, born from
the pre-mirror snapshot for a from-birth redo) was created and then
dropped (2026-09-11) once the live pair proved to verify green under the
fold-free ladder — the fork's purpose was to evolve a clean baseline under
the old method's constraints, which no longer apply.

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
| TYPING | the strict typing gate (`typecheck.py`), last and corpus-wide | n/a — gates the source, not the generated program |

A failing IR level prints every differing function with its owning module
and first-mismatch location, plus a module rollup. The run's overall
status is `GREEN` (IR green **and** typing green), `FAIL@PARITY` (the IR
comparison failed), or `FAIL@TYPING` (IR green, typing red — typing's
per-diagnostic report and its own guidance print). Both failure kinds run
to completion (typing runs after an IR failure too, for the full
picture). The TYPING level skips — never fails — when `typecheck.py` is
absent beside `verify.py` (the script stays copyable/self-contained).

## The protocol around it

- **Refactor round**: edit `refactor-v4-pro`, run `verify.py`. Green → done.
  Additionally run `scan_config_leaks.py` (same directory) — it AST-checks
  the self-containment discipline that motivates the refactor: a traced
  kernel body may read only its own contract (params, locals, callee
  references, `pl.dynamic` extent symbols), never module constants or
  config imports. The refactored corpus is kept at zero; the baseline
  predates the sweep and is not expected to pass.
- **Round checklist**: `ruff check models/deepseek/refactor-v4-pro/` after
  every source edit — the verifier traces kernels but never executes the
  golden/test helpers, so a broken fixture is invisible to it (this bit
  once: a body-region rename overreached into goldens; F821 caught it).
- **Structural divergence** (FAIL where the change is intended): mirror the
  change into `tracing-v4-pro`, re-run the baseline goldens until PASS,
  re-run `verify.py` — the corpora must return to lockstep. Baseline edits
  are the owner's explicit call, never made silently.
- **Comparator policy**: the absorption power is fixed (Default pipeline +
  ptoas). New divergence classes are resolved by mirroring or a baseline
  tweak — never by adding Python comparison folds. (The retired verifier
  accumulated ~200 lines of them; that debt is not inherited.)

## The goldens (device)

The baseline's trust anchor: `scripts/dsv4-frontend-parity/golden_tracing.py`
and `golden_tracing_modules.py`, run under `task-submit` — already targeting
`tracing-v4-pro`, the live baseline. Device-validated as of 2026-09-11:
`l3_moe`, `rmsnorm`, `mtp_projection` (the paid goldens), plus — re-goldened
through the staging-policy and geometry rounds (values at the historical
sizing throughout) — the qkv leaf (both
regimes), the three decode attention leaves, `decode_layer`, `decode_mtp`,
`decode_fwd` (smoke), `lm_head`, `prefill_attention_csa`, `prefill_mtp`, and
`prefill_layer`. `l3_prefill_fwd` fails on device (see limitations). A
baseline edit re-goldens the entrance closure of what it touched. See
`run_golden_tracing.sh` and `golden_tracing_modules.py --module-arg=--ep
--module-arg=2` for the invocation shape.

## The typing gate

`typecheck.py` runs pyright strict (`pyrightconfig.modelverify.json`) over
this directory (the harness itself) and the refactored corpus (the verified
target). The config disables only the mechanical `reportUnknown*` family —
Unknown types seed at the `pl.*` library surface, and annotation labor
there is noise, not signal. One DSL class is collapsed by the wrapper,
never a failure: diagnostics on `# noqa` lines (already-documented
deliberate exceptions).

**Kernel arguments are annotated and enforced** — every parameter of a
traced kernel (`@pl.expand` / `@pl.jit` / ...) carries an honest type:
tensor operands as `pl.Tensor` (shape/dtype live in the contract docstring
and are read from the operands' static shapes at trace time), staged
scalars as `pl.Scalar[...]`, packs as the pack class, composition
callables as `Callable`, host knobs as `int`/`float`/`bool`. The
vocabulary mirrors the jit ABI's world rule: on `@pl.jit` defs a plain
`int`/`float` annotation keeps the parameter a baked host knob; a facade
class annotation makes it a runtime param — the wrapper cannot verify
that rule, review does.

The residue is ratcheted per (file, rule) against `typing_baseline.txt`
(host/fixture annotation debt) — counts may only shrink; `--update`
rewrites after a fix. **The baseline is currently empty**: the corpus and
harness are strict-clean; the only remaining diagnostics are the 41 on
`# noqa` lines.

**Suppression policy** — a diagnostic is fixed unless fixing it could
change behavior or it is a common DSL limitation. Suppressed classes
(each `# noqa` states its reason inline):

* unused TaskId captures (`with pl.spmd(...) as tid` where the capture
  *is* the dependency edge, unused by name);
* unused shim-return tuple elements (`int8_row_scales` returns
  `(scale, amax)`, sites consume one);
* documentation bindings (geometry derived in-body to state the
  contract, unused by that body);
* genuine pyright stub limitations (`dataclasses.fields` on the
  non-dataclass `Pack` base) and its full-program unused-scan missing a
  cross-module import.

The check keeps paying for itself: this round it caught a real
operator-precedence bug introduced during the sweep itself
(`isinstance(...) and A or B`), an unreachable `len(info) == 3` branch in
`prefill_layer`'s packed-cache merge (the dict holds only strings and
2-tuples), dropped parameter defaults on 24 spec builders, and a
`KeyError`-waiting `dict.get` fallback in `prefill_fwd` masked as a
`None`-typed default.

Ruff (the repo `ruff.toml`, pyflakes rules) runs over the same surface and
is expected fully green.

## Known limitations (honest, not blocking)

- **OPT-level flake**: the Default pipeline is nondeterministic across
  processes (outlined result-tuple order; see
  `dsv4-frontend-parity/INVESTIGATION-postpass-nondeterminism.md`). A
  flaky OPT diff degrades gracefully — PTOAS is deterministic and absorbs
  the permutation.
- **Known structural RAW drift** (intended, absorbed at OPT): *resolved
  2026-09-11* — the baseline's `prefill_fwd` CSA paths now route through the
  flat shim hop like their swa/hca siblings and the refactored steps, and
  `decode_fwd` was restored earlier by factored stride expressions; all 8
  entrances verify PASS@RAW.
- **`l3_prefill_fwd` device run fails** (AICore 507018, stream-sync
  timeout) under the current runtime at `--ep 2` — verified identical
  before and after the RAW-lockstep restoration, so it is a pre-existing
  condition, not a refactor regression. The failing component is
  `simpler_aicpu_exec` (the simpler runtime's own AICPU orchestration —
  errcode 21008 on both ranks ~400s in, after the SDMA handshakes), not
  a model kernel; the AST corpus cannot adjudicate either (its
  prefill_fwd fails earlier, in ptoas codegen). The entrance remains
  verified at RAW/OPT/PTOAS; device validation is an open item for the
  runtime, not the corpus. Decode-side entrances and every covered leaf
  golden run green.
- **Unassemblable kernels** block PTOAS evidence: fp8-quant-family kernels
  with dynamic `tile_buf` shapes fail to assemble on both sides under every
  ptoas version and memory-planner pairing. The PTOAS level reports them as
  *skipped* and refuses to claim PASS over them. Root cause chain: the
  traced-lane `fn.compile` port (pypto-2), then the kernels themselves.
- **Coverage**: the discovered entrance set (the corpus's own
  ``run_jit(fn=l3_*)`` declarations) covers every kernel — each entrance
  pulls its whole downstream closure; a module argument maps to its
  covering entrances.
