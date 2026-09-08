# DSV4 post-pass parity: nondeterminism investigation

Context: `models/deepseek/tracing-v4-pro/verify_parity.py` is being moved from
pre-pass to post-pass comparison (Default pipeline). Empirically the post-pass
result is flaky: repeated identical invocations give either 48/56 EQUAL
(8 DIFFER: the params class + `shared_routed`) or 47/56 (a 9th DIFFER,
`ffn_norm_spmd: return_types.value`) — roughly 1 in 3 runs.

Question: where does the entropy enter? A gate that flakes cannot replace the
pre-pass oracle.

## First-principles enumeration of entropy sources

The pipeline is: `build_tracing` (tracer, monkey-patched callee lane) →
module purge → `build_specializer` (AST jit) → `run_passes` (C++ via
nanobind, Python driver) → `assert_structural_equal` (C++).

| # | Source | Entropy carrier | Verdict |
|---|--------|-----------------|---------|
| E1 | `PYTHONHASHSEED` (string hashing → set/dict iteration order) | Python-side set/dict iterated into IR or pass order | **ruled out** (D1) |
| E2 | process-varying memory addresses (ASLR) reaching C++ `unordered_set<const Var*>` iteration order | pointer-keyed containers walked for output ordering | **confirmed — the cause** |
| E3 | uninitialized memory (`torch.empty` dummy args) | frontends read metadata only | ruled out (pre-pass stable) |
| E4 | C++ unseeded `std::hash` | deterministic for identical inputs on one binary | ruled out (input-identical runs still flip) |

## Experiments and results

- **D1** — `PYTHONHASHSEED=0`, 4 full pipeline runs: 2× 47/9, 2× 48/8. Still
  flaky → E1 ruled out.
- **D3** — pre-pass program text (`python_print`) hashed per side, fresh
  processes, seed 0:
  - tracing: `762553b091081ff8189e8ec46268c9fa` ×2 (stable)
  - specializer: `a34a1848b65ac0a89650020a818c6225` ×3 (stable)

  → both frontends are deterministic; the entropy enters in `run_passes`.
- **D4** — post-pass program text hashed per side, fresh processes, seed 0:
  - tracing: 4 runs, 4 different md5s
  - specializer: 4 runs, 4 different md5s

  → the shared pass pipeline is nondeterministic on identical input.
- **Per-pass bisection** — pipeline dumped per pass twice (tracing side,
  seed 0; `/tmp/dA`, `/tmp/dB`):
  - `00_frontend.py`: identical.
  - `01_after_InlineFunctions.py` … `08_after_OutlineHierarchyScopes.py`:
    differ **only** in `_inlineNNN` name suffixes (identical after
    `sed -E 's/_inline[0-9]+//g'`).
  - `09_after_OutlineIncoreScopes.py` onward: differ beyond names. The
    residual is exactly 20 diff lines in 09: the outlined function's
    **multi-value return tuple order** is permuted
    (`(inv_rms_buf, xn_scale_buf, x_norm_scale, xg_buf)` vs
    `(xn_scale_buf, x_norm_scale, inv_rms_buf, xg_buf)`) — signature,
    `return` statement, and caller tuple-extraction indices all carry the
    SAME permutation, so each run is a self-consistent valid program.
- **Cross-frontend stage scan** (tracing `dA` vs specializer `dC`, name-
  normalized text diff): never below ~488 diff lines at ANY stage — both
  frontends use different alpha/SSA names for the same values, so textual
  comparison is not a viable oracle at any pipeline stage. Only live
  structural compare with `enable_auto_mapping=True` is.

## Root cause (sourced)

Two C++ sites, both pointer-keyed `std::unordered_set<const Var*>` iterated
where iteration order becomes output order:

1. `src/ir/transforms/inline_functions_pass.cpp` — `DefVarCollector::defs`
   (line ~123) is iterated to seed `FreshName` (line ~167, process-wide
   counter). Which var receives `_inline307` vs `_inline305` depends on
   heap addresses → per-process suffix permutation. Benign renaming; the
   structural comparer's auto-mapping absorbs it (no flaky diffs
   attributable to names alone).
2. `include/pypto/ir/transforms/utils/scope_outline_utils.h` —
   `StoreTargetCollector::store_targets` (line ~65) and the export
   derivation in `ScopeOutliner` walk pointer-keyed containers; the
   outlined function's result-tuple order follows that walk → per-process
   permutation. This one leaks through `assert_structural_equal` because
   `return_types` (a tuple type) is compared order-sensitively and
   auto-mapping does not reconcile result-tuple permutations → the flaky
   `ffn_norm_spmd: return_types.value`.

Both sites are C++ — outside the Python migration's contract, but they gate
the verifier design (see conclusions).

## Conclusions

1. The post-pass structural gate is unusable as-is: ~1/3 of runs gain a
   spurious 9th DIFFER from result-tuple-order noise. A flaky gate cries
   wolf.
2. The fix belongs in C++: the two walks must be order-stable (iterate a
   sorted view — by name or by def/use order — instead of the raw
   pointer-keyed container). Small, well-isolated; needs an issue.
3. Until that lands, deterministic alternatives for the verifier:
   - keep pre-pass as the gate (deterministic today, F3) and treat the
     fold-class divergences as documented expected classes; or
   - post-pass compare with the result-tuple class canonicalized/masked —
     but no cheap canonicalization exists (auto-mapping does not permute
     result tuples).
4. The e2e test must be semantic (compile per frontend, compare device
   numerics), never an artifact/text diff against the other frontend's
   build: `_inlineNNN` suffixes and result-tuple order land in codegen
   output and would flake exactly like the structural gate.

## Repro scripts (session-scratch, /tmp)

- `postpass_sig.py` — one full pipeline run, prints `SIG <equal>/<total>
  DIFFS=[...]`.
- `prehash.py <tracing|specializer>` — md5 of pre-pass program text.
- `posthash.py <tracing|specializer>` — md5 of post-pass program text.
- `dumppasses.py <outdir> <tracing|specializer>` — per-pass IR dumps.

Repro one-liner (expect differing md5s across a few runs):

```
PYTHONHASHSEED=0 <pypto-2>/.venv/bin/python /tmp/posthash.py tracing
```

## Addendum — residual classification of the 8 post-pass DIFFERs (body-level)

`assert_structural_equal` reports only the first mismatch, so "differs at
params" does not imply bodies match. Direct body comparison (params
excluded) shows all 8 DIFFER functions also differ in bodies. The
residuals are THREE classes, not one:

1. **Baked scalars, live at runtime** — `layer_id`/`num_tokens` exist as
   params only on the specializer side (`l3_moe` 24 vs 22 params,
   `moe_test` 42 vs 40). Not "dead args": the specializer's bodies keep
   runtime uses; the tracing fork baked the values (point-specialized).
2. **Static vs dynamic extents** — `moe_test`'s `x_hc`/`x_next` are
   `[[T_DYN, 4, 4096]]` (specializer, golden-runner dynamic dims) vs
   `[[8, 4, 4096]]` (tracing fork, static annotations). Same program only
   at T=8; a build-configuration difference of the two corpus dirs.
3. **Rank dtype divergence** — `my_rank` is `Scalar[INDEX]` (tracing) vs
   `Scalar[INT32]` (specializer); the specializer inserts
   `pl.cast(my_rank, pl.INDEX)` at use sites (`combine_wait`/`dispatch_wait`
   conditions, `dispatch_meta` arg types). Identity-in-range, but a real
   frontend typing divergence worth its own look (rank intrinsic typing).

`shared_routed` remains the known class-2 operand diff. Not every residual
site was inspected (l3_moe/moe_test call-site bodies resisted scripted
navigation); the classification rests on representative sites.
