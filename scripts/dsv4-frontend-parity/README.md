# dsv4-frontend-parity — the golden machinery

What remains here is the **device golden path** for the DeepSeek v4-pro
corpora — the trust anchor of the refactor verification method
(`scripts/model-verify/`, the sole method; see its README):

- `golden_tracing.py` — the hand-assembled `l3_moe` golden (compile-only
  smoke works host-side via `--compile-only`).
- `golden_tracing_modules.py` — the generic per-entrance golden: captures
  a corpus module's `__main__` invocation and validates it on device.
- `corpus_build.py` — program-building helpers extracted from the retired
  entrance-parity checker (kept only to feed the goldens).
- `run_golden_tracing.sh` — invocation wrapper.
- `INVESTIGATION-postpass-nondeterminism.md` — the Default pipeline's
  cross-process nondeterminism (why post-pass comparison can flake; the
  new method's OPT level degrades to PTOAS instead of retrying).

The verification scripts that used to live here — the IR-edge checker, the
entrance-parity checker and its pinned manifest, the probes and diff tools
— are retired (2026-09-11); git history keeps them. Refactor verification
is `scripts/model-verify/verify.py`: the RAW/OPT/PTOAS ladder.
