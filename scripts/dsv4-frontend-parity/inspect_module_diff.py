# Full-detail structural diff for one module's entrance case (canon both sides,
# print the complete assertion message the sweep table truncates).

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_refactor_parity as CRP
import check_entrance_parity as CEP

mods = sys.argv[1:] or ["decode_sparse_attn_swa"]
base = CRP._build_side_cached(mods, CRP.BASELINE_DIR)
cand = CRP._build_side_cached(mods, CRP.CANDIDATE_DIR)
for m in mods:
    for b, c in zip(base[m], cand[m]):
        if b["verdict"] != "BUILT" or c["verdict"] != "BUILT":
            print(m, "build issue:", b.get("detail"), "|", c.get("detail"))
            continue
        bt = CEP._fn_map(CRP._canon(b["prog"]))
        ct = CEP._fn_map(CRP._canon(c["prog"]))
        only = set(bt) ^ set(ct)
        print(f"== {m}: function-set delta: tracing-only={sorted(set(bt)-set(ct))} cand-only={sorted(set(ct)-set(bt))}")
        for name in sorted(set(bt) & set(ct)):
            try:
                import pypto.ir as ir
                ir.assert_structural_equal(bt[name], ct[name], enable_auto_mapping=True)
                print(f"   {name}: EQUAL")
            except Exception as e:
                print(f"   {name}: DIFFER")
                print("\n".join("   | " + ln for ln in str(e).splitlines()[:40]))
