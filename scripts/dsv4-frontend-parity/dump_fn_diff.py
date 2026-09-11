"""Structural signature diff of one canonical function across the two corpora.

Complements ``inspect_module_diff.py`` (which crashes when the printer
chokes): this walks statement kinds + truncated text, recursing into
loops/branches, and reports the first kind-sequence divergence with
context. ``dump_fn_diff.py <module> <function>``.
"""

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_refactor_parity as CRP
import check_entrance_parity as CEP


def stmts_of(fn):
    try:
        return list(fn.body.stmts)
    except Exception:
        return list(fn.body)


def sig(s, depth=0):
    kind = type(s).__name__
    try:
        text = str(s).replace("\n", " ")
    except Exception:
        text = "<unprintable>"
    text = re.sub(r"\d+", "N", text)
    return f"{'  ' * depth}{kind}: {text[:130]}"


def stmts_of_wrap(region):
    try:
        return list(region.stmts)
    except Exception:
        pass
    try:
        return list(region)
    except Exception:
        return []


def walk(s, out, depth=0):
    out.append(sig(s, depth))
    for attr in ("body", "then", "otherwise"):
        inner = getattr(s, attr, None)
        if inner is None:
            continue
        for ch in stmts_of_wrap(inner):
            walk(ch, out, depth + 1)


def main():
    mods = sys.argv[1].split(",")
    fn_name = sys.argv[2]
    ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    base = CRP._build_side_cached(mods, CRP.BASELINE_DIR)
    cand = CRP._build_side_cached(mods, CRP.CANDIDATE_DIR)
    for m in mods:
        for b, c in zip(base[m], cand[m]):
            if b["verdict"] != "BUILT" or c["verdict"] != "BUILT":
                print(m, "build issue")
                continue
            bt = CEP._fn_map(CRP._canon(b["prog"]))
            ct = CEP._fn_map(CRP._canon(c["prog"]))
            if fn_name not in bt or fn_name not in ct:
                print("available:", sorted(bt), "|", sorted(ct))
                continue
            s1, s2 = [], []
            for s in stmts_of(bt[fn_name]):
                walk(s, s1)
            for s in stmts_of(ct[fn_name]):
                walk(s, s2)
            k1 = [x.split(":")[0] for x in s1]
            k2 = [x.split(":")[0] for x in s2]
            print(f"tracing={len(k1)} stmts, refactor={len(k2)} stmts")
            diverged = False
            for i in range(max(len(k1), len(k2))):
                a = k1[i] if i < len(k1) else "<END>"
                d = k2[i] if i < len(k2) else "<END>"
                if a != d:
                    diverged = True
                    lo = max(0, i - ctx)
                    for j in range(lo, min(i + ctx + 1, max(len(k1), len(k2)))):
                        ka = k1[j] if j < len(k1) else "<E>"
                        kd = k2[j] if j < len(k2) else "<E>"
                        m2 = "==" if ka != kd else "  "
                        print(f"{m2} [{j}] T: {s1[j] if j < len(s1) else '<END>'}")
                        print(f"{m2} [{j}] R: {s2[j] if j < len(s2) else '<END>'}")
                    break
            if not diverged:
                print("kind sequences identical")


main()
