"""Day-2 report for privrank: paired wins against the control, overrides, and how early coverage completes.

  python scripts/privrank_report.py --split val
  python scripts/privrank_report.py --split val --baseline 'results/alloc/val-exact-N*.jsonl'   # also vs v7-det

control = v7-det with full_candidates, which plays exactly like privrank until privrank's first
override, so games without an override must match guess for guess (checked below).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(spec):
    rows = {}
    for p in sorted(glob.glob(spec)):
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    rows[r["n"], r["game"]] = r
    return rows


def sign_test(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def first_complete(r):
    return next((k for k, t in enumerate(r.get("turn_stats") or []) if t.get("complete")), len(r["guess_list"]))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def paired(name_a, A, name_b, B):
    keys = sorted(A.keys() & B.keys())
    if not keys:
        print(f"{name_a} vs {name_b}: no common games")
        return
    wa, wb = sum(A[k]["won"] for k in keys), sum(B[k]["won"] for k in keys)
    oa = sum(A[k]["won"] and not B[k]["won"] for k in keys)
    ob = sum(B[k]["won"] and not A[k]["won"] for k in keys)
    print(f"{name_a} vs {name_b}: {len(keys)} common games; wins {wa} vs {wb} "
          f"({wa / len(keys):.1%} vs {wb / len(keys):.1%}); only {name_a} {oa}, only {name_b} {ob}, "
          f"sign test p = {sign_test(oa, ob):.3g}")
    ca = st.mean(first_complete(A[k]) for k in keys)
    cb = st.mean(first_complete(B[k]) for k in keys)
    print(f"  coverage complete at guess (mean): {name_a} {ca:.2f}, {name_b} {cb:.2f}")
    by_n = defaultdict(lambda: [0, 0, 0])
    for k in keys:
        by_n[k[0]][0] += A[k]["won"]
        by_n[k[0]][1] += B[k]["won"]
        by_n[k[0]][2] += 1
    print("  by N: " + "  ".join(f"N={n}: {a}/{c} vs {b}/{c}" for n, (a, b, c) in sorted(by_n.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val")
    ap.add_argument("--dir", default="results/privrank")
    ap.add_argument("--baseline", help="quoted glob of another run on the same games, e.g. results/alloc/val-exact-N*.jsonl")
    args = ap.parse_args()
    P = load(f"{args.dir}/{args.split}-privrank-*.jsonl")
    C = load(f"{args.dir}/{args.split}-control-*.jsonl")
    for name, R in (("privrank", P), ("control", C)):
        if R:
            w = sum(r["won"] for r in R.values())
            p, lo, hi = wilson(w, len(R))
            print(f"{name}: {w}/{len(R)} = {p:.1%} (95% CI {lo:.1%}-{hi:.1%})")
    if P:
        ov = [sum(1 for d in r.get("decisions") or [] if d and d.get("privrank", {}).get("override")) for r in P.values()]
        acted = [sum(1 for d in r.get("decisions") or [] if d and "privrank" in d) for r in P.values()]
        turns = defaultdict(int)
        for r in P.values():
            for k, d in enumerate(r.get("decisions") or []):
                if d and d.get("privrank", {}).get("override"):
                    turns[k] += 1
        print(f"privrank: overrides per game {st.mean(ov):.2f} (of {st.mean(acted):.2f} turns it scored); "
              f"games with an override {sum(o > 0 for o in ov)}/{len(ov)}; by turn {dict(sorted(turns.items()))}")
    if P and C:
        paired("privrank", P, "control", C)
        same = [k for k in P.keys() & C.keys()
                if not any(d and d.get("privrank", {}).get("override") for d in P[k].get("decisions") or [])]
        match = sum(P[k]["guess_list"] == C[k]["guess_list"] for k in same)
        print(f"  reproducibility: {match}/{len(same)} games without an override match the control guess for guess")
    if args.baseline:
        B = load(args.baseline)
        for name, R in (("privrank", P), ("control", C)):
            if R:
                paired(name, R, "baseline", B)


if __name__ == "__main__":
    main()
