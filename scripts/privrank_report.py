"""Paired report for privrank: wins against the control, overrides, and how early coverage completes.

  python scripts/privrank_report.py --split val                                  # v1 vs control
  python scripts/privrank_report.py --split val --model privrank-v2 --compare privrank
  python scripts/privrank_report.py --split val --model privrank-v2 --skip-n 4  # v2, N = 4 left to v7
  python scripts/privrank_report.py --split test --games 50 99 --model privrank-v2   # fresh test games only
  python scripts/privrank_report.py --split val --baseline 'results/alloc/val-exact-N*.jsonl'

Runs are read from {dir}/{split}-{name}-h*.jsonl (name = privrank, privrank-v2, control, ...).

control = v7-det with full_candidates, which plays exactly like privrank until privrank's first
override, so games without an override must match guess for guess (checked below). The same
identity makes --skip-n exact: a privrank that never overrides on those N plays the control's
games, so its result there is the control's (the agent option is skip_n).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(spec, games=None):
    rows = {}
    for p in sorted(glob.glob(spec)):
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r and (games is None or games[0] <= r["game"] <= games[1]):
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


def overrides(r):
    return sum(1 for d in r.get("decisions") or [] if d and d.get("privrank", {}).get("override"))


def summary(name, R):
    w = sum(r["won"] for r in R.values())
    p, lo, hi = wilson(w, len(R))
    print(f"{name}: {w}/{len(R)} = {p:.1%} (95% CI {lo:.1%}-{hi:.1%})")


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
    ap.add_argument("--model", default="privrank", help="run name of the model (privrank = v1, privrank-v2, ...)")
    ap.add_argument("--control", default="control")
    ap.add_argument("--compare", help="another model run to compare on the same games, e.g. privrank")
    ap.add_argument("--skip-n", type=int, nargs="*", default=[],
                    help="also report the model with these N left to v7 (exact, from the control's games)")
    ap.add_argument("--games", type=int, nargs=2, metavar=("FIRST", "LAST"),
                    help="only these game indices of each N (e.g. 50 99 for the fresh test games)")
    ap.add_argument("--baseline", help="quoted glob of another run on the same games, e.g. results/alloc/val-exact-N*.jsonl")
    args = ap.parse_args()
    get = lambda name: load(f"{args.dir}/{args.split}-{name}-h*.jsonl", args.games)  # noqa: E731
    P, C = get(args.model), get(args.control)
    Q = get(args.compare) if args.compare else {}
    if args.games:
        print(f"games {args.games[0]}-{args.games[1]} of each N only")
    for name, R in ((args.model, P), (args.control, C), (args.compare, Q)):
        if R:
            summary(name, R)
    if not P:
        print(f"no runs named {args.model} in {args.dir} for split {args.split}")
    if P:
        ov = [overrides(r) for r in P.values()]
        acted = [sum(1 for d in r.get("decisions") or [] if d and "privrank" in d) for r in P.values()]
        turns = defaultdict(int)
        for r in P.values():
            for k, d in enumerate(r.get("decisions") or []):
                if d and d.get("privrank", {}).get("override"):
                    turns[k] += 1
        print(f"{args.model}: overrides per game {st.mean(ov):.2f} (of {st.mean(acted):.2f} turns it scored); "
              f"games with an override {sum(o > 0 for o in ov)}/{len(ov)}; by turn {dict(sorted(turns.items()))}")
    if P and C:
        paired(args.model, P, args.control, C)
        same = [k for k in P.keys() & C.keys() if overrides(P[k]) == 0]
        match = sum(P[k]["guess_list"] == C[k]["guess_list"] for k in same)
        print(f"  reproducibility: {match}/{len(same)} games without an override match the control guess for guess")
        if args.skip_n:
            S = {k: (C[k] if k[0] in args.skip_n else r) for k, r in P.items() if k in C}
            name = f"{args.model} without N={','.join(map(str, args.skip_n))}"
            summary(name, S)
            paired(name, S, args.control, C)
    if P and Q:
        paired(args.model, P, args.compare, Q)
    if args.baseline:
        B = load(args.baseline, args.games)
        for name, R in ((args.model, P), (args.control, C)):
            if R:
                paired(name, R, "baseline", B)


if __name__ == "__main__":
    main()
