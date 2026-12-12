"""Paired comparison of two evaluation runs on the same games.

  python scripts/compare_runs.py results/hard-track/val-hard-exact-v7det.jsonl \
      results/hard-track/val-hard-exact-v7det-cal.jsonl

Games are matched by (N, game index). Reports wins for A and B, the discordant
games (won by only one), an exact two-sided sign test on those, per-N counts,
and how many games had identical guess lists (a reproducibility check when A
and B used the same settings).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load(spec):
    """A results file, or a quoted glob / comma-separated list of files (e.g. one file per N)."""
    import glob
    paths = []
    for part in str(spec).split(","):
        paths += sorted(glob.glob(part)) or [part]
    rows = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines() if line.strip()]
    return {(r["n"], r["game"]): r for r in rows if "error" not in r}


def work(r):
    """CP-SAT deterministic work of a game (sum over its turns), None if not recorded."""
    ts = r.get("turn_stats") or []
    vals = [t["cp_det"] for t in ts if "cp_det" in t]
    return sum(vals) if vals else None


def sign_test(a_only: int, b_only: int) -> float:
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="results file, or a quoted glob / comma list of files")
    ap.add_argument("b", help="results file, or a quoted glob / comma list of files")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    keys = sorted(A.keys() & B.keys())
    if not keys:
        raise SystemExit("no common games")
    budgets = {(A[k]["budget"] - k[0], B[k]["budget"] - k[0]) for k in keys}
    if any(a != b for a, b in budgets):
        print(f"WARNING: the runs used different budgets: {sorted(budgets)}")
    na, nb = (A[keys[0]].get("label") or A[keys[0]]["agent"]), (B[keys[0]].get("label") or B[keys[0]]["agent"])
    by_n = defaultdict(lambda: [0, 0, 0, 0])
    for k in keys:
        a, b = A[k]["won"], B[k]["won"]
        c = by_n[k[0]]
        c[0] += a; c[1] += b; c[2] += a and not b; c[3] += b and not a
    wa = sum(v[0] for v in by_n.values()); wb = sum(v[1] for v in by_n.values())
    ao = sum(v[2] for v in by_n.values()); bo = sum(v[3] for v in by_n.values())
    same = sum(A[k].get("guess_list") == B[k].get("guess_list") for k in keys)
    print(f"A = {args.a} ({na})\nB = {args.b} ({nb})\n{len(keys)} common games")
    print(f"wins: A {wa} ({wa / len(keys):.1%}), B {wb} ({wb / len(keys):.1%}), difference {(wb - wa) / len(keys):+.1%}")
    print(f"won only by A: {ao}, only by B: {bo}, two-sided sign test p = {sign_test(ao, bo):.4f}")
    print(f"targets solved: A {sum(A[k]['n_solved'] for k in keys)}, B {sum(B[k]['n_solved'] for k in keys)} "
          f"of {sum(k[0] for k in keys)}")
    print(f"identical guess lists: {same} of {len(keys)}")
    wa_, wb_ = [work(A[k]) for k in keys], [work(B[k]) for k in keys]
    if all(v is not None for v in wa_ + wb_):
        print(f"CP-SAT work per game (deterministic units): A {sum(wa_) / len(keys):.0f}, B {sum(wb_) / len(keys):.0f} "
              f"(B/A = {sum(wb_) / max(sum(wa_), 1e-9):.2f})")
    print("\n| N | games | A wins | B wins | only A | only B |\n|---|---|---|---|---|---|")
    for n in sorted(by_n):
        g = sum(1 for k in keys if k[0] == n)
        print(f"| {n} | {g} | {by_n[n][0]} | {by_n[n][1]} | {by_n[n][2]} | {by_n[n][3]} |")


if __name__ == "__main__":
    main()
