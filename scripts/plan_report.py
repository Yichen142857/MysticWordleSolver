"""Report on a planner run, paired with the v7 run it should match.

  python scripts/plan_report.py --baseline results/hard-track/val-hard-exact-v7det.jsonl \
      results/planner/val-lost-s3.jsonl results/planner/val-won-s3.jsonl

The planner plays exactly like v7 until it first overrides a guess, so:
- games with no override must have the same guesses as v7 (a sanity check: a
  mismatch means the v7 run was not reproducible, e.g. a wall-clock cap);
- the planner's effect is all in the games where it overrode at least once:
  wins there are compared with v7's on the same seeds.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path


def load(*paths):
    rows = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines() if line.strip()]
    return {(r["n"], r["game"]): r for r in rows if "error" not in r}


def sign_test(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def plans(r):
    return [t["plan"] for t in r.get("turn_stats", []) if "plan" in t]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("planner", nargs="+", help="planner result file(s)")
    ap.add_argument("--baseline", required=True, help="the v7 run on the same seeds")
    args = ap.parse_args()
    P, B = load(*args.planner), load(args.baseline)
    keys = sorted(set(P) & set(B))
    print(f"{len(keys)} paired games ({len(P)} in planner file, {len(B)} in baseline)")

    skipped, turns, changes, secs = Counter(), 0, 0, []
    for k in keys:
        for p in plans(P[k]):
            if "skipped" in p:
                skipped[p["skipped"]] += 1
            else:
                turns += 1
                changes += p.get("changed", False)
                secs.append(p.get("seconds", 0.0))
    print(f"planned turns: {turns}, overrides: {changes}, skipped: {dict(skipped)}")
    if secs:
        print(f"planning time per turn: mean {sum(secs) / len(secs):.2f} s, max {max(secs):.2f} s")

    changed = [k for k in keys if any(p.get("changed") for p in plans(P[k]))]
    same = [k for k in keys if k not in changed]
    mismatch = [k for k in same if P[k]["guess_list"] != B[k]["guess_list"]]
    print(f"\nno override: {len(same)} games; guesses identical to v7 in {len(same) - len(mismatch)}"
          + (f" (MISMATCH in {', '.join(f'N{n}g{g}' for n, g in mismatch)})" if mismatch else ""))

    only_p = sum(P[k]["won"] and not B[k]["won"] for k in changed)
    only_b = sum(B[k]["won"] and not P[k]["won"] for k in changed)
    print(f"overrode at least once: {len(changed)} games")
    print(f"  wins: planner {sum(P[k]['won'] for k in changed)}, v7 {sum(B[k]['won'] for k in changed)}; "
          f"won only by planner {only_p}, only by v7 {only_b}, sign test p = {sign_test(only_p, only_b):.3f}")
    print(f"  targets solved: planner {sum(P[k]['n_solved'] for k in changed)}, "
          f"v7 {sum(B[k]['n_solved'] for k in changed)}")
    for k in changed:
        tag = "=" if P[k]["won"] == B[k]["won"] else ("+" if P[k]["won"] else "-")
        n_ch = sum(bool(p.get("changed")) for p in plans(P[k]))
        print(f"   {tag} N{k[0]}g{k[1]}: planner {'won' if P[k]['won'] else 'lost'} "
              f"({P[k]['n_solved']}/{k[0]}), v7 {'won' if B[k]['won'] else 'lost'} ({B[k]['n_solved']}/{k[0]}), "
              f"{n_ch} override(s)")
    print(f"\nall paired games: planner {sum(P[k]['won'] for k in keys)}, v7 {sum(B[k]['won'] for k in keys)} wins")


if __name__ == "__main__":
    main()
