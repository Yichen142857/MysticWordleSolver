"""Loss analysis for exact-solver runs recorded with --record-decisions.

  python scripts/analyze_losses.py results/hard-track/val-hard-exact-v7det-decisions.jsonl

Reports:
  1. Reliability of the solver's top-1 word at P >= 0.95, by the number of
     consistent particles backing it (0 = no consistent particle: the beliefs
     come from the least-inconsistent fallback particle).
  2. Solve attempts (guesses with P(solve) >= 0.25): accuracy before and in the
     forced phase (budget left = unsolved targets), and wrong attempts per game.
  3. Each lost game classified by the solver's belief at its last decision about
     the targets it left unsolved: knew the answer (true word top-1 at p >= 0.9),
     near coin-flip (rank 1-2, p >= 0.3), still ambiguous (in top 5), or wrong
     posterior (true word not in the top 5).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ATTEMPT = 0.25


def timeline(r):
    T, G = r["targets"], r["guess_list"]
    solved_at = {i: next((k for k, g in enumerate(G) if g == t), None) for i, t in enumerate(T)}
    turns = []
    for k, d in enumerate(r["decisions"]):
        unsolved = [i for i in range(len(T)) if solved_at[i] is None or solved_at[i] >= k]
        ptrue, rank, top1 = {}, {}, {}
        for i in unsolved:
            top = d["marginals"].get(str(i), [])
            words = [w for w, _ in top]
            ptrue[i] = next((p for w, p in top if w == T[i]), 0.0)
            rank[i] = words.index(T[i]) + 1 if T[i] in words else None
            top1[i] = tuple(top[0]) if top else (None, 0.0)
        turns.append(dict(k=k, mode=d["mode"], p_solve=d.get("p_solve", 0.0), support=d["support"],
                          unsolved=unsolved, ptrue=ptrue, rank=rank, top1=top1, hit=G[k] in T,
                          left=r["budget"] - k))
    return turns, solved_at


def bucket(s):
    return "0" if s <= 0 else "1" if s == 1 else "2-3" if s <= 3 else "4-15" if s <= 15 else "16+"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    rows = [json.loads(line) for p in args.files for line in p.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r and r.get("decisions")]
    if not rows:
        raise SystemExit("no rows with decision records (run evaluate.py with --record-decisions)")
    print(f"{len(rows)} games, {sum(r['won'] for r in rows)} won")

    cal = defaultdict(lambda: [0, 0])
    att = defaultdict(lambda: [0, 0])
    wrong = {True: [], False: []}
    for r in rows:
        turns, _ = timeline(r)
        w = 0
        for t in turns:
            for i in t["unsolved"]:
                word, p = t["top1"][i]
                if p >= 0.95:
                    c = cal[bucket(t["support"])]
                    c[0] += word == r["targets"][i]
                    c[1] += 1
            if t["p_solve"] >= ATTEMPT:
                ph = "free" if t["left"] > len(t["unsolved"]) else "forced"
                att[ph][0] += t["hit"]
                att[ph][1] += 1
                w += not t["hit"]
        wrong[r["won"]].append(w)
    print("\n1. Top-1 word at P >= 0.95: share that is the true target, by consistent particles")
    for b in ("0", "1", "2-3", "4-15", "16+"):
        k, n = cal[b]
        print(f"   {b:>4s} particles: {k}/{n}" + (f" = {k / n:.0%}" if n else ""))
    print(f"\n2. Solve attempts (P(solve) >= {ATTEMPT})")
    for ph in ("free", "forced"):
        k, n = att[ph]
        if n:
            print(f"   {ph:6s} phase: {k}/{n} correct ({k / n:.0%})")
    for won in (True, False):
        if wrong[won]:
            print(f"   wrong attempts per {'won' if won else 'lost'} game: {st.mean(wrong[won]):.2f}")

    cats, names = Counter(), defaultdict(list)
    for r in rows:
        if r["won"]:
            continue
        turns, solved_at = timeline(r)
        last = turns[-1]
        states = []
        for i, v in solved_at.items():
            if v is not None:
                continue
            rank, p = last["rank"].get(i), last["ptrue"].get(i, 0.0)
            states.append("known" if rank == 1 and p >= 0.9 else "coin" if rank is not None and p >= 0.3
                          else "amb" if rank is not None else "wrong")
        c = ("wrong posterior (true word not in top 5)" if "wrong" in states
             else "knew the answer, ran out of guesses" if all(s == "known" for s in states)
             else "near coin-flip (true word rank 1-2, p >= 0.3)" if all(s in ("known", "coin") for s in states)
             else "still ambiguous (true word in top 5, low p)")
        cats[c] += 1
        names[c].append(f"N{r['n']}g{r['game']}")
    print(f"\n3. Lost games ({sum(cats.values())}) by belief at the last decision")
    for c, k in cats.most_common():
        print(f"   {k:3d}  {c}: {', '.join(names[c])}")


if __name__ == "__main__":
    main()
