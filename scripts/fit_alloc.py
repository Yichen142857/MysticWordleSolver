"""Fit the compute-allocation controller from counterfactual turns (scripts/alloc_data.py).

  python scripts/fit_alloc.py results/alloc/data-train-*.jsonl --out models/alloc-v1.json

Target: does the guess with the low budget differ from the guess with the high
budget (y = 1)? A logistic model on the turn-start features predicts it. A policy
then gives a turn the low budget if p < t_lo, the high budget if p >= t_hi, and
v7's budget otherwise. The thresholds maximize how often the chosen budget's
guess equals the high budget's guess (the best decision available here), subject
to mean CP-SAT work per turn (measured, boosts included) not exceeding v7-det's on
the same turns. The hand-made schedule (low budget for the first k0 guesses, high
once slack <= s0) is fitted the same way, as the ablation.

Games are split 80/20 (by game) to report held-out numbers; the saved model is then
refitted on all games. Offline gate: if the learned policy's held-out agreement is
not clearly above v7-det's (every turn at the default budget) at equal work, the
paired val runs are not worth their cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mystic_wordle.baselines.alloc import FEATURES, fit_logistic, predict, vector  # noqa: E402

LEVELS = ("lo", "default", "hi")


def load(paths):
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            for t in g["turns"]:
                if t.get("features") is None:
                    continue
                rows.append({"game": (g["n"], g["game"]), "k": t["k"], "x": vector(t["features"]),
                             "slack": round(t["features"]["slack"] * 12), **{lv: t[lv] for lv in LEVELS}})
    return rows


def arrays(rows):
    X = np.stack([r["x"] for r in rows])
    same = {lv: np.array([r[lv]["guess"] == r["hi"]["guess"] for r in rows]) for lv in LEVELS}
    det = {lv: np.array([r[lv]["cp_det"] for r in rows]) for lv in LEVELS}
    hit = {lv: np.array([r[lv]["hit"] for r in rows]) for lv in LEVELS}
    k = np.array([r["k"] for r in rows])
    slack = np.array([r["slack"] for r in rows])
    return X, same, det, hit, k, slack


def evaluate(level, same, det, hit):
    """level: array of 0/1/2 (lo/default/hi) per turn -> agreement with hi, mean work, hit rate."""
    idx = np.arange(len(level))
    S = np.stack([same[lv] for lv in LEVELS], 1)
    D = np.stack([det[lv] for lv in LEVELS], 1)
    H = np.stack([hit[lv] for lv in LEVELS], 1)
    return {"agree": float(S[idx, level].mean()), "work": float(D[idx, level].mean()),
            "hits": float(H[idx, level].mean()), "share_lo": float((level == 0).mean()),
            "share_hi": float((level == 2).mean())}


def learned_levels(p, t_lo, t_hi):
    return np.where(p < t_lo, 0, np.where(p >= t_hi, 2, 1))


def schedule_levels(k, slack, k0, s0):
    return np.where(slack <= s0, 2, np.where(k < k0, 0, 1))


def best(candidates, same, det, hit, cap):
    """Highest agreement among candidate level arrays whose mean work <= cap."""
    top = None
    for params, level in candidates:
        ev = evaluate(level, same, det, hit)
        if ev["work"] <= cap + 1e-9 and (top is None or ev["agree"] > top[1]["agree"]):
            top = (params, ev)
    return top


def fit_policies(X, same, det, hit, k, slack, l2):
    y = (~same["lo"]).astype(float)
    w = fit_logistic(X, y, l2)
    p = predict(w, X)
    cap = det["default"].mean()
    qs = np.unique(np.quantile(p, np.linspace(0, 1, 41)))
    qs = np.concatenate([[-1.0], qs, [2.0]])
    cands = [((a, b), learned_levels(p, a, b)) for a in qs for b in qs if a <= b]
    learned = best(cands, same, det, hit, cap)
    sched = best([((k0, s0), schedule_levels(k, slack, k0, s0)) for k0 in range(0, 13) for s0 in [-99, *range(-1, 8)]],
                 same, det, hit, cap)
    return w, learned, sched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("--lo-mult", type=float, default=0.25)
    ap.add_argument("--hi-mult", type=float, default=4.0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "alloc-v1.json")
    args = ap.parse_args()
    rows = load(args.data)
    games = sorted({r["game"] for r in rows})
    print(f"{len(rows)} counterfactual turns from {len(games)} games")
    if len(games) < 5:
        sys.exit("need at least 5 games")
    X, same, det, hit, k, slack = arrays(rows)
    print(f"guess changes with the high budget: low {np.mean(~same['lo']):.1%}, default {np.mean(~same['default']):.1%}")
    print(f"mean CP-SAT work per turn: low {det['lo'].mean():.1f}, default {det['default'].mean():.1f}, "
          f"high {det['hi'].mean():.1f}\n")

    rng = np.random.default_rng(0)
    test_games = set(map(tuple, rng.permutation(np.array(games))[: max(1, len(games) // 5)]))
    te = np.array([r["game"] in test_games for r in rows])
    tr = ~te
    sub = lambda d, m: {lv: v[m] for lv, v in d.items()}  # noqa: E731
    w, learned, sched = fit_policies(X[tr], sub(same, tr), sub(det, tr), sub(hit, tr), k[tr], slack[tr], args.l2)
    print(f"held-out ({te.sum()} turns, {len(test_games)} games), policies fitted on the other games:")
    print("| policy | agree with high budget | mean work per turn | true-target guesses | share low | share high |")
    print("|---|---|---|---|---|---|")
    lv_te = {
        "v7-det (all default)": np.ones(te.sum(), dtype=int),
        "learned": learned_levels(predict(w, X[te]), *learned[0]) if learned else None,
        "schedule": schedule_levels(k[te], slack[te], *sched[0]) if sched else None,
        "all high (not equal work)": np.full(te.sum(), 2),
    }
    for name, level in lv_te.items():
        if level is None:
            print(f"| {name} | no feasible thresholds | | | | |")
            continue
        ev = evaluate(level, sub(same, te), sub(det, te), sub(hit, te))
        print(f"| {name} | {ev['agree']:.3f} | {ev['work']:.1f} | {ev['hits']:.3f} | {ev['share_lo']:.2f} | "
              f"{ev['share_hi']:.2f} |")

    w, learned, sched = fit_policies(X, same, det, hit, k, slack, args.l2)
    if learned is None or sched is None:
        sys.exit("no budget-feasible thresholds on all games")
    out = {"features": FEATURES, "weights": [float(v) for v in w], "t_lo": float(learned[0][0]),
           "t_hi": float(learned[0][1]), "lo_mult": args.lo_mult, "hi_mult": args.hi_mult,
           "schedule": {"k0": int(sched[0][0]), "s0": int(sched[0][1])},
           "fit": {"turns": len(rows), "games": len(games), "learned": learned[1], "schedule": sched[1],
                   "v7_work_per_turn": float(det["default"].mean())}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nall games: learned t_lo {out['t_lo']:.3f} t_hi {out['t_hi']:.3f} -> {learned[1]}")
    print(f"           schedule k0 {out['schedule']['k0']} s0 {out['schedule']['s0']} -> {sched[1]}")
    print(f"saved {args.out}")
    print("weights: " + ", ".join(f"{n}={v:+.2f}" for n, v in zip(FEATURES, w)))


if __name__ == "__main__":
    main()
