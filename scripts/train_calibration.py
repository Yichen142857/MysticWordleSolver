"""Train the solve-probability calibrator from exact-solver decision records.

  python scripts/train_calibration.py results/demos/train-hard-v7det.jsonl \
      --eval results/hard-track/val-hard-exact-v7det-decisions.jsonl --out models/calibration-v1.json

Training files: evaluate.py output recorded with --record-decisions, on the
train pool. --eval files are only scored (raw v7 probability vs calibrated), so
use val-pool records there. With --holdout F and no --eval, a fraction F of the
training games (split by game) is held out instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mystic_wordle.calibration import FEATURES, Calibrator, examples_from_rows, metrics  # noqa: E402


def load(paths):
    return [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]


def report(name, raw, cal, y):
    m_raw, m_cal = metrics(raw, y), metrics(cal, y)
    print(f"\n{name}: {len(y)} (target, word) examples, {int(y.sum())} true")
    print(f"  log loss  raw {m_raw['log_loss']:.4f}  calibrated {m_cal['log_loss']:.4f}")
    print(f"  Brier     raw {m_raw['brier']:.4f}  calibrated {m_cal['brier']:.4f}")
    for label, m in (("raw v7 probability", m_raw), ("calibrated", m_cal)):
        print(f"  reliability, {label}: predicted bin | count | mean predicted | observed")
        for b, c, mp, ob in m["reliability"]:
            print(f"    {b:>9s} | {c:6d} | {mp:.3f} | {ob:.3f}")
    hi = raw >= 0.95
    if hi.any():
        print(f"  raw p >= 0.95: {hi.sum()} examples, right {y[hi].mean():.0%}; "
              f"calibrated estimate for them: {cal[hi].mean():.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train", nargs="+", type=Path)
    ap.add_argument("--eval", nargs="*", type=Path, default=[])
    ap.add_argument("--holdout", type=float, default=0.0, help="fraction of training games held out (by game)")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "calibration-v1.json")
    args = ap.parse_args()
    missing = [str(p) for p in [*args.train, *args.eval] if not p.exists()]
    if missing:
        sys.exit("file(s) not found: " + ", ".join(missing))

    rows = load(args.train)
    X, y, gid = examples_from_rows(rows)
    if len(y) == 0:
        sys.exit("no decision records found: run evaluate.py with --record-decisions")
    raw_col = FEATURES.index("logit_p")
    raw = 1 / (1 + np.exp(-X[:, raw_col]))
    if args.holdout and not args.eval:
        games = sorted(set(gid))
        rng = np.random.default_rng(0)
        held = set(map(tuple, rng.permutation(np.array(games, dtype=object))[: int(len(games) * args.holdout)]))
        te = np.array([g in held for g in gid])
        cal = Calibrator().fit(X[~te], y[~te], l2=args.l2)
        report(f"held-out training games ({len(held)} of {len(games)})", raw[te], cal.predict(X[te]), y[te])
    cal = Calibrator().fit(X, y, l2=args.l2)
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in args.train}
    cal.meta = {"trained_on": sources, "games": len(set(gid)), "examples": int(len(y)), "l2": args.l2}
    cal.save(args.out)  # saved before evaluating, so an evaluation problem cannot lose the model
    print(f"saved {args.out}")
    report("training data (in-sample)", raw, cal.predict(X), y)
    for f in args.eval:
        Xe, ye, _ = examples_from_rows(load([f]))
        if len(ye):
            report(f"evaluation: {f.name}", 1 / (1 + np.exp(-Xe[:, raw_col])), cal.predict(Xe), ye)
        else:
            print(f"\n{f.name}: no decision records (was it run with --record-decisions?)")
    print("weights:", ", ".join(f"{n}={w:+.3f}" for n, w in zip(FEATURES, cal.w)))


if __name__ == "__main__":
    main()
