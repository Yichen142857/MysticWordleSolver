"""How good is a guide on real v7 states? (no CP-SAT; minutes, not hours)

  python scripts/guide_diagnostics.py --guides lmf0 models/guide-v1.pt --limit 200

Replays recorded val turns (default: the turns v7-det ended with no consistent
decoder, as in bench_guide.py; --which all for every turn) and reports, per guide:

1. Accuracy with 0%, 25% and 50% of the active letters fixed to their true values
   (open letters only): the same numbers train_guide.py logs on generated games, so
   the gap shows how far real hard states are from the training distribution.
2. Calibration with nothing fixed: active letters binned by the guide's top
   probability, with the share that is right in each bin.
3. The confidence cascade (search.confident_partial) at several thresholds: how many
   letters it fixes per state and in how many states every fixed letter is right.
   Fixing is only safe if that share is high: one wrong letter makes the partial
   decoder a dead end for CP-SAT.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402
from mystic_wordle.guidance.constraints import Lexicon  # noqa: E402
from mystic_wordle.guidance.examples import random_fixed  # noqa: E402
from mystic_wordle.guidance.predictors import make_predictor  # noqa: E402
from mystic_wordle.guidance.replay import replay, states_from  # noqa: E402
from mystic_wordle.guidance.search import confident_partial  # noqa: E402

BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0001]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[str(ROOT / "results/hard-track/val-hard-exact-v7det-decisions.jsonl")])
    ap.add_argument("--split", default="val")
    ap.add_argument("--which", choices=["nodecoder", "all"], default="nodecoder")
    ap.add_argument("--guides", nargs="+", default=["lmf0", "models/guide-v1.pt"])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    d = Dictionary.load()
    words = sorted(d.targets)
    lex = Lexicon(words)
    env = WordleEnv(d, TargetSampler(d.target_pool(args.split)), CipherSampler("random"), budget_fn=lambda n: 64)
    states = states_from(args.runs, args.limit, which=args.which)
    rebuilt = [r for r in (replay(env, s) for s in states) if r is not None]
    print(f"{len(rebuilt)} states ({args.which}) from {', '.join(Path(p).name for p in args.runs)}\n")

    for spec in args.guides:
        pred = make_predictor(spec, words, args.device)
        rng = np.random.default_rng(args.seed)
        print(f"=== guide {spec}")
        acc = {f: [0, 0, 0] for f in (0.0, 0.25, 0.5)}  # right top-1, right top-3, letters
        conf, right = [], []
        for obs, truth, act in rebuilt:
            fixed_list = [random_fixed(rng, act, truth, f) for f in acc]
            qs = pred.predict(obs, fixed_list)
            for (f, fx), q in zip(zip(acc, fixed_list), qs):
                for x in act:
                    if fx[x] >= 0:
                        continue
                    order = np.argsort(-q[x])
                    acc[f][0] += int(order[0] == truth[x])
                    acc[f][1] += int(truth[x] in order[:3])
                    acc[f][2] += 1
                    if f == 0.0:
                        conf.append(float(q[x].max()))
                        right.append(int(order[0] == truth[x]))
        print("accuracy on open letters (compare train_guide.jsonl on generated games):")
        for f, (a1, a3, n) in acc.items():
            print(f"  {int(f * 100):>2}% fixed: top-1 {a1 / max(n, 1):.3f}  top-3 {a3 / max(n, 1):.3f}  ({n} letters)")
        conf, right = np.array(conf), np.array(right)
        print("calibration, nothing fixed: top probability | letters | share right")
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            s = (conf >= lo) & (conf < hi)
            if s.any():
                print(f"  {lo:.2f}-{min(hi, 1.0):.2f} | {int(s.sum()):5d} | {right[s].mean():.3f}")
        print("confidence cascade: tau | mean letters fixed | states with >= 1 fixed | all fixed letters right")
        for tau in args.taus:
            nfix, allright, anyfix = [], 0, 0
            for obs, truth, act in rebuilt:
                r = confident_partial(obs, pred, lex, tau=tau)
                fx = r["d"]
                sel = [x for x in act if fx[x] >= 0]
                nfix.append(len(sel))
                if sel:
                    anyfix += 1
                    allright += int(all(fx[x] == truth[x] for x in sel))
            print(f"  {tau:.2f} | {np.mean(nfix):.1f} of {np.mean([a.size for _, _, a in rebuilt]):.1f} | "
                  f"{anyfix}/{len(rebuilt)} | {allright}/{anyfix}")
        print()


if __name__ == "__main__":
    main()
