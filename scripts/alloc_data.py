"""Counterfactual turns for the compute-allocation controller (README: "Compute allocation").

  python scripts/alloc_data.py --n 4 --games 10 --game-start 0 --workers 4 \
      --out results/alloc/data-train-N4-c0.jsonl

Plays train-split games with v7-det (hard track by default). On every turn after the
first, with probability --p-fork, the solver is forked before it acts and the same
turn is also played with lo_mult x and hi_mult x v7's CP-SAT budget, from the same
state with the same random numbers (numba's generator is reseeded identically for
each version). The game then continues with v7's own guess, so the states are v7's.

One JSON line per game: n, game, seed, won, and for each forked turn the features
known before the search (baselines/alloc.py), and per budget level (lo / default /
hi) the guess, the CP-SAT work used, consistent decoders after the turn, whether
coverage was complete, the decision mode and whether the guess is a true unsolved
target. Resume-safe (--resume skips finished games).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402
from mystic_wordle.baselines import kernels as K  # noqa: E402
from mystic_wordle.baselines.alloc import AllocSolver, fork  # noqa: E402
from mystic_wordle.game import default_budget  # noqa: E402

SEED_STRIDE = 1_000_003  # as in evaluate.py: seed = seed_base + n * SEED_STRIDE + game

_W = {}


def _init(cfg):
    d = Dictionary.load()
    _W["cfg"] = cfg
    _W["env"] = WordleEnv(d, TargetSampler(d.target_pool(cfg["split"])), CipherSampler("random"),
                          budget_fn=lambda n: default_budget(n, cfg["track"]))
    _W["agent"] = AllocSolver(d, preset="v7", cp_det=cfg["cp_det"], boost_det=cfg["boost_det"])


def _play(job):
    n, g = job
    cfg, env, agent = _W["cfg"], _W["env"], _W["agent"]
    seed = cfg["seed_base"] + n * SEED_STRIDE + g
    rng = np.random.default_rng([seed, 77])
    obs, _ = env.reset(seed, n=n)
    agent.reset(obs, seed)
    unsolved_targets = lambda o: {t for t, s in zip(env.state.targets, o["solved"]) if not s}  # noqa: E731
    turns, done, t0 = [], False, time.time()
    while not done:
        k = len(obs["history"])
        forked = k >= 1 and rng.random() < cfg["p_fork"]
        if forked:
            snap = fork(agent)
            x = int(rng.integers(2 ** 31))
            K.seed_rng(x)
        targets_now = unsolved_targets(obs)
        guess = agent.act(obs)
        if forked:
            st = agent.stats[-1] if agent.stats and "alloc" in agent.stats[-1] else None
            rec = {"k": k, "budget_left": obs["budget_left"], "features": st["alloc"]["features"] if st else None,
                   "default": _summary(agent, guess, targets_now)}
            for level, mult in (("lo", cfg["lo_mult"]), ("hi", cfg["hi_mult"])):
                c = fork(snap)
                c.cp_det = cfg["cp_det"] * mult
                K.seed_rng(x)
                rec[level] = _summary(c, c.act(obs), targets_now)
            if rec["features"] is not None:
                turns.append(rec)
        obs, _, done, _, _ = env.step(guess)
    return {"n": n, "game": g, "seed": seed, "won": bool(env.state.won), "n_solved": int(sum(obs["solved"])),
            "guesses": len(obs["history"]), "seconds": round(time.time() - t0, 1), "turns": turns}


def _summary(agent, guess, targets_now):
    st = agent.stats[-1] if agent.stats else {}
    d = agent.last_decision or {}
    return {"guess": guess, "cp_det": st.get("cp_det", 0.0), "consistent": st.get("consistent", 0),
            "complete": bool(st.get("complete", False)), "mode": d.get("mode"), "hit": guess in targets_now}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train")
    ap.add_argument("--track", default="hard", choices=["standard", "hard"])
    ap.add_argument("--n", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--game-start", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--cp-det", type=float, default=55.3)
    ap.add_argument("--boost-det", type=float, default=77.4)
    ap.add_argument("--lo-mult", type=float, default=0.25)
    ap.add_argument("--hi-mult", type=float, default=4.0)
    ap.add_argument("--p-fork", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.split != "train":
        print("warning: controller data should come from the train split", flush=True)
    jobs = [(n, g) for n in args.n for g in range(args.game_start, args.game_start + args.games)]
    if args.resume and args.out.exists():
        done = set()
        for line in args.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["n"], r["game"]))
        jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} games to play", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in ("split", "track", "seed_base", "cp_det", "boost_det", "lo_mult", "hi_mult",
                                         "p_fork")}
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool, args.out.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_play, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{i}/{len(jobs)} games ({time.time() - t0:.0f} s): N{r['n']}g{r['game']} "
                  f"{'won' if r['won'] else 'lost'}, {len(r['turns'])} forked turns", flush=True)


if __name__ == "__main__":
    main()
