"""Calibrate fixed-work CP-SAT budgets for the exact solver.

The v7 solver gives CP-SAT 25 s per turn (60 s on turns with no consistent
particle). Those are wall-clock limits, so results depend on the machine and on
timing noise. CP-SAT also counts "deterministic time": a machine-independent
measure of work. This script plays a few val-pool games with the timed v7
settings, records CP-SAT's deterministic time and wall time on every turn, and
reports the work rate on *this* machine plus the fixed-work settings that match
25 s and 60 s here.

Run it once on the machine whose timed results you want to match (the
c7a.16xlarge used for the v7 runs), fix the printed values in your commands,
and from then on runs are reproducible anywhere.

  python scripts/calibrate_cpsat.py --n 4 6 8 --games 1 --turns 12 --workers 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402
from mystic_wordle.baselines.exact import PRESETS, ExactSolver  # noqa: E402

SEED_BASE = 900_000  # outside the evaluation seeds (evaluate.py uses n * 1_000_003 + game)


def play(job):
    n, g, turns, extra = job
    d = Dictionary.load()
    env = WordleEnv(d, TargetSampler(d.target_pool("val")), CipherSampler("random"))
    agent = ExactSolver(d, preset="v7", **extra)
    seed = SEED_BASE + n * 1000 + g
    obs, _ = env.reset(seed, n=n)
    agent.reset(obs, seed)
    done = False
    t0 = time.time()
    while not done and len(obs["history"]) < turns:
        obs, _, done, _, _ = env.step(agent.act(obs))
    return [dict(n=n, game=g, **{k: t[k] for k in ("K", "cp_det", "cp_wall", "consistent")})
            for t in agent.stats if "cp_det" in t] , time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", nargs="+", type=int, default=[4, 6, 8])
    ap.add_argument("--games", type=int, default=1, help="games per N")
    ap.add_argument("--turns", type=int, default=12, help="play at most this many guesses per game")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--agent-kwargs", default="{}", help="extra ExactSolver settings (JSON), e.g. smaller n_probes")
    ap.add_argument("--out", type=Path, help="also save per-turn records here (JSON lines)")
    ap.add_argument("--json", type=Path, help="write {rate, cp_det, boost_det, ...} here for scripts")
    args = ap.parse_args()

    extra = json.loads(args.agent_kwargs)
    jobs = [(n, g, args.turns, extra) for n in args.n for g in range(args.games)]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = pool.map(play, jobs)
    else:
        results = [play(j) for j in jobs]
    turns = [t for rows, _ in results for t in rows]
    if args.out:
        args.out.write_text("".join(json.dumps(t) + "\n" for t in turns))

    timed = [t for t in turns if t["cp_wall"] >= 1.0]  # skip trivial turns
    if not timed:
        sys.exit("no turn spent >= 1 s in CP-SAT; play more turns or games")
    rate = sum(t["cp_det"] for t in timed) / sum(t["cp_wall"] for t in timed)
    per_turn = sorted(t["cp_det"] / t["cp_wall"] for t in timed)
    q = statistics.quantiles(per_turn, n=4) if len(per_turn) >= 4 else per_turn
    v7 = PRESETS["v7"]
    cp_det = round(rate * v7["cp_seconds"], 1)
    boost_det = round(rate * v7["boost_seconds"], 1)
    print(f"turns measured: {len(timed)} (of {len(turns)}), games: {len(jobs)}, "
          f"wall time {sum(s for _, s in results) / 60:.1f} game-minutes")
    print(f"CP-SAT work rate on this machine: {rate:.3f} deterministic units per second "
          f"(per-turn quartiles {', '.join(f'{x:.3f}' for x in q)})")
    print(f"matching budgets: {v7['cp_seconds']:.0f} s -> cp_det {cp_det}, "
          f"+{v7['boost_seconds']:.0f} s boost -> boost_det {boost_det}")
    if args.json:
        args.json.write_text(json.dumps({"rate": round(rate, 4), "cp_det": cp_det, "boost_det": boost_det,
                                         "turns": len(timed), "games": len(jobs), "workers": args.workers,
                                         "date": time.strftime("%Y-%m-%d %H:%M")}, indent=2) + "\n")
    print("use:")
    print(f"""  --agent-kwargs '{{"exact": {{"preset": "v7", "cp_det": {cp_det}, "boost_det": {boost_det}}}}}'""")


if __name__ == "__main__":
    main()
