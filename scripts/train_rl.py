"""Short RL fine-tune of the candidate reranker on its endgame decisions.

The reranker (mystic_wordle/rerank.py, trained by scripts/train_rerank.py)
copies the exact solver. Most of its lost games end one target short, so this
step lets it learn when to commit a likely word versus probe once the budget
is tight. Only "endgame" turns explore: those with slack = budget_left -
unsolved <= --focus-slack. There the guess is sampled from softmax(logits /
tau); every other turn takes the argmax, as at evaluation.

Algorithm: REINFORCE with a leave-one-out baseline (RLOO). Each round draws
--seeds train-pool games (random cipher, N cycling 4..8) and plays each one
--k times; a rollout's advantage is its return minus the mean return of the
other rollouts of the same game, so the target difficulty cancels. Return =
the game's own reward (+1 per solved target, +2 for a win, -0.02 per guess).
The loss adds --bc-weight x the tie-aware cloning loss on expert demos, which
keeps the policy near the solver on the turns RL does not see.

  python scripts/train_rl.py --init checkpoints/rerank.pt --demos results/demos/train-exact25.jsonl \
      --rounds 12 --seeds 64 --k 2 --workers 64 --out-dir checkpoints/rl

Each round writes <out-dir>/round-XX.pt and appends to <out-dir>/rounds.jsonl
and episodes.jsonl; --resume continues from the last finished round.
Evaluate the result with evaluate.py --agents rerank and the checkpoint.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402
from mystic_wordle.rerank import RerankAgent, featurize, make_policy  # noqa: E402

N_VALUES = (4, 5, 6, 7, 8)


class SamplingRerank(RerankAgent):
    """RerankAgent that samples on endgame turns and records what it sampled."""

    def __init__(self, dictionary, checkpoint, **kw):
        super().__init__(dictionary, checkpoint, **kw)
        self.tau, self.focus_slack, self.rng, self.trace = 1.0, 0, None, []

    def load_weights(self, state_dict):
        self.policy.load_state_dict(state_dict)
        self.policy.eval()

    def _select(self, expert, cands, ctx):
        x = featurize(cands, ctx, kappa=self.kappa)
        with torch.no_grad():
            logits = self.policy(torch.from_numpy(x)[None])[0]
        greedy = int(logits.argmax())
        if ctx["budget_left"] - ctx["unsolved"] > self.focus_slack:
            return cands[greedy][0]
        p = torch.softmax(logits / self.tau, 0).numpy().astype(np.float64)
        a = int(self.rng.choice(len(p), p=p / p.sum()))
        self.trace.append((x, a, a != greedy))
        return cands[a][0]


_W: dict = {}


def _init(cfg):
    torch.set_num_threads(1)
    d = Dictionary.load(zipf_threshold=cfg["zipf"])
    pool = d.target_pool("train", seed=cfg["split_seed"])
    _W["env"] = WordleEnv(d, TargetSampler(pool), CipherSampler("random"), budget_fn=lambda n: n + 16)
    _W["agent"] = SamplingRerank(d, cfg["init"], cp_seconds=cfg["cp_seconds"])
    _W["ver"] = None


def rollout(job):
    try:
        return _rollout(job)
    except Exception:
        import traceback
        return {"job": job[:4], "error": traceback.format_exc()}


def _rollout(job):
    rnd, n, seed, k, ver, blob, tau, focus = job
    env, agent = _W["env"], _W["agent"]
    if _W["ver"] != ver:
        agent.load_weights(torch.load(io.BytesIO(blob), weights_only=True))
        _W["ver"] = ver
    agent.tau, agent.focus_slack, agent.trace = tau, focus, []
    agent.rng = np.random.default_rng([seed, k, rnd])
    obs, _ = env.reset(seed, n=n)
    agent.reset(obs, seed)
    t0, ret, done = time.time(), 0.0, False
    while not done:
        obs, r, done, _, _ = env.step(agent.act(obs))
        ret += r
    s = env.state
    return {"round": rnd, "n": n, "seed": seed, "k": k, "won": bool(s.won), "n_solved": int(sum(s.solved)),
            "guesses": len(s.history), "return": ret, "seconds": round(time.time() - t0, 1),
            "trace": [(x, a, dev) for x, a, dev in agent.trace]}


def pg_loss(net, episodes, tau):
    """-mean over sampled turns of A * log pi_tau(a)."""
    terms = []
    for e in episodes:
        for x, a, _ in e["trace"]:
            lp = torch.log_softmax(net(torch.from_numpy(x)[None])[0] / tau, 0)[a]
            terms.append(-e["adv"] * lp)
    return torch.stack(terms).mean() if terms else torch.zeros(())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, default=ROOT / "checkpoints" / "rerank.pt")
    ap.add_argument("--demos", nargs="+", type=Path, default=[ROOT / "results" / "demos" / "train-exact25.jsonl"])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "rl")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=64, help="games per round")
    ap.add_argument("--k", type=int, default=2, help="rollouts per game (RLOO)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tau", type=float, default=3.0, help="sampling temperature on endgame turns")
    ap.add_argument("--focus-slack", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=4, help="gradient steps per round")
    ap.add_argument("--bc-weight", type=float, default=0.5)
    ap.add_argument("--bc-batch", type=int, default=256)
    ap.add_argument("--cp-seconds", type=float, default=25.0)
    ap.add_argument("--seed-base", type=int, default=300_000)
    ap.add_argument("--zipf", type=float, default=3.0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    import train_rerank as tr

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    kw = ck.get("model_kwargs", {})
    net = make_policy(**kw)
    net.load_state_dict(ck["model"])
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    start = 0
    if args.resume:
        done = sorted(args.out_dir.glob("round-*.pt"))
        if done:
            last = torch.load(done[-1], map_location="cpu", weights_only=False)
            net.load_state_dict(last["model"])
            opt.load_state_dict(last["opt"])
            start = last["round"] + 1
    demos, _ = tr.examples(tr.load(args.demos))
    rng = np.random.default_rng(args.seed_base)
    print(f"{len(demos)} demo decisions for the BC term; starting at round {start}", flush=True)

    cfg = {"zipf": args.zipf, "split_seed": args.split_seed, "init": str(args.init), "cp_seconds": args.cp_seconds}
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        for rnd in range(start, args.rounds):
            t0 = time.time()
            buf = io.BytesIO()
            torch.save(net.state_dict(), buf)
            blob = buf.getvalue()
            jobs = []
            for j in range(args.seeds):
                n = N_VALUES[j % len(N_VALUES)]
                seed = args.seed_base + rnd * 10_000 + j
                jobs += [(rnd, n, seed, k, rnd, blob, args.tau, args.focus_slack) for k in range(args.k)]
            eps, errors = [], 0
            for e in pool.imap_unordered(rollout, jobs):
                if "error" in e:
                    errors += 1
                    print(e["error"], file=sys.stderr, flush=True)
                else:
                    eps.append(e)
            by_seed: dict = {}
            for e in eps:
                by_seed.setdefault(e["seed"], []).append(e)
            used = []
            for group in by_seed.values():
                if len(group) < 2:
                    continue
                tot = sum(e["return"] for e in group)
                for e in group:
                    e["adv"] = e["return"] - (tot - e["return"]) / (len(group) - 1)
                used += group
            sd = np.std([e["adv"] for e in used]) if used else 1.0
            for e in used:
                e["adv"] /= max(sd, 1e-6)

            net.train()
            stats = []
            for _ in range(args.steps):
                pg = pg_loss(net, used, args.tau)
                b = [demos[i] for i in rng.integers(len(demos), size=args.bc_batch)]
                lg, good = tr.logits_of(net, b)
                bc = tr.nll(lg, good).mean()
                loss = pg + args.bc_weight * bc
                opt.zero_grad()
                loss.backward()
                opt.step()
                stats.append((pg.item(), bc.item()))
            net.eval()

            turns = [t for e in eps for t in e["trace"]]
            rec = {"round": rnd, "episodes": len(eps), "errors": errors, "games_paired": len(used) // max(args.k, 1),
                   "win_rate": round(np.mean([e["won"] for e in eps]), 4) if eps else None,
                   "mean_return": round(float(np.mean([e["return"] for e in eps])), 4) if eps else None,
                   "sampled_turns": len(turns), "deviations": int(sum(t[2] for t in turns)),
                   "pg_loss": round(stats[-1][0], 4), "bc_loss": round(stats[-1][1], 4),
                   "minutes": round((time.time() - t0) / 60, 1)}
            print(json.dumps(rec), flush=True)
            with open(args.out_dir / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            with open(args.out_dir / "episodes.jsonl", "a") as f:
                for e in eps:
                    f.write(json.dumps({k: v for k, v in e.items() if k != "trace"} |
                                       {"sampled": len(e["trace"]), "deviations": sum(t[2] for t in e["trace"])}) + "\n")
            torch.save({"model": net.state_dict(), "model_kwargs": kw, "opt": opt.state_dict(), "round": rnd,
                        "init": str(args.init), "args": {k: str(v) for k, v in vars(args).items()}},
                       args.out_dir / f"round-{rnd:02d}.pt")
            torch.save({"model": net.state_dict(), "model_kwargs": kw, "round": rnd},
                       args.out_dir / "rl.pt")


if __name__ == "__main__":
    main()
