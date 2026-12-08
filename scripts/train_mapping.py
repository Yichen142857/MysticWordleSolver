"""Train the letter-mapping model on generated games (README: "Mapping model").

  python scripts/train_mapping.py --guess-lists results/demos/train-hard-v7det.jsonl \
      --samples 200000 --epochs 8 --workers 4 --threads 4 --out models/mapping-v1.pt

Games are generated from the train pool only (targets, and v7 guess lists of
train-pool games; any other file is refused). The data is cached in
data/mapping/ (gitignored) and reused when the same settings are asked for again.
Each epoch reports the held-out generated set against the uniform baseline
(NLL log 26 = 3.258, top-1 1/26). There is no better no-feedback baseline: the
cipher is a uniform random permutation, so before any feedback every typed
letter is equally likely to decode to any plaintext letter. The best epoch by
held-out NLL is saved.

First result (2026-12-07, 20,000 synthetic games, 3 epochs): NLL 3.14, top-1
6.6%, top-3 18%, barely better late in the game than early. A hand-built
naive-Bayes estimate (positional letter frequencies, Poisson likelihood of each
green and total count) reaches the same 7% top-1: each count says little about
any single letter, and the cipher is pinned down only by the joint constraint
that every target is a dictionary word. See README "Mapping model".
"""

from __future__ import annotations

import argparse
import hashlib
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

from mystic_wordle import Dictionary  # noqa: E402
from mystic_wordle.mapping.data import GameGenerator, load_guess_lists  # noqa: E402

_G = {}


def _init(guess_lists, p_real, budget_extra):
    d = Dictionary.load()
    _G["gen"] = GameGenerator(d, d.target_pool("train"), guess_lists, p_real, budget_extra)


def _chunk(args):
    seed, size = args
    return _G["gen"].batch(np.random.default_rng(seed), size)


def generate(n, seed, workers, guess_lists, p_real, budget_extra, chunk=2000):
    jobs = [(seed * 1_000_003 + i, min(chunk, n - i * chunk)) for i in range((n + chunk - 1) // chunk)]
    with Pool(workers, initializer=_init, initargs=(guess_lists, p_real, budget_extra)) as pool:
        parts = pool.map(_chunk, jobs)
    X = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    y = np.concatenate([p[1] for p in parts])
    return X, y


def cached(n, seed, args, guess_lists):
    key = hashlib.sha1(json.dumps([n, seed, args.p_real, args.budget_extra, guess_lists]).encode()).hexdigest()[:12]
    path = ROOT / "data" / "mapping" / f"games-{n}-{seed}-{key}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files if k != "labels"}, z["labels"]
    t0 = time.time()
    X, y = generate(n, seed, args.workers, guess_lists, args.p_real, args.budget_extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, labels=y, **X)
    print(f"generated {n} games in {time.time() - t0:.0f} s -> {path.relative_to(ROOT)}", flush=True)
    return X, y


def baselines():
    """Uniform: the best prediction without feedback (the cipher is a uniform permutation)."""
    return {"uniform": {"nll": float(np.log(26)), "top1": 1 / 26, "top3": 3 / 26}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guess-lists", nargs="*", default=[], help="results files of train-pool v7 games")
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--val-samples", type=int, default=10_000)
    ap.add_argument("--p-real", type=float, default=0.7, help="share of games whose probes come from v7 lists")
    ap.add_argument("--budget-extra", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4, help="processes for game generation")
    ap.add_argument("--threads", type=int, default=4, help="torch threads for training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "mapping-v1.pt")
    args = ap.parse_args()

    import torch
    from mystic_wordle.mapping.model import MappingNet, loss_and_metrics, save, to_torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    d = Dictionary.load()
    train_pool = d.target_pool("train")
    guess_lists = load_guess_lists(args.guess_lists, train_pool) if args.guess_lists else []
    print(f"{len(guess_lists)} v7 guess lists; p_real {args.p_real if guess_lists else 0.0}", flush=True)
    Xtr, ytr = cached(args.samples, args.seed, args, guess_lists)
    Xva, yva = cached(args.val_samples, args.seed + 1000, args, guess_lists)
    base = baselines()
    print("held-out baselines:", json.dumps(base), flush=True)

    model = MappingNet(d=args.d, layers=args.layers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(ytr) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)

    def evaluate():
        model.eval()
        tot = {"nll": 0.0, "top1": 0.0, "top3": 0.0, "letters": 0}
        with torch.no_grad():
            for i in range(0, len(yva), 1024):
                b = to_torch({k: v[i:i + 1024] for k, v in Xva.items()})
                _, m = loss_and_metrics(model(b), torch.as_tensor(yva[i:i + 1024]), b["active"].bool())
                for k in ("nll", "top1", "top3"):
                    tot[k] += m[k] * m["letters"]
                tot["letters"] += m["letters"]
        model.train()
        return {k: tot[k] / tot["letters"] for k in ("nll", "top1", "top3")}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = None
    t0 = time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(len(ytr))
        run = []
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            b = to_torch({k: v[idx] for k, v in Xtr.items()})
            loss, m = loss_and_metrics(model(b), torch.as_tensor(ytr[idx]), b["active"].bool())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(m["nll"])
        val = evaluate()
        print(f"epoch {ep + 1}: train nll {np.mean(run):.3f}  held-out nll {val['nll']:.3f} "
              f"top1 {val['top1']:.3f} top3 {val['top3']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if best is None or val["nll"] < best["nll"]:
            best = {**val, "epoch": ep + 1}
            save(model, args.out, {"held_out": best, "baselines": base, "args": {k: str(v) for k, v in vars(args).items()},
                                   "guess_lists": len(guess_lists)})
    print(f"best epoch {best['epoch']}: {json.dumps(best)} -> {args.out}")


if __name__ == "__main__":
    main()
