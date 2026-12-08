"""Train the conditional predictor (guidance/lmf.py) on generated games, on a GPU if there is one.

  python scripts/train_guide.py --guess-lists results/demos/train-hard-v7det.jsonl \
      --steps 20000 --batch 64 --workers 3 --out models/guide-v1.pt

Each example is a generated train-pool game cut at a random turn (guidance/examples.py)
plus a correct partial decoder: with probability --p-zero nothing is fixed (the
"hint" use: CP-SAT's starting point), otherwise a uniform share in [0, 0.9] of
the active letters (the beam-search use). Games are generated on the fly by
--workers DataLoader processes, so no dataset is stored.

Preemption-safe (PACE embers queue, sbatch --requeue): the full training state is
saved to --ckpt every --ckpt-every steps and on SIGTERM (ask Slurm for it with
#SBATCH --signal=B:TERM@120 and `exec python ...`), and a rerun with the same
--ckpt resumes from it. The model with the best held-out NLL is saved to --out.

Held-out set: --val-size games per fixed share (0, 25, 50, 75% of active letters),
generated once with a separate seed. Step 0 evaluates the untrained network
(the "lmf0" baseline); metrics go to stdout and --log (JSON lines).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mystic_wordle import Dictionary  # noqa: E402
from mystic_wordle.guidance.constraints import Lexicon  # noqa: E402
from mystic_wordle.guidance.examples import FIXED_FRACTIONS, stack, training_example  # noqa: E402
from mystic_wordle.mapping.data import GameGenerator, load_guess_lists  # noqa: E402

STOP = {"flag": False}


def _on_term(signum, frame):
    STOP["flag"] = True


def make_gen(args, guess_lists):
    d = Dictionary.load()
    gen = GameGenerator(d, d.target_pool("train"), guess_lists, args.p_real, args.budget_extra,
                        p_right=tuple(args.p_right))
    return gen, Lexicon(sorted(d.targets))


def held_out(args, guess_lists):
    gen, lex = make_gen(args, guess_lists)
    rng = np.random.default_rng(10_000 + args.seed)
    sets = {}
    for frac in FIXED_FRACTIONS:
        ex = [training_example(gen, lex, rng, frac) for _ in range(args.val_size)]
        sets[frac] = (stack([e[0] for e in ex]), np.stack([e[1] for e in ex]))
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guess-lists", nargs="*", default=[], help="results files of train-pool v7 games")
    ap.add_argument("--p-real", type=float, default=0.7)
    ap.add_argument("--p-right", type=float, nargs=2, default=[0.0, 0.5],
                    help="range of the chance that a generated commit attempt is right (v7 commits late, so low)")
    ap.add_argument("--budget-extra", type=int, default=16)
    ap.add_argument("--p-zero", type=float, default=0.3, help="share of examples with nothing fixed")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=3, help="DataLoader processes generating games")
    ap.add_argument("--val-size", type=int, default=500, help="held-out games per fixed share")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "guide-train.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "guide-v1.pt")
    ap.add_argument("--log", type=Path, default=ROOT / "logs" / "train_guide.jsonl")
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, IterableDataset
    from mystic_wordle.guidance.lmf import LearnedMeanField, loss_and_metrics, save, to_torch

    signal.signal(signal.SIGTERM, _on_term)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    d = Dictionary.load()
    words = sorted(d.targets)
    train_pool = d.target_pool("train")
    guess_lists = load_guess_lists(args.guess_lists, train_pool) if args.guess_lists else []
    print(f"device {device}; {len(guess_lists)} v7 guess lists; {len(words)} dictionary words", flush=True)

    model = LearnedMeanField(words, iters=args.iters, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_at(s):  # warm-up over 5%, then cosine down to 10%; a function of the step, so resumes may change --steps
        warm = max(1, int(0.05 * args.steps))
        if s < warm:
            return args.lr * (s + 1) / warm
        frac = min(1.0, (s - warm) / max(1, args.steps - warm))
        return args.lr * (0.1 + 0.45 * (1 + np.cos(np.pi * frac)))

    step, best = 0, None
    if args.ckpt.exists():
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck.get("best")
        print(f"resumed from {args.ckpt} at step {step}", flush=True)

    val = held_out(args, guess_lists)

    class Games(IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            wid = info.id if info else 0
            gen, lex = make_gen(args, guess_lists)
            rng = np.random.default_rng([args.seed, step, wid])  # new games after a resume
            while True:
                items, labels = [], []
                for _ in range(args.batch):
                    frac = 0.0 if rng.random() < args.p_zero else None
                    f, y = training_example(gen, lex, rng, frac)
                    items.append(f)
                    labels.append(y)
                yield stack(items), np.stack(labels)

    loader = DataLoader(Games(), batch_size=None, num_workers=args.workers,
                        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None)

    def evaluate():
        model.eval()
        out = {}
        with torch.no_grad():
            for frac, (X, y) in val.items():
                tot = {"nll": 0.0, "top1": 0.0, "top3": 0.0, "letters": 0}
                for i in range(0, len(y), args.batch):
                    b = to_torch({k: v[i:i + args.batch] for k, v in X.items()}, device)
                    _, m = loss_and_metrics(model(b), torch.as_tensor(y[i:i + args.batch], device=device), b)
                    for k in ("nll", "top1", "top3"):
                        tot[k] += m[k] * m["letters"]
                    tot["letters"] += m["letters"]
                out[f"fixed{int(frac * 100)}"] = {k: round(tot[k] / max(tot["letters"], 1), 4)
                                                  for k in ("nll", "top1", "top3")}
        model.train()
        out["mean_nll"] = round(float(np.mean([v["nll"] for v in out.values()])), 4)
        return out

    def checkpoint():
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.ckpt.with_suffix(".tmp")
        torch.save({"state": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best": best, "config": model.config}, tmp)
        os.replace(tmp, args.ckpt)

    def log(rec):
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    if step == 0:
        log({"step": 0, "untrained": evaluate()})
    t0, run = time.time(), []
    it = iter(loader)
    model.train()
    while step < args.steps and not STOP["flag"]:
        X, y = next(it)
        b = to_torch(X, device)
        yt = torch.as_tensor(y, device=device)
        outs = model(b, return_all=True)
        w = torch.arange(1, len(outs) + 1, dtype=torch.float, device=device)
        w = w / w.sum()
        loss = sum(wi * loss_and_metrics(o, yt, b)[0] for wi, o in zip(w, outs))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        step += 1
        run.append(loss.item())
        if step % args.ckpt_every == 0:
            checkpoint()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate()
            rec = {"step": step, "train_loss": round(float(np.mean(run)), 4), "held_out": ev,
                   "sec_per_step": round((time.time() - t0) / len(run), 3)}
            run, t0 = [], time.time()
            if best is None or ev["mean_nll"] < best["mean_nll"]:
                best = {**ev, "step": step}
                args.out.parent.mkdir(parents=True, exist_ok=True)
                save(model, args.out, {"held_out": ev, "step": step, "args": {k: str(v) for k, v in vars(args).items()}})
                rec["saved"] = str(args.out)
            log(rec)
            checkpoint()
    checkpoint()
    print(f"stopped at step {step} ({'SIGTERM' if STOP['flag'] else 'done'}); best {json.dumps(best)}", flush=True)


if __name__ == "__main__":
    main()
