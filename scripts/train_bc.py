"""Train the behavioral clone (mystic_wordle/clone.py) on expert demonstrations.

Input: result files written by `scripts/evaluate.py --record-decisions` (any
agent; normally the exact solver on the train pool). Each game is replayed in
the same environment to rebuild the observation before every guess, and the
clone learns to pick the expert's guess out of the whole guess dictionary.

  python scripts/train_bc.py results/demos/train-exact.jsonl --out checkpoints/bc.pt

A tenth of the games (by game, not by turn) is held out to report top-1 / top-10
agreement with the expert. Win rates come from evaluate.py on the val pool.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402
from mystic_wordle.clone import ClonePolicy, encode_obs, word_features  # noqa: E402


def build_examples(rows, d, split, budget_extra):
    pool = d.target_pool(split)
    by_cipher = {}
    words = sorted(d.guesses)
    index = {w: i for i, w in enumerate(words)}
    feat_x = word_features(words)
    feat = {w: feat_x[i] for i, w in enumerate(words)}
    examples = []  # (game id, turns, glob, label, guessed indices)
    for gi, r in enumerate(rows):
        mode = r["cipher"]
        if mode not in by_cipher:
            by_cipher[mode] = WordleEnv(d, TargetSampler(pool), CipherSampler(mode),
                                        budget_fn=lambda n: n + budget_extra)
        env = by_cipher[mode]
        obs, _ = env.reset(r["seed"], n=r["n"])
        assert list(env.state.targets) == r["targets"], "replay does not match the demo (split or seed differ)"
        for guess in r["guess_list"]:
            turns, g = encode_obs(obs, feat)
            guessed = [index[h[0]] for h in obs["history"]]
            examples.append((gi, turns, g, index[guess], guessed, len(obs["history"])))
            obs, *_ = env.step(guess)
    return examples, feat_x


def batches(ex, size, rng):
    order = rng.permutation(len(ex))
    for s in range(0, len(order), size):
        yield [ex[i] for i in order[s:s + size]]


def collate(batch):
    T = max(b[1].shape[0] for b in batch)
    turns = np.zeros((len(batch), T, batch[0][1].shape[1]), dtype=np.float32)
    for k, b in enumerate(batch):
        turns[k, :b[1].shape[0]] = b[1]
    glob = np.stack([b[2] for b in batch])
    labels = torch.tensor([b[3] for b in batch])
    lengths = torch.tensor([b[5] for b in batch])
    mask_rows = [k for k, b in enumerate(batch) for _ in b[4]]
    mask_cols = [i for b in batch for i in b[4]]
    return torch.from_numpy(turns), lengths, torch.from_numpy(glob), labels, (mask_rows, mask_cols)


def run(net, batch, word_x):
    turns, lengths, glob, labels, (mr, mc) = collate(batch)
    logits = net.logits(turns, lengths, glob, word_x)
    logits[mr, mc] = -1e9  # already-guessed words are never chosen
    return logits, labels


def evaluate(net, ex, word_x):
    net.eval()
    top1 = top10 = loss = 0.0
    with torch.no_grad():
        for s in range(0, len(ex), 256):
            logits, labels = run(net, ex[s:s + 256], word_x)
            loss += F.cross_entropy(logits, labels, reduction="sum").item()
            top = logits.topk(10, dim=1).indices
            top1 += (top[:, 0] == labels).sum().item()
            top10 += (top == labels[:, None]).any(1).sum().item()
    net.train()
    n = max(len(ex), 1)
    return loss / n, top1 / n, top10 / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "bc.pt")
    ap.add_argument("--split", default="train", help="target pool the demos were played on")
    ap.add_argument("--budget-extra", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--holdout", type=float, default=0.1, help="fraction of games held out")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    rows = [json.loads(line) for p in args.demos for line in p.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r]
    d = Dictionary.load()
    t0 = time.time()
    ex, feat_x = build_examples(rows, d, args.split, args.budget_extra)
    word_x = torch.from_numpy(feat_x)
    games = rng.permutation(len(rows))
    held = set(games[:max(1, int(len(rows) * args.holdout))].tolist()) if len(rows) > 1 else set()
    train = [e for e in ex if e[0] not in held]
    val = [e for e in ex if e[0] in held]
    print(f"{len(rows)} games, {len(train)} train / {len(val)} held-out decisions "
          f"({len(held)} games), built in {time.time() - t0:.0f}s", flush=True)

    kw = {"hidden": args.hidden, "emb": args.emb}
    net = ClonePolicy(**kw)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best = None
    for ep in range(1, args.epochs + 1):
        t0, tot, cnt = time.time(), 0.0, 0
        for b in batches(train, args.batch, rng):
            logits, labels = run(net, b, word_x)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            cnt += len(b)
        vl, v1, v10 = evaluate(net, val, word_x)
        print(f"epoch {ep:3d}  train loss {tot / cnt:.3f}  held-out loss {vl:.3f}  "
              f"top1 {v1:.3f}  top10 {v10:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or vl < best:
            best = vl
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "model_kwargs": kw, "epoch": ep,
                        "heldout": {"loss": vl, "top1": v1, "top10": v10},
                        "demos": [str(p) for p in args.demos], "games": len(rows)}, args.out)
    print(f"best held-out loss {best:.3f}; wrote {args.out}")


if __name__ == "__main__":
    main()
