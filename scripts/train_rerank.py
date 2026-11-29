"""Train the candidate reranker (mystic_wordle/rerank.py) on expert demonstrations.

Input: result files from `scripts/evaluate.py --record-decisions` with the exact
solver run as `{"exact": {"full_candidates": true}}`, so each decision stores
its candidate set ("cands") and context ("ctx"). The label is the expert's
guess, which is always in the set, together with the candidates its rule
cannot tell apart from it (ties in P(solve), e.g. several targets already
pinned down); the loss is -log of their total probability.

  python scripts/train_rerank.py results/demos/train-exact25.jsonl --out checkpoints/rerank.pt

A tenth of the games is held out (by game) to report agreement with the
expert, overall and per decision mode; the checkpoint with the best held-out
loss is kept. Win rates come from evaluate.py on the val pool.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mystic_wordle.rerank import FEAT_DIM, equivalent, featurize, make_policy  # noqa: E402


def load(paths):
    rows = [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]
    return [r for r in rows if "error" not in r]


def examples(rows):
    out = []  # (game id, features [K, F], labels (the expert pick and its ties), mode)
    skipped = 0
    for gi, r in enumerate(rows):
        for d in r.get("decisions") or []:
            if not d or "cands" not in d:
                skipped += 1
                continue
            words = [c[0] for c in d["cands"]]
            target = d.get("expert_guess", d["guess"])
            if target not in words:
                skipped += 1
                continue
            labels = equivalent(d["cands"], words.index(target), d["mode"])
            out.append((gi, featurize(d["cands"], d["ctx"]), labels, d["mode"]))
    return out, skipped


def collate(batch):
    K = max(b[1].shape[0] for b in batch)
    x = np.zeros((len(batch), K, FEAT_DIM), dtype=np.float32)
    mask = np.zeros((len(batch), K), dtype=bool)
    good = np.zeros((len(batch), K), dtype=bool)
    for i, b in enumerate(batch):
        x[i, :b[1].shape[0]] = b[1]
        mask[i, :b[1].shape[0]] = True
        good[i, b[2]] = True
    return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(good)


def nll(logits, good):
    """-log P(pick one of the expert-equivalent candidates)."""
    return -(torch.logsumexp(logits.masked_fill(~good, -1e9), 1) - torch.logsumexp(logits, 1))


def logits_of(net, batch):
    x, mask, y = collate(batch)
    return net(x).masked_fill(~mask, -1e9), y


def evaluate(net, ex):
    net.eval()
    loss, hits, by_mode = 0.0, 0, defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for s in range(0, len(ex), 512):
            b = ex[s:s + 512]
            lg, good = logits_of(net, b)
            loss += nll(lg, good).sum().item()
            ok = good.gather(1, lg.argmax(1, keepdim=True)).squeeze(1).tolist()
            hits += sum(ok)
            for e, o in zip(b, ok):
                by_mode[e[3]][0] += o
                by_mode[e[3]][1] += 1
    net.train()
    n = max(len(ex), 1)
    return loss / n, hits / n, {m: round(k / t, 3) for m, (k, t) in sorted(by_mode.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "rerank.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--holdout", type=float, default=0.1, help="fraction of games held out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    rows = load(args.demos)
    ex, skipped = examples(rows)
    games = rng.permutation(len(rows))
    held = set(games[:max(1, int(len(rows) * args.holdout))].tolist())
    train = [e for e in ex if e[0] not in held]
    val = [e for e in ex if e[0] in held]
    modes = defaultdict(int)
    for e in ex:
        modes[e[3]] += 1
    print(f"{len(rows)} games, {len(train)} train / {len(val)} held-out decisions ({len(held)} games), "
          f"{skipped} skipped; modes {dict(modes)}; mean set size {np.mean([e[1].shape[0] for e in ex]):.1f}",
          flush=True)

    kw = {"hidden": args.hidden, "layers": args.layers}
    net = make_policy(**kw)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best = None
    for ep in range(1, args.epochs + 1):
        order = rng.permutation(len(train))
        tot = 0.0
        for s in range(0, len(order), args.batch):
            b = [train[i] for i in order[s:s + args.batch]]
            lg, good = logits_of(net, b)
            loss = nll(lg, good).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        vl, acc, per = evaluate(net, val)
        print(f"epoch {ep:3d}  train loss {tot / len(train):.4f}  held-out loss {vl:.4f}  agree {acc:.3f}  {per}",
              flush=True)
        if best is None or vl < best:
            best = vl
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "model_kwargs": kw, "epoch": ep,
                        "heldout": {"loss": vl, "agree": acc, "by_mode": per},
                        "demos": [str(p) for p in args.demos], "games": len(rows)}, args.out)
    print(f"best held-out loss {best:.4f}; wrote {args.out}")


if __name__ == "__main__":
    main()
