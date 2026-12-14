"""Train privrank (mystic_wordle/privrank.py) on privileged labels from scripts/label_probes.py.

Each labelled state is a v7 probe turn before complete coverage, with v7's
candidate list. Target per candidate: label - solve_bonus * solves (lower =
better; solve_bonus defaults to v7's own exchange rate, kappa = 3 bits = 2.08
nats per solve). The network regresses the state-centred target (masked MSE),
so it learns the expected label of a candidate from features available in play.

Games are split three ways: train (fit), dev (epoch and override margin) and
gate (reported once). The gate compares, on held-out states, the realised
target of the candidate privrank would play with that of v7's own pick:

  mean delta < 0 means privrank's guesses leave less posterior mass than v7's,
  and the sign test counts states where it is better / worse.

  python scripts/train_privrank.py 'results/privrank/labels-*.jsonl' --out models/privrank-v1.pt --require-gate

--require-gate exits with code 3 if the gate fails (after saving the
checkpoint), so a Slurm job chained with afterok does not start the val run.

--features v3 adds features of v7's own decoder pool (recorded by privrank as
decision["poolfeat"]; label rows without them are skipped). --loss listnet or
both adds a list-wise loss (cross-entropy between softmax(-target / tau) and
softmax(-prediction) over a state's candidates), which puts the weight on
telling the best candidates apart rather than on every candidate's value.

--ensemble K (v2) trains K networks on the same split with different seeds and
averages their predictions (for the margin, the gate and in play).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mystic_wordle.privileged import feature_dim, featurize  # noqa: E402
from mystic_wordle.privrank import make_value_net, target_values  # noqa: E402

MARGINS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
EPS = 1e-6


def load(specs):
    paths = sorted({p for s in specs for p in (glob.glob(s) or [s])})
    rows = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "lab" in r:
                    rows.append(r)
    return paths, rows


def examples(rows, solve_bonus, features="v1"):
    """-> list of (game key, X [K, dim], y [K], expert index)."""
    out, skipped = [], 0
    for r in rows:
        words = [c[0] for c in r["cands"]]
        if r["expert"] not in words or len(words) < 2 or (features == "v3" and not r.get("poolfeat")):
            skipped += 1
            continue
        X = featurize(r["cands"], r["ctx"], r["hist"], poolfeat=r.get("poolfeat"), features=features)
        y = target_values(r["lab"], solve_bonus).astype(np.float32)
        out.append(((r["src"], r["n"], r["game"]), X, y, words.index(r["expert"])))
    return out, skipped


def collate(batch):
    K = max(b[1].shape[0] for b in batch)
    x = np.zeros((len(batch), K, batch[0][1].shape[1]), dtype=np.float32)
    y = np.zeros((len(batch), K), dtype=np.float32)
    m = np.zeros((len(batch), K), dtype=bool)
    for i, b in enumerate(batch):
        k = b[1].shape[0]
        x[i, :k], m[i, :k] = b[1], True
        y[i, :k] = b[2] - b[2].mean()  # state-centred target
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


LOSS = {"kind": "mse", "tau": 0.5}


def mse(net, batch):
    """The training loss (named for v1): MSE on state-centred targets, list-wise CE, or both (LOSS)."""
    x, y, m = collate(batch)
    pred = net(x)
    pred = pred - (pred * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)  # centre like the target
    loss = 0.0
    if LOSS["kind"] in ("mse", "both"):
        loss = loss + (((pred - y) ** 2) * m).sum() / m.sum()
    if LOSS["kind"] in ("listnet", "both"):
        neg = torch.finfo(pred.dtype).min / 4
        t = torch.softmax(torch.where(m, -y / LOSS["tau"], torch.full_like(y, neg)), dim=1)
        lp = torch.log_softmax(torch.where(m, -pred, torch.full_like(pred, neg)), dim=1)
        loss = loss + (-(t * lp) * m).sum() / m.shape[0]
    return loss


def predict(nets, ex):
    """Mean prediction of one network or a list of networks, per state."""
    nets = nets if isinstance(nets, list) else [nets]
    for n in nets:
        n.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ex), 256):
            b = ex[s:s + 256]
            x, _, _ = collate(b)
            p = torch.stack([n(x) for n in nets]).mean(0).numpy()
            out += [p[i, :e[1].shape[0]] for i, e in enumerate(b)]
    for n in nets:
        n.train()
    return out


def train_one(train, dev, args, seed, kw):
    """One network, early-stopped on dev MSE. -> (net, best epoch, best dev mse)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_value_net(**kw)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_state, best_ep = None, None, 0
    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(len(train))
        tot = 0.0
        for s in range(0, len(perm), args.batch):
            b = [train[i] for i in perm[s:s + args.batch]]
            loss = mse(net, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        with torch.no_grad():
            dl = sum(mse(net, dev[s:s + 256]).item() * len(dev[s:s + 256]) for s in range(0, len(dev), 256))
        dl /= max(len(dev), 1)
        d0 = gate_stats(dev, predict(net, dev), 0.0)
        print(f"[net seed {seed}] epoch {ep:3d}  train mse {tot / len(train):.4f}  dev mse {dl:.4f}  dev mean "
              f"delta {d0['mean_delta']:+.3f} (better {d0['better']} / worse {d0['worse']})", flush=True)
        if best is None or dl < best:
            best, best_ep = dl, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best_ep, best


def sign_test(a, b):
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def gate_stats(ex, preds, margin):
    """Realised target of privrank's pick minus v7's pick, over states (negative = privrank better)."""
    deltas, better, worse, overrides = [], 0, 0, 0
    oracle = []
    for e, p in zip(ex, preds):
        _, _, y, ie = e
        j = int(np.argmin(p))
        pick = j if (j != ie and p[ie] - p[j] > margin) else ie
        overrides += pick != ie
        dlt = float(y[pick] - y[ie])
        deltas.append(dlt)
        better += dlt < -EPS
        worse += dlt > EPS
        oracle.append(float(y.min() - y[ie]))
    n = max(len(ex), 1)
    return {"margin": margin, "states": len(ex), "overrides": overrides, "mean_delta": sum(deltas) / n,
            "better": better, "worse": worse, "p": sign_test(better, worse), "oracle_delta": sum(oracle) / n}


def fmt(s):
    return (f"margin {s['margin']:>4}: overrides {s['overrides']:4d}/{s['states']}, mean delta {s['mean_delta']:+.3f} "
            f"nats (oracle {s['oracle_delta']:+.3f}), better {s['better']} / worse {s['worse']}, p = {s['p']:.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", help="label files or quoted globs")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "privrank-v1.pt")
    ap.add_argument("--solve-bonus", type=float, default=3.0 * math.log(2), help="nats per solve (v7: 3 bits)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dev", type=float, default=0.1, help="fraction of games for epoch and margin choice")
    ap.add_argument("--gate", type=float, default=0.1, help="fraction of games for the final offline gate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ensemble", type=int, default=1, help="networks to train and average (v2: 5)")
    ap.add_argument("--features", choices=["v1", "v3"], default="v1", help="v3: + v7 pool features")
    ap.add_argument("--loss", choices=["mse", "listnet", "both"], default="mse")
    ap.add_argument("--tau", type=float, default=0.5, help="list-wise target temperature (nats)")
    ap.add_argument("--require-gate", action="store_true", help="exit 3 if the offline gate fails")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    paths, rows = load(args.labels)
    LOSS.update(kind=args.loss, tau=args.tau)
    ex, skipped = examples(rows, args.solve_bonus, args.features)
    if not ex:
        raise SystemExit("no labelled states")
    keys = sorted({e[0] for e in ex})
    order = rng.permutation(len(keys))
    n_gate, n_dev = max(1, int(len(keys) * args.gate)), max(1, int(len(keys) * args.dev))
    gate_keys = {keys[i] for i in order[:n_gate]}
    dev_keys = {keys[i] for i in order[n_gate:n_gate + n_dev]}
    train = [e for e in ex if e[0] not in gate_keys and e[0] not in dev_keys]
    dev = [e for e in ex if e[0] in dev_keys]
    gate = [e for e in ex if e[0] in gate_keys]
    spread = np.mean([float(e[2].max() - e[2].min()) for e in ex])
    print(f"{len(paths)} files, {len(rows)} states ({skipped} skipped) from {len(keys)} games; "
          f"train {len(train)} / dev {len(dev)} / gate {len(gate)} states; mean candidates "
          f"{np.mean([e[1].shape[0] for e in ex]):.1f}; mean target spread per state {spread:.2f} nats", flush=True)
    if not train:
        raise SystemExit("no training states")

    kw = {"hidden": args.hidden, "layers": args.layers, "in_dim": feature_dim(args.features)}
    nets, eps = [], []
    for i in range(args.ensemble):
        net, best_ep, best = train_one(train, dev, args, args.seed + 1000 * i, kw)
        nets.append(net)
        eps.append(best_ep)
        print(f"net {i + 1}/{args.ensemble}: best epoch {best_ep} (dev mse {best:.4f})", flush=True)

    print(f"\n{len(nets)} network(s), best epochs {eps}. Override margin on dev (mean prediction):")
    dev_p = predict(nets, dev)
    dev_stats = [gate_stats(dev, dev_p, m) for m in MARGINS]
    for s in dev_stats:
        print("  " + fmt(s))
    margin = min(dev_stats, key=lambda s: s["mean_delta"])["margin"]

    gate_p = predict(nets, gate)
    g = gate_stats(gate, gate_p, margin)
    passed = g["mean_delta"] < 0 and g["better"] > g["worse"] and g["p"] < 0.05
    print(f"\nGATE (held-out games, margin {margin}): {fmt(g)}")
    print("GATE " + ("PASSED" if passed else "FAILED") + ": privrank's picks must leave less mass than v7's "
          "(mean delta < 0, more states better than worse, sign test p < 0.05)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": nets[0].state_dict(), "models": [n.state_dict() for n in nets], "model_kwargs": kw,
                "in_dim": feature_dim(args.features), "features": args.features, "loss": args.loss,
                "tau": args.tau, "margin": margin, "solve_bonus": args.solve_bonus, "epoch": eps,
                "dev": dev_stats, "gate": g,
                "gate_passed": passed, "labels": paths, "states": len(ex)}, args.out)
    print(f"wrote {args.out}")
    if args.require_gate and not passed:
        sys.exit(3)


if __name__ == "__main__":
    main()
