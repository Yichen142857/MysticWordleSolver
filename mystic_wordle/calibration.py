"""Calibrated solve probabilities for the exact solver.

The exact solver's posterior comes from a small set of particles. Its "95% sure"
words are right 0% of the time when no particle is consistent (the beliefs then
come from the least-inconsistent fallback particle), 67% with one consistent
particle and 80% with two or three, against 97-100% with four or more (README,
hard-track loss analysis). This module learns
P(word is the target) from what the solver knows at decision time, with free
labels: in training games the true targets are known.

One example = one (turn, unsolved target, word in that target's top-5 posterior
list). Features use only that top-5 list plus turn context, exactly what
`--record-decisions` stores, so training (from records) and play (in the agent)
compute identical features through `features()`.

Model: L2-regularized logistic regression fitted by Newton's method (numpy only),
saved as JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

TOP_K = 5
FEATURES = [
    "bias", "logit_p", "logit_p1", "gap12", "is_top1", "rank",
    "log_support", "support_0", "support_1", "support_2_3", "support_ge4",
    "logit_p_x_0", "logit_p_x_1", "logit_p_x_2_3", "complete",
    "turn", "budget_left", "slack", "n", "word_len", "n_listed",
]


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def features(top, r, support, complete, turn, budget_left, n_unsolved, n, word_len):
    """Feature vector for the word at 0-based rank `r` of one target's top-5 list.

    top: [(word, p), ...] sorted by p, descending, at most TOP_K entries.
    """
    p = top[r][1]
    p1 = top[0][1]
    p2 = top[1][1] if len(top) > 1 else 0.0
    lp = _logit(p)
    s0, s1, s23 = float(support <= 0), float(support == 1), float(2 <= support <= 3)
    return [
        1.0, lp, _logit(p1), p1 - p2, float(r == 0), float(r),
        math.log1p(max(support, 0)), s0, s1, s23, float(support >= 4),
        lp * s0, lp * s1, lp * s23, float(bool(complete)),
        turn / 20.0, budget_left / 20.0, (budget_left - n_unsolved) / 10.0, n / 8.0, word_len / 10.0,
        len(top) / TOP_K,
    ]


def examples_from_rows(rows):
    """(X, y, game_ids) from evaluate.py rows recorded with --record-decisions."""
    X, y, gid = [], [], []
    for r in rows:
        if "error" in r or not r.get("decisions"):
            continue
        targets = r["targets"]
        for k, d in enumerate(r["decisions"]):
            if d is None:
                continue
            marg = d.get("marginals", {})
            n_unsolved = len(marg)
            for key, top in marg.items():
                i = int(key)
                top = [(w, float(p)) for w, p in top][:TOP_K]
                for rank, (w, _) in enumerate(top):
                    X.append(features(top, rank, d["support"], d["complete"], k, r["budget"] - k,
                                      n_unsolved, r["n"], len(w)))
                    y.append(float(w == targets[i]))
                    gid.append((r.get("label") or r["agent"], r["n"], r["game"]))
    return np.array(X, dtype=float), np.array(y, dtype=float), gid


class Calibrator:
    def __init__(self, w=None, meta=None):
        self.w = None if w is None else np.asarray(w, dtype=float)
        self.meta = meta or {}

    def fit(self, X, y, l2=1.0, iters=50):
        """L2-regularized logistic regression by Newton's method (bias not penalized)."""
        n, d = X.shape
        w = np.zeros(d)
        reg = np.full(d, l2)
        reg[0] = 0.0
        for _ in range(iters):
            z = X @ w
            p = 1 / (1 + np.exp(-z))
            g = X.T @ (p - y) + reg * w
            h = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg) + 1e-9 * np.eye(d)
            step = np.linalg.solve(h, g)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.w = w
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return 1 / (1 + np.exp(-(X @ self.w)))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"features": FEATURES, "weights": self.w.tolist(), "meta": self.meta},
                                         indent=2) + "\n")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d["features"] != FEATURES:
            raise ValueError(f"{path} was trained with different features; retrain it")
        return cls(d["weights"], d.get("meta"))


def metrics(p, y, bins=(0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0001)):
    """Log loss, Brier score and a reliability table [(bin, count, mean predicted, observed)]."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    brier = float(np.mean((p - y) ** 2))
    table = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            table.append((f"{lo:.2f}-{min(hi, 1):.2f}", int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return {"log_loss": ll, "brier": brier, "reliability": table}
