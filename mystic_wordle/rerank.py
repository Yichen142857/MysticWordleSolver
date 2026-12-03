"""Candidate reranker: a learned policy on top of the exact solver's belief.

The plain behavioral clone (clone.py) has to pick the expert's word out of the
whole 120k-word dictionary, which it cannot learn: commits need the one word
that fits every constraint, and probes come from a random 1,000-word sample.
Here the exact solver does the inference and proposes a short list each turn
(its top-k probes by utility plus its top-k hypothesised words, each with its
feedback entropy and P(solve)). A small MLP scores every candidate from those
numbers and the turn context, and a softmax over the list is trained by
cross-entropy to the expert's pick (scripts/train_rerank.py).

The features are rebuilt from the raw candidate records ([word, H, p]) and
context, so they can change without regenerating demonstrations.
"""

from __future__ import annotations

import numpy as np

from .baselines.exact import ExactSolver

MIN_LEN, MAX_LEN = 5, 10
N_LENS = MAX_LEN - MIN_LEN + 1
CAND_DIM = 13 + N_LENS
CTX_DIM = 12
FEAT_DIM = CAND_DIM + CTX_DIM


def featurize(cands, ctx, kappa: float = 3.0) -> np.ndarray:
    """[[word, H, p], ...] + context -> [len(cands), FEAT_DIM] float32."""
    k = len(cands)
    H = np.array([c[1] for c in cands], dtype=np.float32)
    p = np.array([c[2] for c in cands], dtype=np.float32)
    util = H + kappa * p
    rank_u = np.argsort(np.argsort(-util, kind="stable"), kind="stable").astype(np.float32)
    rank_p = np.argsort(np.argsort(-p, kind="stable"), kind="stable").astype(np.float32)
    x = np.zeros((k, FEAT_DIM), dtype=np.float32)
    x[:, 0] = H / 10
    x[:, 1] = (H - H.max()) / 2
    x[:, 2] = p
    x[:, 3] = p - p.max()
    x[:, 4] = np.log(p + 1e-3) / 7
    x[:, 5] = p > 0
    x[:, 6] = util / 10
    x[:, 7] = (util - util.max()) / 2
    x[:, 8] = rank_u == 0
    x[:, 9] = rank_p == 0
    x[:, 10] = np.minimum(rank_u, 32) / 32
    x[:, 11] = np.minimum(rank_p, 32) / 32
    x[:, 12] = p >= 0.95
    for i, c in enumerate(cands):
        x[i, 13 + min(max(len(c[0]), MIN_LEN), MAX_LEN) - MIN_LEN] = 1.0
    o = CAND_DIM
    slack = ctx["budget_left"] - ctx["unsolved"]
    x[:, o + 0] = ctx["budget_left"] / ctx["budget_total"]
    x[:, o + 1] = ctx["unsolved"] / 8
    x[:, o + 2] = slack / 16
    x[:, o + 3] = slack <= 0
    x[:, o + 4] = slack <= 2
    x[:, o + 5] = ctx["turn"] / 24
    x[:, o + 6] = ctx["n"] / 8
    x[:, o + 7] = ctx["complete"]
    x[:, o + 8] = ctx["support"] / 64
    x[:, o + 9] = ctx["well_supported"]
    x[:, o + 10] = p.max()
    x[:, o + 11] = p.max() >= 0.95 and ctx["well_supported"]  # the expert's commit condition
    return x


def equivalent(cands, pick: int, mode: str) -> list[int]:
    """Candidates the expert's rule cannot tell apart from its pick: same P(solve) for a
    commit/forced guess (the rule ranks by P(solve) only), same P(solve) and entropy for a probe."""
    _, h, p = cands[pick]
    if mode in ("commit", "forced"):
        return [i for i, c in enumerate(cands) if c[2] == p]
    return [i for i, c in enumerate(cands) if c[2] == p and c[1] == h]


def make_policy(hidden: int = 64, layers: int = 2):
    """Per-candidate MLP; logits [B, K] for candidate features [B, K, FEAT_DIM]."""
    import torch
    from torch import nn

    class RerankPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            mods, d = [], FEAT_DIM
            for _ in range(layers):
                mods += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            mods.append(nn.Linear(d, 1))
            self.net = nn.Sequential(*mods)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    return RerankPolicy()


class RerankAgent(ExactSolver):
    """Exact solver belief + learned choice among its candidates."""

    name = "rerank"

    def __init__(self, dictionary, checkpoint: str, known_cipher=None, **kw):
        import torch

        kw["full_candidates"] = True
        super().__init__(dictionary, known_cipher, **kw)
        torch.set_num_threads(1)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.policy = make_policy(**ck.get("model_kwargs", {}))
        self.policy.load_state_dict(ck["model"])
        self.policy.eval()
        self._torch = torch

    def _select(self, expert, cands, ctx):
        torch = self._torch
        with torch.no_grad():
            logits = self.policy(torch.from_numpy(featurize(cands, ctx, kappa=self.kappa))[None])[0]
        return cands[int(logits.argmax())][0]
