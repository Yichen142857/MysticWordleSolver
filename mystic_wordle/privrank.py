"""privrank: a reranker over v7's candidates, trained on privileged labels instead of v7's picks.

The reranker v1 (rerank.py) was trained to copy v7, so it could at best tie it,
and it acted on every turn, mostly the endgame, where v7 wastes about one guess.
privrank:

- keeps v7's whole inference and candidate list (top-32 probes by utility plus
  the top-32 hypothesised words, as recorded with full_candidates);
- predicts, for each candidate, the privileged label of mystic_wordle/privileged.py
  minus a solve bonus (lower = better): how much posterior mass near the truth
  and among other consistent decoders the guess leaves. Labels come from
  training games, where the cipher is known; the model sees only features that
  are available in play;
- acts only on probe turns before complete coverage (where v7 spends most of
  its guesses); on commit and forced turns, and once coverage is complete, it
  plays v7's guess;
- overrides v7 only when the predicted gain beats `margin` (chosen on held-out
  states by scripts/train_privrank.py and stored in the checkpoint).

With margin = inf it plays exactly like ExactSolver(full_candidates=True).

v3 checkpoints ("features": "v3") also use features of v7's own decoder pool
(privileged.pool_features), which every privrank turn records in
decision["poolfeat"], so demos played by any privrank carry them.

v2 checkpoints hold an ensemble ("models": several state dicts trained with
different seeds); their predictions are averaged. `skip_n` leaves the listed
target counts entirely to v7 (no overrides there).
"""

from __future__ import annotations

import numpy as np

from .baselines.exact import ExactSolver
from .privileged import EXTRA_DIM, feature_dim, featurize, pool_features
from .rerank import FEAT_DIM as BASE_DIM

IN_DIM = BASE_DIM + EXTRA_DIM


def target_values(lab, solve_bonus: float) -> np.ndarray:
    """Per candidate: label - solve_bonus * solves (lower = better). lab rows are label_probes.py's."""
    lab = np.asarray(lab, dtype=np.float64)
    return lab[:, 0] - solve_bonus * lab[:, 4]


def make_value_net(hidden: int = 64, layers: int = 2, in_dim: int = IN_DIM):
    """Per-candidate MLP: features [B, K, in_dim] -> predicted (state-centred) value [B, K]; lower = better."""
    import torch
    from torch import nn

    class ValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            mods, d = [], in_dim
            for _ in range(layers):
                mods += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            mods.append(nn.Linear(d, 1))
            self.net = nn.Sequential(*mods)

        def forward(self, x):
            return self.net(x).squeeze(-1)

    return ValueNet()


class PrivRankAgent(ExactSolver):
    """v7 belief and candidates + learned choice among them on pre-complete probe turns.

    checkpoint: from scripts/train_privrank.py.
    margin: override v7 only if its predicted value exceeds the best candidate's by
            more than this (label units, nats). Default: the checkpoint's.
    max_support: act only when v7 has at most this many consistent decoders (None = always).
    skip_n: target counts N on which it never overrides (plays v7's guess), e.g. [4].
            Default: the checkpoint's "skip_n" (none for v1).
    """

    name = "privrank"

    def __init__(self, dictionary, checkpoint: str, known_cipher=None, margin=None, max_support=None,
                 skip_n=None, **kw):
        import torch

        kw["full_candidates"] = True
        super().__init__(dictionary, known_cipher, **kw)
        torch.set_num_threads(1)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.features = ck.get("features", "v1")
        if ck.get("in_dim", IN_DIM) != feature_dim(self.features):
            raise ValueError(f"checkpoint expects {ck.get('in_dim')} features, code has {feature_dim(self.features)}")
        self.nets = []
        for sd in ck.get("models") or [ck["model"]]:
            net = make_value_net(**ck.get("model_kwargs", {}))
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)
        self.margin = float(ck.get("margin", 0.0) if margin is None else margin)
        self.max_support = max_support
        self.skip_n = set(ck.get("skip_n", []) if skip_n is None else skip_n)
        self._torch = torch
        self._pr = None

    def _candidate_set(self, obs, cand, H, bonus, order, p_solve, unsolved, decision, well):
        out, ctx = super()._candidate_set(obs, cand, H, bonus, order, p_solve, unsolved, decision, well)
        pf = pool_features(self.search, out)
        decision["poolfeat"] = np.round(pf, 4).tolist()
        self._pr = (decision, [h[0] for h in obs["history"]], pf)
        return out, ctx

    def _select(self, expert, cands, ctx):
        decision, history, pf = self._pr
        self._pr = None
        if decision.get("mode") != "probe" or ctx["complete"]:
            return expert
        if self.max_support is not None and ctx["support"] > self.max_support:
            return expert
        if ctx["n"] in self.skip_n:
            return expert
        words = [c[0] for c in cands]
        if expert not in words:
            return expert
        torch = self._torch
        x = featurize(cands, ctx, history, poolfeat=pf, features=self.features, kappa=self.kappa)
        with torch.no_grad():
            xt = torch.from_numpy(x)[None]
            v = torch.stack([net(xt)[0] for net in self.nets]).mean(0).numpy()
        e = words.index(expert)
        j = int(np.argmin(v))
        gap = float(v[e] - v[j])
        override = j != e and gap > self.margin
        decision["privrank"] = {"gap": round(gap, 4), "best": words[j], "override": bool(override)}
        return words[j] if override else expert
