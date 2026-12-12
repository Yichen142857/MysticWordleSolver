"""v7 with learned guidance on turns where no decoder fits (README: direction 1, step 3).

GuidedSolver plays exactly like ExactSolver (same arguments and preset) except on
turns that start with no consistent decoder, where it asks a conditional predictor
(guidance/predictors.py) for P(typed letter x decodes to y):

  guide_mode="hint":    CP-SAT's first search on such a turn starts from the predictor's
                        most likely full decoder instead of a random (inconsistent)
                        particle. The search stays complete; only its starting point moves.
  guide_mode="confident": fix only letters the predictor gives probability >= guide_tau,
                        re-predicting after each round of fixes (search.confident_partial);
                        CP-SAT tries to complete them with up to `guide_det_share` of the turn's
                        budget; if that fails, the predictor's decoder becomes the hint (as "hint").
  guide_mode="partial": a beam search fixes the predictor's most confident letters up to
                        `guide_frac` of the active letters; CP-SAT then tries to complete
                        each partial decoder (best first) with up to `guide_det_share` of
                        the turn's deterministic budget. Decoders found are added as
                        particles before the usual search.

The predictor's own time is not CP-SAT time; it is recorded per turn
(turn_stats[...]["guide"]["seconds"]) so comparisons can report it. CP-SAT work
stays within the same cp_det / boost_det budgets as v7-det.
"""

from __future__ import annotations

import time

import numpy as np

from .exact import ExactSolver


class GuidedSolver(ExactSolver):
    name = "guided"

    def __init__(self, dictionary, known_cipher=None, preset=None, guide="lmf0", guide_mode="hint",
                 guide_beam=8, guide_branch=3, guide_frac=0.5, guide_det_share=0.25, guide_tau=0.9,
                 guide_device="cpu", **kw):
        super().__init__(dictionary, known_cipher, preset=preset, **kw)
        from ..guidance.constraints import Lexicon
        from ..guidance.predictors import make_predictor
        if guide_mode not in ("hint", "partial", "confident"):
            raise ValueError("guide_mode must be 'hint', 'partial' or 'confident'")
        words = sorted(dictionary.targets)
        self.guide = guide
        self.guide_mode = guide_mode
        self.guide_beam = guide_beam
        self.guide_branch = guide_branch
        self.guide_frac = guide_frac
        self.guide_det_share = guide_det_share
        self.guide_tau = guide_tau
        self.predictor = make_predictor(guide, words, guide_device)
        self.lex = Lexicon(words)

    def reset(self, obs, seed):
        super().reset(obs, seed)
        self._hint_override = None
        self._guide_info = None
        self.guide_rng = np.random.default_rng([int(seed) % (2 ** 32), 0x6D1D])

    def _before_search(self, model, obs):
        self._hint_override = None
        s = self.search
        if s.known or s.consistent().any() or not obs["history"]:
            return
        t0 = time.time()
        info = {"mode": self.guide_mode}
        from ..mapping.data import assign
        active = np.zeros(26, dtype=bool)
        active[s.active] = True
        if self.guide_mode == "hint":
            q = self.predictor.predict(obs, [np.full(26, -1, dtype=np.int64)])[0]
            self._hint_override = assign(q, active)
        elif self.guide_mode == "confident":
            from ..guidance.search import confident_partial
            r = confident_partial(obs, self.predictor, self.lex, tau=self.guide_tau)
            found = 0
            if r["fixed"]:
                st, d, words = model.solve_partial(r["d"], self.wall_cap, int(self.guide_rng.integers(2 ** 31)),
                                                   det=(self.cp_det or 0.0) * self.guide_det_share)
                if st == "found":
                    found = self._seed(model, d, words)
            if not found:
                self._hint_override = assign(r["q0"], active)
            info.update(fixed=r["fixed"], rounds=r["rounds"], found=found, cp_det=round(model.det_used, 3))
        else:
            from ..guidance.search import guided_search
            r = guided_search(obs, self.predictor, self.lex, beam=self.guide_beam, branch=self.guide_branch,
                              stop_frac=self.guide_frac)
            budget = (self.cp_det or 0.0) * self.guide_det_share
            found = tries = 0
            for _, dp in r["partials"]:
                left = budget - model.det_used
                if left <= 1e-3:
                    break
                tries += 1
                st, d, words = model.solve_partial(dp, self.wall_cap, int(self.guide_rng.integers(2 ** 31)),
                                                   det=left)
                if st == "found":
                    found += self._seed(model, d, words)
            info.update(partials=len(r["partials"]), tries=tries, found=found, depth=r["depth_reached"],
                        cp_det=round(model.det_used, 3))
        info["seconds"] = round(time.time() - t0, 3)
        self._guide_info = info

    def _seed(self, model, d, words):
        """Add a decoder CP-SAT found as a particle (dropping the inconsistent fallback); -> 1 if consistent."""
        s = self.search
        if not s.consistent().any():
            self._keep([])
        free = np.setdiff1d(np.arange(26), s.active)
        if free.size:
            d[free] = d[free][self.guide_rng.permutation(free.size)]
        p = self._add(d, words)
        if s.consistent()[p]:
            model.cut(p)
            return 1
        return 0

    def _hint(self, model, h):
        if self._hint_override is not None and not self.search.consistent().any():
            model.hint_decoder(self._hint_override)
        else:
            super()._hint(model, h)
