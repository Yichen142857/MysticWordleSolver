"""Learned compute allocation for v7-det (README: "Compute allocation").

v7-det gives CP-SAT the same budget (cp_det units) on every turn, plus boost_det on
turns with no consistent decoder. More compute helps on average (84% -> 90% -> 97%
wins as per-turn budgets grew), but many turns do not need it: their decision would
be the same with a fraction of the budget. AllocSolver gives each turn one of three
budgets, lo_mult, 1 or hi_mult times cp_det, chosen from features known before the
search starts, so that the average work per turn stays at v7-det's while the work
goes where it changes decisions. The boost rule is v7's, unchanged.

Policies:
  "learned":  a logistic model predicts P(the guess with the low budget differs from the
              guess with the high budget); below t_lo -> low budget, at or above t_hi ->
              high budget, in between -> v7's. Weights and thresholds come from
              scripts/fit_alloc.py, fitted on counterfactual turns of train-split games
              (scripts/alloc_data.py) under the constraint that mean work per turn
              does not exceed v7-det's.
  "schedule": the hand-made ablation from the same fit: low budget for the first k0
              guesses, high budget once the slack (guesses left - unsolved) is <= s0.
  None:       v7-det's budget on every turn, but the features are recorded (used to
              collect training data; plays exactly like v7-det).

Budget guard (alloc_guard=True, default): thresholds that keep mean work equal on the
training turns can still overspend in play, because spending changes later states. So
each game keeps a bank: v7-det's mean work per turn on the training data
(fit.v7_work_per_turn) minus the work actually used, summed over earlier turns. A
turn may take the high budget only if the bank covers its extra cost
((hi_mult - 1) * cp_det); otherwise it gets v7's budget. High budgets are thus paid
for by earlier savings, and a game cannot run far above v7-det's mean.

Features and the chosen budget are written to each turn's stats ("alloc").
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from .exact import ExactSolver

FEATURES = ["bias", "turn", "budget_left", "unsolved", "n", "slack", "slack_le_2", "log_support_start",
            "no_support_start", "prev_det_frac", "prev_complete", "prev_log_consistent", "prev_solves",
            "active", "new_letters", "solved_last", "first_turns"]


def turn_features(agent, obs, ok) -> dict:
    """Features known at the start of a turn, before CP-SAT runs."""
    s = agent.search
    hist = obs["history"]
    k = len(hist)
    unsolved = sum(not x for x in obs["solved"])
    left = obs["budget_left"]
    slack = left - unsolved
    prev = agent.stats[-1] if agent.stats else {}
    prev_budget = prev.get("alloc", {}).get("budget") or agent.cp_det or 1.0
    seen = set("".join(g for g, _ in hist[:-1]))
    last = hist[-1][0] if hist else ""
    solved_last = 0.0
    if hist:
        before = hist[-2][1] if k >= 2 else None
        for u, f in enumerate(hist[-1][1]):
            if f is not None and obs["solved"][u] and (before is None or before[u] is not None):
                solved_last = 1.0
    f = {
        "bias": 1.0,
        "turn": k / 20,
        "budget_left": left / 20,
        "unsolved": unsolved / 8,
        "n": obs["n"] / 8,
        "slack": slack / 12,
        "slack_le_2": float(slack <= 2),
        "log_support_start": math.log1p(len(ok)) / 4,
        "no_support_start": float(len(ok) == 0),
        "prev_det_frac": min(prev.get("cp_det", 0.0) / prev_budget, 2.0) if prev else 0.0,
        "prev_complete": float(prev.get("complete", False)),
        "prev_log_consistent": math.log1p(prev.get("consistent", 0)) / 4,
        "prev_solves": min(prev.get("solves", 0), 20) / 20,
        "active": len(getattr(s, "active", [])) / 26,
        "new_letters": len(set(last) - seen) / 10,
        "solved_last": solved_last,
        "first_turns": float(k <= 3),
    }
    return f


def vector(f: dict) -> np.ndarray:
    return np.array([f[name] for name in FEATURES], dtype=float)


def fit_logistic(X, y, l2=1.0, iters=50):
    """L2-regularized logistic regression by Newton's method (bias not penalized)."""
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y) + reg * w
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, X):
    return 1 / (1 + np.exp(-(np.atleast_2d(X) @ w)))


class AllocSolver(ExactSolver):
    name = "alloc"

    def __init__(self, dictionary, known_cipher=None, preset=None, alloc=None, alloc_policy="learned",
                 alloc_guard=True, **kw):
        super().__init__(dictionary, known_cipher, preset=preset, **kw)
        if self.cp_det is None:
            raise ValueError("AllocSolver needs fixed-work budgets (cp_det)")
        self.policy = None
        self.alloc_path = alloc
        self.guard = alloc_guard
        if alloc is not None:
            cfg = json.loads(Path(alloc).read_text())
            if cfg["features"] != FEATURES:
                raise ValueError(f"{alloc} was fitted with other features")
            self.cfg = cfg
            self.policy = alloc_policy
            if alloc_policy not in ("learned", "schedule"):
                raise ValueError("alloc_policy must be 'learned' or 'schedule'")
            self.w = np.array(cfg["weights"])

    def _turn_det(self, obs, ok):
        f = turn_features(self, obs, ok)
        info = {"policy": self.policy or "v7"}
        level = "default"
        if self.policy == "learned":
            p = float(predict(self.w, vector(f))[0])
            info["p_change"] = round(p, 4)
            if p < self.cfg["t_lo"]:
                level = "lo"
            elif p >= self.cfg["t_hi"]:
                level = "hi"
        elif self.policy == "schedule":
            sch = self.cfg["schedule"]
            k = len(obs["history"])
            slack = obs["budget_left"] - sum(not x for x in obs["solved"])
            if slack <= sch["s0"]:
                level = "hi"
            elif k < sch["k0"]:
                level = "lo"
        if self.policy and level == "hi" and self.guard:
            ref = self.cfg.get("fit", {}).get("v7_work_per_turn", self.cp_det)
            bank = sum(ref - st["cp_det"] for st in self.stats if "alloc" in st and "cp_det" in st)
            info["bank"] = round(bank, 3)
            if bank < (self.cfg["hi_mult"] - 1.0) * self.cp_det:
                level = "default"
                info["downgraded"] = True
        mult = {"lo": self.cfg["lo_mult"], "hi": self.cfg["hi_mult"]}.get(level, 1.0) if self.policy else 1.0
        budget = self.cp_det * mult
        info.update(level=level, budget=round(budget, 3), features={k: round(v, 4) for k, v in f.items()})
        self._turn_extra = {"alloc": info}
        return budget


def fork(agent):
    """An independent copy of a solver mid-game (its search state and random stream), sharing
    the read-only dictionary and word table. Used to replay one turn at another budget."""
    c = copy.copy(agent)
    memo = {id(agent.search.table): agent.search.table}
    c.search, c.rng = copy.deepcopy((agent.search, agent.rng), memo)
    c.stats = list(agent.stats)
    c.last_decision = None
    return c
