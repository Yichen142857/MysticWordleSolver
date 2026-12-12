import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mystic_wordle import WordleEnv
from mystic_wordle.baselines import kernels as K

from test_baselines import run, sample_dict

pytest.importorskip("ortools")
from mystic_wordle.baselines.alloc import FEATURES, AllocSolver, fit_logistic, fork, predict  # noqa: E402
from mystic_wordle.baselines.exact import ExactSolver  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FAST = dict(preset="v7", cp_det=1.0, boost_det=1.0, n_hypotheses=256, n_probes=300)


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(20)


@pytest.mark.parametrize("seed", [3, 8])
def test_recording_mode_plays_exactly_like_v7(small_dict, seed):
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 4)
    _, g_base = run(ExactSolver(small_dict, **FAST), env, seed, 4)
    agent = AllocSolver(small_dict, **FAST)
    _, g_rec = run(agent, env, seed, 4)
    assert g_base == g_rec
    recorded = [t["alloc"] for t in agent.stats if "alloc" in t]
    assert recorded and all(r["level"] == "default" and set(r["features"]) == set(FEATURES) for r in recorded)


def test_fork_replays_a_turn_identically_and_leaves_the_original(small_dict):
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 4)
    agent = AllocSolver(small_dict, **FAST)
    obs, _ = env.reset(5, n=4)
    agent.reset(obs, 5)
    for _ in range(3):
        obs, *_ = env.step(agent.act(obs))
    D_before = agent.search.D.copy()
    a, b = fork(agent), fork(agent)
    K.seed_rng(123)
    ga = a.act(obs)
    K.seed_rng(123)
    gb = b.act(obs)
    assert ga == gb
    assert np.array_equal(agent.search.D, D_before)
    assert a.search is not agent.search and a.rng is a.search.rng and a.search.table is agent.search.table


def test_learned_policy_sets_budgets(small_dict, tmp_path):
    cfg = {"features": FEATURES, "weights": [0.0] * len(FEATURES), "t_lo": 0.6, "t_hi": 0.9,
           "lo_mult": 0.25, "hi_mult": 4.0, "schedule": {"k0": 2, "s0": 1}}
    f = tmp_path / "alloc.json"
    f.write_text(json.dumps(cfg))
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 4)
    agent = AllocSolver(small_dict, **FAST, alloc=str(f))              # p = 0.5 < t_lo: every turn low
    run(agent, env, 2, 4)
    levels = {t["alloc"]["level"] for t in agent.stats if "alloc" in t}
    budgets = {t["alloc"]["budget"] for t in agent.stats if "alloc" in t}
    assert levels == {"lo"} and budgets == {0.25}
    sched = AllocSolver(small_dict, **FAST, alloc=str(f), alloc_policy="schedule", alloc_guard=False)
    run(sched, env, 2, 4)
    recs = [t["alloc"] for t in sched.stats if "alloc" in t]
    for r in recs:
        k = round(r["features"]["turn"] * 20)
        slack = round(r["features"]["slack"] * 12)
        want = "hi" if slack <= 1 else ("lo" if k < 2 else "default")
        assert r["level"] == want


def test_budget_guard_pays_for_high_budgets_with_savings(small_dict, tmp_path):
    cfg = {"features": FEATURES, "weights": [0.0] * len(FEATURES), "t_lo": -1.0, "t_hi": 0.0,
           "lo_mult": 0.25, "hi_mult": 4.0, "schedule": {"k0": 0, "s0": -99}, "fit": {"v7_work_per_turn": 1.0}}
    f = tmp_path / "alloc.json"
    f.write_text(json.dumps(cfg))
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 4)
    free = AllocSolver(small_dict, **FAST, alloc=str(f), alloc_guard=False)   # p = 0.5 >= t_hi: always high
    run(free, env, 2, 4)
    assert {t["alloc"]["level"] for t in free.stats if "alloc" in t} == {"hi"}
    guarded = AllocSolver(small_dict, **FAST, alloc=str(f))
    run(guarded, env, 2, 4)
    recs = [t for t in guarded.stats if "alloc" in t]
    for i, t in enumerate(recs):
        bank = sum(1.0 - s["cp_det"] for s in recs[:i] if "cp_det" in s)
        assert (t["alloc"]["level"] == "hi") == (bank >= 3.0)
    assert any(t["alloc"].get("downgraded") for t in recs)


def test_fit_logistic_recovers_a_separable_rule():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(400), rng.normal(size=(400, 2))]
    y = (X[:, 1] - X[:, 2] > 0).astype(float)
    w = fit_logistic(X, y, l2=0.1)
    assert ((predict(w, X) > 0.5) == y.astype(bool)).mean() > 0.95


def test_fit_alloc_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    lines = []
    for g in range(10):
        turns = []
        for k in range(1, 9):
            feats = {name: float(rng.random()) for name in FEATURES}
            feats["bias"], feats["turn"], feats["slack"] = 1.0, k / 20, (10 - k) / 12
            hard = feats["slack_le_2"] > 0.5
            turns.append({"k": k, "features": feats,
                          "lo": {"guess": "x" if hard else "a", "cp_det": 10.0, "hit": False},
                          "default": {"guess": "x" if hard else "a", "cp_det": 40.0, "hit": False},
                          "hi": {"guess": "a", "cp_det": 160.0, "hit": True}})
        lines.append(json.dumps({"n": 4, "game": g, "turns": turns}))
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(lines) + "\n")
    out = tmp_path / "alloc.json"
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_alloc.py"), str(data), "--out", str(out)],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr
    cfg = json.loads(out.read_text())
    assert cfg["features"] == FEATURES and cfg["fit"]["learned"]["work"] <= cfg["fit"]["v7_work_per_turn"] + 1e-9
    assert cfg["fit"]["learned"]["agree"] >= cfg["fit"]["schedule"]["agree"] - 1e-9
