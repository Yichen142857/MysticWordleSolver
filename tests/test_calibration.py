import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mystic_wordle import WordleEnv
from mystic_wordle.baselines.exact import ExactSolver
from mystic_wordle.calibration import FEATURES, Calibrator, examples_from_rows, features, metrics

from test_baselines import sample_dict

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tiny_dict():
    return sample_dict(6, seed=1)


def test_feature_vector_matches_names():
    top = [("aaaaa", 0.6), ("bbbbb", 0.3), ("ccccc", 0.1)]
    x = features(top, 1, support=2, complete=False, turn=7, budget_left=9, n_unsolved=3, n=4, word_len=5)
    assert len(x) == len(FEATURES)
    assert x[FEATURES.index("support_2_3")] == 1.0 and x[FEATURES.index("support_0")] == 0.0
    assert x[FEATURES.index("is_top1")] == 0.0 and x[FEATURES.index("rank")] == 1.0


def test_fit_beats_base_rate_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(4000)] + [rng.normal(size=4000) for _ in range(len(FEATURES) - 1)])
    true_w = np.zeros(len(FEATURES)); true_w[0], true_w[1], true_w[7] = -1.0, 2.0, -3.0
    y = (rng.random(4000) < 1 / (1 + np.exp(-(X @ true_w)))).astype(float)
    cal = Calibrator().fit(X, y)
    base = metrics(np.full(len(y), y.mean()), y)["log_loss"]
    assert metrics(cal.predict(X), y)["log_loss"] < base - 0.1
    path = tmp_path / "c.json"
    cal.save(path)
    again = Calibrator.load(path)
    assert np.allclose(again.predict(X[:10]), cal.predict(X[:10]))
    bad = json.loads(path.read_text()); bad["features"] = bad["features"][:-1]
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        Calibrator.load(path)


def _played_rows(dictionary, calibrator=None, seeds=(0, 1)):
    env = WordleEnv(dictionary, budget_fn=lambda n: n + 12)
    rows = []
    for seed in seeds:
        agent = ExactSolver(dictionary, cp_seconds=1, n_hypotheses=256, n_probes=300, calibrator=calibrator)
        obs, _ = env.reset(seed, n=4)
        agent.reset(obs, seed)
        decisions, done = [], False
        while not done:
            agent.last_decision = None
            g = agent.act(obs)
            decisions.append(agent.last_decision)
            obs, _, done, *_ = env.step(g)
        s = env.state
        rows.append({"agent": "exact", "n": 4, "game": seed, "budget": s.budget_total, "targets": list(s.targets),
                     "guess_list": [h.guess for h in s.history], "won": s.won, "decisions": decisions,
                     "n_solved": sum(s.solved), "solved": list(s.solved)})
    return rows


def test_examples_from_recorded_games(tiny_dict):
    rows = _played_rows(tiny_dict)
    X, y, gid = examples_from_rows(rows)
    assert X.shape[1] == len(FEATURES) and len(y) == len(gid) > 0
    assert 0 < y.sum() < len(y)


def test_calibrated_agent_uses_recorded_features(tiny_dict):
    """The calibrated P(solve) the agent acted on is reproduced from the recorded decision."""
    w = np.zeros(len(FEATURES)); w[FEATURES.index("bias")] = -0.5; w[FEATURES.index("logit_p")] = 1.3
    w[FEATURES.index("support_0")] = -4.0
    cal = Calibrator(w)
    rows = _played_rows(tiny_dict, calibrator=cal, seeds=(2,))
    checked = 0
    for k, d in enumerate(rows[0]["decisions"]):
        assert d.get("calibrated") is True
        miss = 1.0
        for top in d["marginals"].values():
            top = [(a, float(p)) for a, p in top]
            for r, (word, _) in enumerate(top):
                if word == d["guess"]:
                    q = cal.predict([features(top, r, d["support"], d["complete"], k, rows[0]["budget"] - k,
                                              len(d["marginals"]), 4, len(word))])[0]
                    miss *= 1 - q
        assert d["p_solve"] == pytest.approx(1 - miss, abs=1e-3)
        checked += 1
    assert checked > 0


def test_compare_and_analyze_scripts(tiny_dict, tmp_path):
    rows = _played_rows(tiny_dict, seeds=(0, 1, 2))
    a = tmp_path / "a.jsonl"
    a.write_text("".join(json.dumps(r) + "\n" for r in rows))
    flipped = [dict(r, won=not r["won"]) if r["game"] == 0 else r for r in rows]
    b = tmp_path / "b.jsonl"
    b.write_text("".join(json.dumps(r) + "\n" for r in flipped))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_runs.py"), str(a), str(b)],
                         check=True, capture_output=True, text=True).stdout
    assert "3 common games" in out and "identical guess lists: 3 of 3" in out
    only = 1 if rows[0]["won"] else 0
    assert f"won only by A: {only}, only by B: {1 - only}" in out
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_losses.py"), str(a)],
                         check=True, capture_output=True, text=True).stdout
    assert "Top-1 word at P >= 0.95" in out and "3 games" in out
