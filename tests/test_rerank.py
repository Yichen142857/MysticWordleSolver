"""Candidate reranker: the recorded set always holds the expert's pick, and the agent plays valid games."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ortools")

from mystic_wordle import WordleEnv  # noqa: E402
from mystic_wordle.baselines.exact import ExactSolver  # noqa: E402
from mystic_wordle.rerank import FEAT_DIM, RerankAgent, featurize, make_policy  # noqa: E402

from test_baselines import run, sample_dict  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import train_rerank  # noqa: E402


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(20)


def play_recording(agent, env, seed, n):
    obs, _ = env.reset(seed, n=n)
    agent.reset(obs, seed)
    decisions, done = [], False
    while not done:
        g = agent.act(obs)
        decisions.append(agent.last_decision)
        obs, _, done, _, info = env.step(g)
        assert not info["rejected"]
    return decisions, env.state


def test_candidate_set_holds_the_expert_pick(small_dict):
    env = WordleEnv(small_dict)
    agent = ExactSolver(small_dict, cp_seconds=2, full_candidates=True)
    decisions, _ = play_recording(agent, env, 3, 4)
    for d in decisions:
        words = [c[0] for c in d["cands"]]
        assert d["guess"] in words and len(words) == len(set(words))
        assert {"budget_left", "unsolved", "support", "well_supported"} <= set(d["ctx"])
        x = featurize(d["cands"], d["ctx"])
        assert x.shape == (len(words), FEAT_DIM) and np.isfinite(x).all()


def test_rerank_agent_plays_valid_games(small_dict, tmp_path):
    path = tmp_path / "r.pt"
    torch.save({"model": make_policy(hidden=8, layers=1).state_dict(),
                "model_kwargs": {"hidden": 8, "layers": 1}}, path)
    agent = RerankAgent(small_dict, str(path), cp_seconds=2)
    env = WordleEnv(small_dict)
    won, guesses = run(agent, env, 5, 4)
    assert len(guesses) == len(set(guesses))


def test_training_examples_round_trip(small_dict, tmp_path):
    env = WordleEnv(small_dict)
    agent = ExactSolver(small_dict, cp_seconds=2, full_candidates=True)
    decisions, state = play_recording(agent, env, 7, 4)
    row = {"decisions": decisions, "won": state.won}
    p = tmp_path / "demo.jsonl"
    p.write_text(json.dumps(row) + "\n")
    ex, skipped = train_rerank.examples(train_rerank.load([p]))
    assert skipped == 0 and len(ex) == len(decisions)
    lg, good = train_rerank.logits_of(make_policy(hidden=8, layers=1), ex)
    assert lg.shape[0] == len(ex) and good.any(1).all()
    assert torch.isfinite(train_rerank.nll(lg, good)).all()


def test_rl_sampling_agent_records_endgame_turns(small_dict, tmp_path):
    import train_rl

    path = tmp_path / "r.pt"
    torch.save({"model": make_policy(hidden=8, layers=1).state_dict(),
                "model_kwargs": {"hidden": 8, "layers": 1}}, path)
    agent = train_rl.SamplingRerank(small_dict, str(path), cp_seconds=2)
    agent.tau, agent.focus_slack, agent.rng = 3.0, 99, np.random.default_rng(0)
    env = WordleEnv(small_dict)
    decisions, state = play_recording(agent, env, 5, 4)
    assert len(agent.trace) == len(decisions)  # every turn is an endgame turn at focus_slack=99
    assert all(x.shape[1] == FEAT_DIM and 0 <= a < x.shape[0] for x, a, _ in agent.trace)
    assert len(state.history) == len({h.guess for h in state.history})
