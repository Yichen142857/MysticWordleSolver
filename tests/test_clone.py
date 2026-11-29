"""Behavioral clone: features read only the observation, and the agent plays valid, unrepeated words."""

import pytest

torch = pytest.importorskip("torch")

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402
from mystic_wordle.clone import (GLOBAL_DIM, TURN_DIM, CloneAgent, ClonePolicy, encode_obs,  # noqa: E402
                                 word_features)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = Dictionary.load()
    env = WordleEnv(d, TargetSampler(d.target_pool("val")), CipherSampler("random"))
    path = tmp_path_factory.mktemp("bc") / "bc.pt"
    torch.manual_seed(0)
    torch.save({"model": ClonePolicy(hidden=32, emb=16).state_dict(),
                "model_kwargs": {"hidden": 32, "emb": 16}}, path)
    return d, env, CloneAgent(d, str(path))


def test_word_features_one_hot():
    x = word_features(["sheets"])
    assert x.shape[1] == 10 * 26 + 26 + 6
    assert x[0, :260].sum() == 6  # one letter per position


def test_encode_obs_shapes(setup):
    d, env, agent = setup
    obs, _ = env.reset(seed=1, n=5)
    turns, g = encode_obs(obs, agent.feat)
    assert turns.shape == (1, TURN_DIM) and g.shape == (GLOBAL_DIM,)
    obs, *_ = env.step("sheets")
    obs, *_ = env.step("planets")
    turns, _ = encode_obs(obs, agent.feat)
    assert turns.shape == (2, TURN_DIM)


def test_agent_plays_valid_unrepeated_words(setup):
    d, env, agent = setup
    obs, _ = env.reset(seed=2, n=4)
    agent.reset(obs, 2)
    done, seen = False, set()
    while not done:
        g = agent.act(obs)
        assert d.is_valid_guess(g) and g not in seen
        seen.add(g)
        obs, _, done, _, _ = env.step(g)
    assert env.state.rejections == 0
    assert len(seen) == obs["budget_total"]
