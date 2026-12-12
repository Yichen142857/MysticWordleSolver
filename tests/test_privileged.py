"""privrank: the privileged label kernel against brute force, its invariants, the play-time
features, and the agent (valid games; with margin = inf it plays exactly like the control)."""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from mystic_wordle import Cipher, WordleEnv
from mystic_wordle.baselines import kernels as K
from mystic_wordle.baselines.search import CipherSearch, WordTable
from mystic_wordle.privileged import (EXTRA_DIM, ProbeLabeler, ambiguous_letters, extra_features,
                                      featurize_priv, true_decoder)

from test_baselines import run, sample_dict  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(20)


def state_after(d, seed, n, k):
    """Env and observation after k random dictionary guesses."""
    env = WordleEnv(d)
    obs, _ = env.reset(seed, n=n)
    rng = np.random.default_rng(seed)
    words = sorted(d.guesses)
    for g in rng.choice(words, size=k, replace=False):
        obs, *_ = env.step(str(g))
        if env.state.won or env.state.budget_left == 0:
            break
    return env, obs


def brute_log_mass(table, obs, cipher):
    """log sum over d0 and its 325 one-swap variants of prod_i nz_i, with kernels.target_stats."""
    s = CipherSearch(table, obs, 1, np.random.default_rng(0), known_cipher=cipher)
    s.sync(obs)
    d0 = true_decoder(cipher)
    v, nz = np.zeros(s.N, np.int64), np.zeros(s.N, np.int64)
    total = 0.0
    for a, b in [(None, None)] + list(itertools.combinations(range(26), 2)):
        d = d0.copy()
        if a is not None:
            d[a], d[b] = d0[b], d0[a]
        K.target_stats(d, *s._args(), v, nz)
        if (v == 0).all():
            total += float(np.prod(nz.astype(float)))
    return math.log(total)


@pytest.mark.parametrize("seed,n,k", [(1, 4, 3), (2, 6, 6), (3, 5, 9)])
def test_label_kernel_matches_brute_force(small_dict, seed, n, k):
    env, obs = state_after(small_dict, seed, n, k)
    table = WordTable(small_dict.targets)
    lab = ProbeLabeler(table, obs, env.state.cipher, env.state.targets)
    assert lab.state()[0] == pytest.approx(brute_log_mass(table, obs, env.state.cipher), abs=1e-9)


def test_a_guess_never_adds_mass_and_solves_are_flagged(small_dict):
    env, obs = state_after(small_dict, 7, 5, 4)
    table = WordTable(small_dict.targets)
    lab = ProbeLabeler(table, obs, env.state.cipher, env.state.targets,
                       alts=np.stack([np.random.default_rng(i).permutation(26) for i in range(3)]))
    before = lab.state()[0]
    for w in sorted(small_dict.guesses)[:15]:
        assert lab.label(w)[0] <= before + 1e-9
    unsolved = [t for t, s in zip(env.state.targets, env.state.solved) if not s]
    out = lab.label(unsolved[0])
    assert out[4] == 1 and out[1] <= lab.state()[1] + 1e-9


def test_true_decoder_inverts_the_cipher():
    c = Cipher.from_swaps("ab", "xz")
    d = true_decoder(c)
    for x in "abcxyz":
        assert chr(97 + d[ord(c.encode(x)) - 97]) == x


def test_ambiguous_letters_and_features():
    assert ambiguous_letters([]) == 26
    assert ambiguous_letters(["abcde"]) == 21  # the 21 unused letters share the empty signature
    assert ambiguous_letters(["abcde", "fghij", "klmno", "pqrst", "uvwxy"]) == 0  # z alone stays unused
    cands = [["abcde", 5.0, 0.0], ["fghij", 4.0, 0.1], ["aaaaa", 1.0, 0.0]]
    x = extra_features(cands, ["abcde"])
    assert x.shape == (3, EXTRA_DIM) and np.isfinite(x).all()
    assert x[0, 0] == 0 and x[1, 0] > 0  # repeating a guess separates nothing; new letters do
    ctx = {"budget_left": 10, "budget_total": 16, "unsolved": 4, "turn": 1, "n": 4, "complete": False,
           "support": 64, "well_supported": True}
    assert np.isfinite(featurize_priv(cands, ctx, ["abcde"])).all()


def needs(*mods):
    """Skip only the tests that need these packages (torch for the agent, ortools for CP-SAT)."""
    import importlib.util
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    return pytest.mark.skipif(bool(missing), reason=f"needs {', '.join(missing)}")


def tiny_checkpoint(path, margin):
    import torch
    from mystic_wordle.privrank import IN_DIM, make_value_net
    torch.manual_seed(0)
    torch.save({"model": make_value_net(hidden=8, layers=1).state_dict(),
                "model_kwargs": {"hidden": 8, "layers": 1}, "in_dim": IN_DIM, "margin": margin}, path)


@needs("torch", "ortools")
def test_privrank_plays_valid_games(small_dict, tmp_path):
    from mystic_wordle.privrank import PrivRankAgent
    path = tmp_path / "p.pt"
    tiny_checkpoint(path, 0.0)
    agent = PrivRankAgent(small_dict, str(path), cp_det=2.0)
    won, guesses = run(agent, WordleEnv(small_dict), 5, 4)
    assert len(guesses) == len(set(guesses))


@needs("torch", "ortools")
def test_privrank_without_overrides_plays_like_the_control(small_dict, tmp_path):
    from mystic_wordle.baselines.exact import ExactSolver
    from mystic_wordle.privrank import PrivRankAgent
    path = tmp_path / "p.pt"
    tiny_checkpoint(path, float("inf"))
    env = WordleEnv(small_dict)
    _, a = run(PrivRankAgent(small_dict, str(path), cp_det=2.0), env, 11, 4)
    _, b = run(ExactSolver(small_dict, cp_det=2.0, full_candidates=True), env, 11, 4)
    assert a == b


@needs("ortools")
def test_find_alternatives_are_consistent_and_not_the_truth(small_dict):
    from mystic_wordle.privileged import find_alternatives, make_alt_finder
    env, obs = state_after(small_dict, 4, 4, 5)
    finder = make_alt_finder(small_dict, cp_det=2.0)
    alts = find_alternatives(finder, obs, env.state.cipher, env.state.targets, seed=1)
    s = CipherSearch(finder.targets, obs, 1, np.random.default_rng(0), known_cipher=env.state.cipher)
    s.sync(obs)
    d0 = true_decoder(env.state.cipher)
    v, nz = np.zeros(s.N, np.int64), np.zeros(s.N, np.int64)
    for d in alts:
        K.target_stats(d, *s._args(), v, nz)
        assert (v == 0).all()
        assert not np.array_equal(d[s.active], d0[s.active])
