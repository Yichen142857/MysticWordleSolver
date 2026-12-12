import json

import numpy as np
import pytest

from mystic_wordle import WordleEnv
from mystic_wordle.guidance.constraints import Constraints, Lexicon, lexicon_features
from mystic_wordle.guidance.examples import example, random_fixed, stack, training_example
from mystic_wordle.guidance.search import full_decoder, guided_search, pick_words
from mystic_wordle.mapping.data import KMAX, NMAX, GameGenerator, decoder_labels
from mystic_wordle.scoring import score

from test_baselines import sample_dict


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(40)


@pytest.fixture(scope="module")
def games(small_dict):
    gen = GameGenerator(small_dict, sorted(small_dict.targets), p_right=(0.0, 0.4))
    rng = np.random.default_rng(0)
    out = []
    while len(out) < 12:
        obs, cipher, targets = gen.sample(rng)
        if len(obs["history"]) >= 4:
            out.append((obs, cipher, targets))
    return out


def brute_viable(obs, d, u, words):
    """Words w for which every feedback row of target u is exactly reproduced under full decoder d."""
    K = len(obs["history"])
    ok = []
    for w in words:
        good = True
        for k, (g, fb) in enumerate(obs["history"]):
            f = fb[u]
            if f is None:
                continue
            solved_here = (k + 1 < K and obs["history"][k + 1][1][u] is None) or (k + 1 == K and obs["solved"][u])
            if solved_here != (g == w):
                good = False
                break
            dec = "".join(chr(97 + d[ord(c) - 97]) for c in g)
            s = score(dec, w)
            if (s.green, s.green + s.yellow) != (f.green, f.green + f.yellow):
                good = False
                break
        ok.append(good)
    return np.array(ok)


def test_viability_is_exact_for_full_decoders(small_dict, games):
    lex = Lexicon(sorted(small_dict.targets))
    rng = np.random.default_rng(1)
    for obs, cipher, targets in games[:6]:
        C = Constraints(obs, lex)
        truth = decoder_labels(cipher)
        for d in (truth, rng.permutation(26)):
            for u in range(obs["n"]):
                words = lex.words(obs["target_lengths"][u])
                assert np.array_equal(C.viable(d, u), brute_viable(obs, d, u, words))


def test_true_partial_decoders_keep_the_true_words(small_dict, games):
    lex = Lexicon(sorted(small_dict.targets))
    rng = np.random.default_rng(2)
    for obs, cipher, targets in games:
        C = Constraints(obs, lex)
        truth = decoder_labels(cipher)
        for frac in (0.0, 0.3, 0.7, 1.0):
            d = np.full(26, -1, dtype=np.int64)
            k = int(round(frac * C.active.size))
            pick = rng.choice(C.active, size=k, replace=False) if k else []
            d[pick] = truth[pick]
            for u, t in enumerate(targets):
                assert C.viable(d, u)[lex.by_len[len(t)][3][t]]


def test_lexicon_features_mark_solves_and_misses(small_dict, games):
    lex = Lexicon(sorted(small_dict.targets))
    for obs, _, targets in games:
        pinned, excluded = lexicon_features(obs, lex, KMAX, NMAX)
        for u, t in enumerate(targets):
            index = lex.by_len[len(t)][3]
            guessed = [g for g, _ in obs["history"]]
            assert (pinned[u] == index[t]) == (t in guessed and obs["solved"][u])
            for k, g in enumerate(guessed):
                if excluded[k, u] >= 0:
                    assert g != t and lex.words(len(t))[excluded[k, u]] == g


class Oracle:
    """A predictor that knows the true decoder."""

    def __init__(self, truth):
        self.truth = truth

    def predict(self, obs, fixed_list):
        q = np.full((26, 26), 1e-3)
        q[np.arange(26), self.truth] = 1.0
        return np.stack([q / q.sum(1, keepdims=True)] * len(fixed_list))


def test_guided_search_with_an_oracle_finds_the_truth(small_dict, games):
    lex = Lexicon(sorted(small_dict.targets))
    for obs, cipher, targets in games[:4]:
        truth = decoder_labels(cipher)
        r = guided_search(obs, Oracle(truth), lex, beam=2, branch=2)
        assert r["found"], r
        d, masks = r["found"][0]
        act = Constraints(obs, lex).active
        assert (d[act] == truth[act]).all()
        words = pick_words(masks, obs["target_lengths"], lex)
        assert sorted(words) == sorted(targets) or all(w is not None for w in words)
        full = full_decoder(d, np.random.default_rng(0))
        assert sorted(full) == list(range(26)) and (full[act] == truth[act]).all()


def test_guided_search_stops_at_the_requested_depth(small_dict, games):
    lex = Lexicon(sorted(small_dict.targets))
    obs, cipher, _ = games[0]
    r = guided_search(obs, Oracle(decoder_labels(cipher)), lex, beam=3, branch=2, stop_frac=0.5)
    act = Constraints(obs, lex).active
    assert r["partials"] and not r["found"]
    for _, d in r["partials"]:
        assert (d[act] >= 0).sum() >= int(np.ceil(0.5 * act.size))


def test_sinkhorn_masks_rows_and_has_finite_gradients():
    torch = pytest.importorskip("torch")
    from mystic_wordle.guidance.lmf import sinkhorn
    torch.manual_seed(0)
    logits = torch.randn(2, 26, 26, requires_grad=True)
    rows = torch.zeros(2, 26, dtype=torch.bool)
    rows[:, :10] = True
    cols = torch.ones(2, 26, dtype=torch.bool)
    cols[:, :5] = False
    P = sinkhorn(logits * 5, rows, cols)
    assert torch.allclose(P[:, :10].sum(-1), torch.ones(2, 10), atol=1e-5)
    assert (P[:, 10:] == 0).all() and (P[:, :, :5] == 0).all()
    # Columns are capped at 1 inside the rounds; the final row normalization can push a few
    # slightly over, so the one-to-one constraint is approximate (soft) by design.
    assert (P.sum(1) <= 1.25).all()
    (P * torch.randn_like(P)).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_network_trains_one_step_and_is_equivariant(small_dict):
    torch = pytest.importorskip("torch")
    from mystic_wordle.guidance.lmf import LearnedMeanField, loss_and_metrics, to_torch
    words = sorted(small_dict.targets)
    lex = Lexicon(words)
    gen = GameGenerator(small_dict, words, p_right=(0.0, 0.4))
    rng = np.random.default_rng(3)
    ex = [training_example(gen, lex, rng) for _ in range(4)]
    X, y = stack([e[0] for e in ex]), np.stack([e[1] for e in ex])
    torch.manual_seed(0)
    model = LearnedMeanField(words, iters=3)
    b = to_torch(X)
    outs = model(b, return_all=True)
    loss = sum(loss_and_metrics(o, torch.as_tensor(y), b)[0] for o in outs)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # Relabel typed letters: x -> perm[x]. Rows of the output must follow.
    perm = np.random.default_rng(4).permutation(26)
    Y = {k: v.copy() for k, v in X.items()}
    L = X["letters"]
    Y["letters"] = np.where(L < 26, perm[np.minimum(L, 25)], L).astype(L.dtype)
    Y["active"] = np.zeros_like(X["active"])
    Y["active"][:, perm] = X["active"]
    Y["fixed"] = np.full_like(X["fixed"], -1)
    Y["fixed"][:, perm] = X["fixed"]
    model.eval()
    with torch.no_grad():
        a, c = model(to_torch(X)), model(to_torch(Y))
    assert torch.allclose(a, c[:, perm], atol=1e-3)


def test_network_predictor_returns_distributions(small_dict, games):
    pytest.importorskip("torch")
    from mystic_wordle.guidance.predictors import make_predictor
    words = sorted(small_dict.targets)
    pred = make_predictor("lmf0", words)
    obs, cipher, _ = games[0]
    act = Constraints(obs, Lexicon(words)).active
    fx = random_fixed(np.random.default_rng(0), act, decoder_labels(cipher), 0.5)
    q = pred.predict(obs, [np.full(26, -1), fx])
    assert q.shape == (2, 26, 26)
    open_rows = [x for x in act if fx[x] < 0]
    assert np.allclose(q[1][open_rows].sum(1), 1.0, atol=1e-4)
    assert np.allclose(q[1][open_rows][:, fx[fx >= 0]], 0.0, atol=1e-6)


def test_cpsat_completes_a_true_partial_decoder(small_dict, games):
    pytest.importorskip("ortools")
    from mystic_wordle.baselines.exact import GameModel
    from mystic_wordle.baselines.search import CipherSearch, WordTable
    table = WordTable(small_dict.targets)
    obs, cipher, _ = games[1]
    s = CipherSearch(table, obs, 1, np.random.default_rng(0))
    s.sync(obs)
    m = GameModel(s, obs["history"])
    truth = decoder_labels(cipher)
    dp = np.full(26, -1, dtype=np.int64)
    half = s.active[: len(s.active) // 2]
    dp[half] = truth[half]
    st, d, words = m.solve_partial(dp, 60, 0, det=20)
    assert st == "found" and (d[half] == truth[half]).all()
    bad = dp.copy()
    bad[half[0]], bad[half[1]] = truth[half[1]], truth[half[0]]
    st2, d2, _ = m.solve_partial(bad, 60, 0, det=20)
    assert st2 != "found" or (d2[half] == bad[half]).all()


def test_guided_solver_plays_and_records(small_dict):
    pytest.importorskip("ortools")
    pytest.importorskip("torch")
    from mystic_wordle.baselines.guided import GuidedSolver
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 6)
    for mode in ("hint", "partial", "confident"):
        agent = GuidedSolver(small_dict, preset="v7", cp_det=0.2, boost_det=0.2, n_hypotheses=128, n_probes=200,
                             guide="lmf0", guide_mode=mode, guide_beam=2, guide_branch=2)
        obs, _ = env.reset(5, n=4)
        agent.reset(obs, 5)
        done = False
        while not done:
            obs, _, done, _, info = env.step(agent.act(obs))
            assert not info["rejected"]
        for t in agent.stats:
            if "guide" in t:
                assert t["guide"]["mode"] == mode and t["guide"]["seconds"] >= 0


def test_confident_partial_with_an_oracle_fixes_true_letters(small_dict, games):
    lex = Lexicon(sorted(small_dict.targets))
    for obs, cipher, _ in games[:4]:
        truth = decoder_labels(cipher)
        r = guided_confident(obs, lex, truth, tau=0.9)
        act = Constraints(obs, lex).active
        assert r["fixed"] == act.size and (r["d"][act] == truth[act]).all()
        r2 = guided_confident(obs, lex, truth, tau=1.01)  # nothing is that confident
        assert r2["fixed"] == 0 and r2["q0"] is not None


def guided_confident(obs, lex, truth, tau):
    from mystic_wordle.guidance.search import confident_partial
    return confident_partial(obs, Oracle(truth), lex, tau=tau)


def test_bench_states_from_decision_records(tmp_path):
    import sys
    from pathlib import Path
    from mystic_wordle.guidance.replay import states_from
    row = {"n": 4, "game": 3, "seed": 7, "targets": ["a"] * 4, "guess_list": ["w1", "w2", "w3", "w4"],
           "decisions": [{"support": 0}, {"support": 5}, {"support": 0}, {"support": 0}]}
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(row) + "\n")
    st = states_from([f])
    assert [s["k"] for s in st] == [2, 3] and st[0]["guesses"] == ["w1", "w2"]
    assert [s["k"] for s in states_from([f], which="all")] == [1, 2, 3]
