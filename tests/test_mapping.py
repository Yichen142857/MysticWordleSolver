import numpy as np
import pytest

from mystic_wordle import CipherSampler, WordleEnv
from mystic_wordle.mapping.data import (A, KMAX, GameGenerator, assign, decoder_labels, decoder_to_cipher_string,
                                        encode_obs, load_guess_lists, stack)

from test_baselines import sample_dict


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(40)


def test_decoder_labels_invert_the_cipher():
    c = CipherSampler("random").sample(np.random.default_rng(1))
    d = decoder_labels(c)
    for x in range(A):  # typed letter x decodes to plaintext d[x]: encoding d[x] gives x back
        assert c.encode(chr(97 + d[x])) == chr(97 + x)
    assert decoder_to_cipher_string(d) == c.mapping


def test_generated_games_match_the_environment(small_dict):
    gen = GameGenerator(small_dict, sorted(small_dict.targets))
    rng = np.random.default_rng(0)
    env = WordleEnv(small_dict, budget_fn=lambda n: KMAX)
    for _ in range(20):
        obs, cipher, targets = gen.sample(rng)
        o2, _ = env.reset(0, targets=targets, cipher=cipher)
        for g, _ in obs["history"]:
            o2, *_ = env.step(g)
        assert o2["history"] == obs["history"] and o2["solved"] == obs["solved"]
        a, b = encode_obs(obs), encode_obs(o2)
        assert all(np.array_equal(a[k], b[k]) for k in a)


def test_encode_marks_solving_guess(small_dict):
    gen = GameGenerator(small_dict, sorted(small_dict.targets))
    rng = np.random.default_rng(3)
    seen = 0
    for _ in range(40):
        obs, _, targets = gen.sample(rng)
        f = encode_obs(obs)
        for u, t in enumerate(targets):
            ks = [k for k, (g, _) in enumerate(obs["history"]) if g == t]
            assert f["solved_by"][:, u].sum() == len(ks)
            if ks:
                seen += 1
                assert f["solved_by"][ks[0], u] and not f["fbm"][ks[0] + 1:, u].any()
        guessed = {ch for g, _ in obs["history"] for ch in g}
        assert set(np.flatnonzero(f["active"])) == {ord(ch) - 97 for ch in guessed}
    assert seen > 0


def test_assign_is_one_to_one_and_follows_confident_rows():
    rng = np.random.default_rng(0)
    p = rng.random((A, A))
    p[3, 7] = 10.0
    active = np.zeros(A, dtype=bool)
    active[[3, 4, 5]] = True
    d = assign(p, active)
    assert sorted(d) == list(range(A)) and d[3] == 7


def test_guess_lists_refuse_non_train_games(tmp_path):
    import json
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps({"n": 4, "game": 0, "guess_list": ["apple"], "targets": ["zebra"]}) + "\n")
    with pytest.raises(ValueError):
        load_guess_lists([f], ["apple"])
    assert load_guess_lists([f], ["zebra"]) == [["apple"]]


def test_model_forward_and_loss(small_dict):
    torch = pytest.importorskip("torch")
    from mystic_wordle.mapping.model import MappingNet, loss_and_metrics, to_torch
    gen = GameGenerator(small_dict, sorted(small_dict.targets))
    X, y = gen.batch(np.random.default_rng(0), 8)
    model = MappingNet(d=32, layers=1, heads=2)
    b = to_torch(X)
    logits = model(b)
    assert logits.shape == (8, A, A)
    loss, m = loss_and_metrics(logits, torch.as_tensor(y), b["active"].bool())
    loss.backward()
    assert np.isfinite(m["nll"]) and m["letters"] == int(X["active"].sum())


def test_model_is_equivariant_over_typed_letters(small_dict):
    """Relabeling typed letters (a new cipher on the same plaintext game) permutes the output rows."""
    torch = pytest.importorskip("torch")
    from mystic_wordle.mapping.model import MappingNet, to_torch
    gen = GameGenerator(small_dict, sorted(small_dict.targets))
    X, _ = gen.batch(np.random.default_rng(1), 2)
    perm = np.random.default_rng(2).permutation(A)  # typed letter x -> perm[x]
    Y = {k: v.copy() for k, v in X.items()}
    L = X["letters"]
    Y["letters"] = np.where(L < A, perm[np.minimum(L, A - 1)], L).astype(L.dtype)
    Y["active"] = np.zeros_like(X["active"])
    Y["active"][:, perm] = X["active"]
    torch.manual_seed(0)
    model = MappingNet(d=32, layers=2, heads=2).eval()
    with torch.no_grad():
        a, b = model(to_torch(X)), model(to_torch(Y))
    assert torch.allclose(a, b[:, perm], atol=1e-4)


def test_meanfield_respects_fixed_letters_and_normalizes(small_dict):
    pytest.importorskip("torch")
    from mystic_wordle.mapping.meanfield import Lexicon, infer
    gen = GameGenerator(small_dict, sorted(small_dict.targets))
    rng = np.random.default_rng(5)
    obs, cipher, _ = gen.sample(rng)
    y = decoder_labels(cipher)
    act = sorted({ord(ch) - 97 for g, _ in obs["history"] for ch in g})
    fixed = {act[0]: int(y[act[0]])}
    q, active = infer(obs, Lexicon(sorted(small_dict.targets)), iters=2, fixed=fixed)
    assert active == act
    assert np.allclose(q.sum(1), 1.0, atol=1e-5)
    assert q[act[0], y[act[0]]] == pytest.approx(1.0)
    others = [x for x in act if x != act[0]]
    assert np.allclose(q[others, y[act[0]]], 0.0)
