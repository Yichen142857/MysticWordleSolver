import numpy as np
import pytest

from mystic_wordle import Cipher, WordleEnv
from mystic_wordle.baselines import kernels as K
from mystic_wordle.baselines.exact import ExactSolver, GameModel, alternative_exists
from mystic_wordle.baselines.search import CipherSearch, WordTable

from test_baselines import run, sample_dict

pytest.importorskip("ortools")


@pytest.fixture(scope="module")
def tiny_dict():
    return sample_dict(6, seed=1)


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(20)


def game_state(dictionary, seed, n, n_guesses):
    env = WordleEnv(dictionary)
    obs, _ = env.reset(seed, n=n)
    rng = np.random.default_rng(seed)
    words = sorted(dictionary.guesses)
    for _ in range(n_guesses):
        obs, *_ = env.step(words[rng.integers(len(words))])
    table = WordTable(sorted(dictionary.targets, key=lambda w: (len(w), w)))
    s = CipherSearch(table, obs, 1, np.random.default_rng(seed))
    s.sync(obs)
    return env, obs, table, s


def add_particle(s, d, words):
    s.D = np.vstack([s.D, d[None]])
    s.T = np.vstack([s.T, words[None]])
    s.v = np.vstack([s.v, np.zeros((1, s.N), np.int64)])
    s.nz = np.vstack([s.nz, np.zeros((1, s.N), np.int64)])
    s.logpi = np.append(s.logpi, 0.0)
    s.logw = np.append(s.logw, 0.0)
    s._refresh(len(s.D) - 1)
    return len(s.D) - 1


@pytest.mark.parametrize("seed", range(3))
def test_model_solutions_pass_the_kernel_check(small_dict, seed):
    env, obs, table, s = game_state(small_dict, seed, n=4, n_guesses=6)
    model = GameModel(s, obs["history"])
    status, d, words = model.solve(30, seed)
    assert status == "found"  # the true assignment always exists
    assert K._tuple_violation(d, words, *s._args()[:-2]) == 0


def test_coverage_cuts_enumerate_a_complete_support(tiny_dict):
    """Solve-and-cut until infeasible; the particles must then cover the true tuple
    and every tuple consistent under the true decoder."""
    env, obs, table, s = game_state(tiny_dict, 2, n=4, n_guesses=8)
    s.D, s.T = s.D[:0], s.T[:0]
    s.v, s.nz, s.logpi, s.logw = s.v[:0], s.nz[:0], s.logpi[:0], s.logw[:0]
    model = GameModel(s, obs["history"])
    for _ in range(200):
        status, d, words = model.solve(30, 0)
        if status == "infeasible":
            break
        assert status == "found"
        model.cut(add_particle(s, d, words))
    assert status == "infeasible"
    truth = [table.index[t] for t in env.state.targets]
    covered = lambda tup: any(all(tup[i] in s.candidates(p, i) for i in range(s.N)) for p in range(len(s.D)))
    assert covered(truth)
    true_d = (np.frombuffer(env.state.cipher.inverse().mapping.encode(), dtype=np.uint8) - 97).astype(np.int64)
    sets = [K.best_words(true_d, *s._args(), i, 0) for i in range(s.N)]
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert covered([int(rng.choice(x)) for x in sets])


def test_alternative_exists_early_and_not_after_full_information(tiny_dict):
    env, obs, table, s = game_state(tiny_dict, 3, n=4, n_guesses=1)
    assert alternative_exists(table, obs, env.state.targets, 30) is True
    # Every target solved: nothing else can fit.
    env2 = WordleEnv(tiny_dict)
    obs2, _ = env2.reset(3, n=4)
    for t in env2.state.targets:
        obs2, *_ = env2.step(t)
    assert alternative_exists(table, obs2, env2.state.targets, 30) is False


def test_exact_solver_particles_are_always_consistent(small_dict):
    env = WordleEnv(small_dict)
    agent = ExactSolver(small_dict, cp_seconds=3)
    obs, _ = env.reset(4, n=4)
    agent.reset(obs, 4)
    for _ in range(6):
        obs, _, done, *_ = env.step(agent.act(obs))
        if done:
            break
        agent._update(obs)
        s = agent.search
        if s.consistent().any():
            assert s.consistent().all()


def test_exact_solver_wins_tiny_cipher_games(tiny_dict):
    env = WordleEnv(tiny_dict)
    agent = ExactSolver(tiny_dict, cp_seconds=3)
    assert sum(run(agent, env, seed, 4)[0] for seed in range(4)) >= 3


def test_exact_solver_known_cipher(tiny_dict):
    env = WordleEnv(tiny_dict)
    agent = ExactSolver(tiny_dict, known_cipher=Cipher.identity())
    assert run(agent, env, 0, 6, cipher=Cipher.identity())[0]


def test_solver_exception_retries_without_hints(small_dict, monkeypatch):
    env, obs, table, s = game_state(small_dict, 0, n=4, n_guesses=5)
    model = GameModel(s, obs["history"])
    real = GameModel._run
    calls = []

    def flaky(self, seconds, seed, workers=None, det=None):
        calls.append(seed)
        if len(calls) == 1:
            raise IndexError("absl::btree_map::at")
        return real(self, seconds, seed, workers, det)

    monkeypatch.setattr(GameModel, "_run", flaky)
    status, d, words = model.solve(30, 0)
    assert status == "found" and len(calls) == 2
    assert model.errors and "IndexError" in model.errors[0]


def test_exact_solver_survives_a_broken_cp_sat(tiny_dict, monkeypatch):
    def broken(self, seconds, seed, workers=None, det=None):
        raise IndexError("absl::btree_map::at")

    monkeypatch.setattr(GameModel, "_run", broken)
    env = WordleEnv(tiny_dict)
    agent = ExactSolver(tiny_dict, cp_seconds=1)
    won, guesses = run(agent, env, 0, 4)  # must finish the game, whatever the result
    assert len(guesses) >= 4
    assert any("solver_errors" in t for t in agent.stats)


def test_decision_records_match_the_guess(tiny_dict):
    env = WordleEnv(tiny_dict)
    agent = ExactSolver(tiny_dict, cp_seconds=2)
    obs, _ = env.reset(1, n=4)
    agent.reset(obs, 1)
    done = False
    while not done:
        agent.last_decision = None
        g = agent.act(obs)
        dec = agent.last_decision
        assert dec["guess"] == g and dec["mode"] in ("probe", "commit", "forced")
        unsolved = [str(i) for i, ok in enumerate(obs["solved"]) if not ok]
        assert sorted(dec["marginals"]) == sorted(unsolved)
        for top in dec["marginals"].values():
            assert all(0 <= p <= 1.0001 for _, p in top)
        obs, _, done, *_ = env.step(g)


def test_evaluate_records_decisions(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    out = tmp_path / "r.jsonl"
    subprocess.run([sys.executable, str(root / "scripts" / "evaluate.py"), "--agents", "consistent",
                    "--cipher", "identity", "--n", "4", "--games", "1", "--record-decisions",
                    "--out", str(out)], check=True, capture_output=True, cwd=root)
    row = json.loads(out.read_text().splitlines()[0])
    assert row["budget"] == 4 + 16
    assert len(row["decisions"]) == len(row["guess_list"])
    assert all(d["guess"] == g for d, g in zip(row["decisions"], row["guess_list"]))


def test_strict_support_needs_min_support_particles(tiny_dict):
    """A pool holding one consistent decoder is not enough to commit early."""
    env = WordleEnv(tiny_dict)
    obs, _ = env.reset(0, n=4)
    for strict, expect in ((False, True), (True, False)):
        agent = ExactSolver(tiny_dict, cp_seconds=1, strict_support=strict)
        agent.reset(obs, 0)
        agent._keep([0])  # one particle in the pool
        agent.search.v[:] = 0  # make it consistent
        agent.complete = False
        assert agent._well_supported() is expect


def test_boost_gives_cp_sat_more_time_and_workers(tiny_dict, monkeypatch):
    """On a turn that starts with no consistent particle, CP-SAT gets boost_seconds
    extra and boost_workers workers. The situation is created directly (scrambled
    particles, no repair) rather than waited for, so the test does not depend on
    how much CP-SAT finishes within its time limit."""
    seen = []
    real = GameModel._run

    def spy(self, seconds, seed, workers=None, det=None):
        seen.append((seconds, workers))
        return real(self, seconds, seed, workers, det)

    monkeypatch.setattr(GameModel, "_run", spy)
    env = WordleEnv(tiny_dict)
    agent = ExactSolver(tiny_dict, cp_seconds=1, boost_seconds=2, boost_workers=2, repair_moves=0)
    obs, _ = env.reset(0, n=4)
    agent.reset(obs, 0)
    for _ in range(4):
        obs, _, done, *_ = env.step(agent.act(obs))
        assert not done
    s = agent.search
    rng = np.random.default_rng(0)
    # Scramble every particle: decoder and working words (the repair step refits a
    # decoder to its working words, so scrambling only the decoder gets undone).
    s.D = np.stack([rng.permutation(26) for _ in range(len(s.D))]).astype(np.int64)
    s.T = np.stack([[rng.integers(lo, hi) for lo, hi in zip(s.lo, s.hi)] for _ in range(len(s.D))]).astype(np.int64)
    s._refresh_all()
    assert not s.consistent().any()  # scrambled decoders do not fit 4 guesses of feedback
    # Switch off local repair for this update (with 6 words per length it can often
    # refit even random words), so the turn reliably reaches CP-SAT with no
    # consistent particle.
    monkeypatch.setattr(type(s), "move", lambda self, *a, **k: None)
    seen.clear()
    agent._update(obs)
    boosted = [sec for sec, w in seen if w == 2]
    assert boosted and boosted[0] > 1.5  # first solve of the turn: cp_seconds + boost_seconds, 2 workers


def test_presets_and_overrides(tiny_dict):
    from mystic_wordle.baselines.exact import PRESETS
    a = ExactSolver(tiny_dict, preset="v7")
    assert (a.cp_seconds, a.strict_support, a.n_hypotheses, a.n_probes, a.boost_seconds) == (
        25.0, True, 4096, 10000, 35.0)
    b = ExactSolver(tiny_dict, preset="v7", cp_det=10.0, n_probes=500)
    assert b.cp_det == 10.0 and b.n_probes == 500 and b.cp_seconds == PRESETS["v7"]["cp_seconds"]
    with pytest.raises(ValueError):
        ExactSolver(tiny_dict, preset="v99")
    with pytest.raises(ValueError):
        ExactSolver(tiny_dict, cp_det=5.0, boost_workers=2)


def test_fixed_work_budget_is_reproducible(small_dict):
    """With cp_det set, the same seed plays the same game, and no turn exceeds its budget."""
    def play():
        env = WordleEnv(small_dict)
        agent = ExactSolver(small_dict, preset="v7", cp_det=1.0, boost_det=1.0, n_hypotheses=256, n_probes=500)
        won, guesses = run(agent, env, 5, 4)
        return guesses, [t.get("cp_det") for t in agent.stats], agent.stats
    g1, d1, stats = play()
    g2, d2, _ = play()
    assert g1 == g2 and d1 == d2
    assert all(t["cp_det"] <= 2.0 + 0.1 for t in stats if "cp_det" in t)  # 1 + 1 boost, small overshoot
    assert not any(t.get("wall_capped") for t in stats)


def test_evaluate_hard_track_and_provenance(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    out = tmp_path / "h.jsonl"
    subprocess.run([sys.executable, str(root / "scripts" / "evaluate.py"), "--agents", "consistent",
                    "--cipher", "identity", "--n", "4", "--games", "1", "--track", "hard", "--label", "cons-test",
                    "--agent-kwargs", '{"consistent": {"moves_per_round": 50}}', "--out", str(out)],
                   check=True, capture_output=True, cwd=root)
    row = json.loads(out.read_text().splitlines()[0])
    assert row["budget"] == 4 + 12 and row["track"] == "hard" and row["label"] == "cons-test"
    assert row["agent_kwargs"] == {"moves_per_round": 50}
    summary = subprocess.run([sys.executable, str(root / "scripts" / "evaluate.py"), "--summarize", str(out)],
                             check=True, capture_output=True, text=True, cwd=root).stdout
    assert "| cons-test | identity | N+12 | 4 |" in summary and "Win rate by budget" in summary
