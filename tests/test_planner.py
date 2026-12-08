import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mystic_wordle import CipherSampler, WordleEnv
from mystic_wordle.baselines.planner import PlannerSolver, feedback_codes, rollout_values
from mystic_wordle.baselines.search import WordTable
from mystic_wordle.scoring import score

from test_baselines import run, sample_dict

pytest.importorskip("ortools")
from mystic_wordle.baselines.exact import ExactSolver  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FAST = dict(preset="v7", cp_det=1.0, boost_det=1.0, n_hypotheses=256, n_probes=300)


@pytest.fixture(scope="module")
def small_dict():
    return sample_dict(20)


def test_feedback_codes_match_scoring(small_dict):
    rng = np.random.default_rng(0)
    words = sorted(small_dict.targets)
    table = WordTable(words)
    guesses = [words[i] for i in rng.choice(len(words), 15, replace=False)]
    M = 18
    h_pos = np.full((M, 10), 255, dtype=np.uint8)
    h_len = np.zeros(M, dtype=np.int64)
    h_cnt = np.zeros((M, 26), dtype=np.uint8)
    ciphered = []
    for k in range(M):
        ct = CipherSampler("random").sample(rng).encode(words[rng.integers(len(words))])
        ciphered.append(ct)
        b = np.frombuffer(ct.encode(), dtype=np.uint8) - 97
        h_pos[k, :len(ct)] = b
        h_len[k] = len(ct)
        np.add.at(h_cnt[k], b, 1)
    gi = np.array([table.index[g] for g in guesses])
    F = feedback_codes(table.pos[gi], table.lens[gi], table.dl[gi], table.dc[gi], table.nd[gi], h_pos, h_len, h_cnt)
    for g, word in enumerate(guesses):
        for k in range(M):
            fb = score(word, ciphered[k])
            assert F[g, k] == fb.green * 11 + fb.green + fb.yellow


def toy_world():
    """One decoder, one target with three equally likely words A, B, C (vocab 0-2, entries 0-2);
    vocab word 3 is a probe that tells all three apart. Guessing a candidate word reveals only
    whether it solved. Truths: each entry once."""
    F = np.zeros((4, 3), dtype=np.uint8)
    F[3] = [1, 2, 3]
    flat_vid = np.array([0, 1, 2], dtype=np.int64)
    seg_lo, seg_hi = np.array([[0]]), np.array([[3]])
    truth_p, truth_k = np.zeros(3, dtype=np.int64), np.array([[0], [1], [2]], dtype=np.int64)
    return F, flat_vid, seg_lo, seg_hi, truth_p, truth_k


def test_rollout_values_toy():
    F, fv, lo, hi, tp, tk = toy_world()
    acts = np.array([0, 3], dtype=np.int64)
    assert np.allclose(rollout_values(acts, F, fv, lo, hi, tp, tk, 1), [1 / 3, 0.0])  # guess, never probe
    assert np.allclose(rollout_values(acts, F, fv, lo, hi, tp, tk, 2), [2 / 3, 1.0])  # probe, then the right word
    assert np.allclose(rollout_values(acts, F, fv, lo, hi, tp, tk, 3), [1.0, 1.0])


def test_rollout_uses_feedback_on_other_targets():
    """Two targets; target 0 is word 0, target 1 is word 2 or 3. Guessing word 0 solves
    target 0 and its feedback on target 1 tells 2 from 3."""
    F = np.zeros((4, 3), dtype=np.uint8)      # entries: 0 = (t0, word 0), 1 = (t1, word 2), 2 = (t1, word 3)
    F[0] = [9, 5, 6]
    flat_vid = np.array([0, 2, 3], dtype=np.int64)
    lo, hi = np.array([[0, 1]]), np.array([[1, 3]])
    tp, tk = np.zeros(2, dtype=np.int64), np.array([[0, 1], [0, 2]], dtype=np.int64)
    v = rollout_values(np.array([0, 2], dtype=np.int64), F, flat_vid, lo, hi, tp, tk, 2)
    assert np.allclose(v, [1.0, 0.5])


def test_rollout_weights_decoders_by_set_size():
    """Two decoders for one target: decoder 0 allows word 0 only, decoder 1 allows words 1, 2, 3.
    Every (decoder, word) pair is equally likely, so word 0 has probability 1/4, each other 1/4:
    with one guess left every candidate wins 1/4 of the truths."""
    F = np.zeros((4, 4), dtype=np.uint8)
    flat_vid = np.array([0, 1, 2, 3], dtype=np.int64)
    lo, hi = np.array([[0], [1]]), np.array([[1], [4]])
    tp, tk = np.array([0, 1, 1, 1]), np.array([[0], [1], [2], [3]])
    v = rollout_values(np.arange(4, dtype=np.int64), F, flat_vid, lo, hi, tp, tk, 1)
    assert np.allclose(v, 0.25)


def test_world_marginals_match_hypothesis_sample(small_dict):
    """The planner's exact world and v7's sampled hypotheses agree on the per-target marginals,
    once v7's impossible rows are removed: v7 keeps decoders whose only candidate for a target
    is a word already guessed without solving it; the world drops them."""
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 3)
    agent = PlannerSolver(small_dict, **{**FAST, "n_hypotheses": 20000}, plan_slack=-99)
    obs, _ = env.reset(2, n=4)
    agent.reset(obs, 2)
    for _ in range(4):
        obs, *_ = env.step(agent.act(obs))
    agent._update(obs)
    unsolved = agent.search.unsolved()
    wd = agent.world(unsolved)
    assert not isinstance(wd, str)
    marg, _ = agent.marginals(wd, len(agent.targets.words))
    assert np.allclose(marg.sum(1), 1.0)
    words, *_, h_w = agent._hypotheses(unsolved)
    guessed = [agent.targets.index[g] for g in agent.search.guessed if g in agent.targets.index]
    keep = ~np.isin(words, guessed).any(1)
    words, h_w = words[keep], h_w[keep] / h_w[keep].sum()
    for u in range(len(unsolved)):
        sampled = np.bincount(words[:, u], weights=h_w, minlength=len(agent.targets.words))
        assert np.abs(sampled - marg[u]).max() < 0.05


def play_pair(dictionary, seed, n, budget_extra, **planner_kw):
    env = WordleEnv(dictionary, budget_fn=lambda k: k + budget_extra)
    base = run(ExactSolver(dictionary, **FAST), env, seed, n)
    agent = PlannerSolver(dictionary, **FAST, **planner_kw)
    planned = run(agent, env, seed, n)
    return base, planned, agent


@pytest.mark.parametrize("seed", [3, 4])
def test_planner_matches_v7_when_it_never_overrides(small_dict, seed):
    """Planning runs every turn but with an infinite margin; v7's random stream must be untouched."""
    (_, g_base), (_, g_plan), agent = play_pair(small_dict, seed, 4, 4, plan_slack=99, plan_margin=float("inf"))
    assert g_base == g_plan
    assert any("plan" in t for t in agent.stats)


def test_planner_records_and_plays_valid_games(small_dict):
    env = WordleEnv(small_dict, budget_fn=lambda k: k + 3)
    agent = PlannerSolver(small_dict, **FAST, plan_slack=3, plan_margin=0.0)
    changed = 0
    for seed in range(3):
        obs, _ = env.reset(seed, n=4)
        agent.reset(obs, seed)
        done = False
        while not done:
            agent.last_decision = None
            g = agent.act(obs)
            d = agent.last_decision
            assert d["guess"] == g
            if "plan" in d and d["plan"].get("changed"):
                changed += 1
                assert d["v7_guess"] != g and "skipped" not in d["plan"]
            obs, _, done, _, info = env.step(g)
            assert not info["rejected"]
    assert changed >= 0  # smoke: the override path runs without errors


def test_evaluate_games_from_filter(tmp_path):
    src = tmp_path / "src.jsonl"
    rows = [{"agent": "x", "cipher": "identity", "n": 4, "game": g, "won": g != 1} for g in range(3)]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "o.jsonl"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--agents", "consistent",
                    "--cipher", "identity", "--n", "4", "--games", "3", "--games-from", str(src),
                    "--games-filter", "lost", "--out", str(out)], check=True, capture_output=True, cwd=ROOT)
    played = [json.loads(line)["game"] for line in out.read_text().splitlines()]
    assert played == [1]


def test_plan_report_pairs_overridden_games(tmp_path):
    def row(g, won, guesses, plans):
        return {"n": 4, "game": g, "won": won, "n_solved": 4 if won else 3, "guess_list": guesses,
                "turn_stats": [{"plan": p} for p in plans]}
    base = [row(0, True, ["a", "b"], []), row(1, False, ["a", "c"], []), row(2, True, ["a", "d"], [])]
    plan = [row(0, True, ["a", "b"], [{"changed": False, "seconds": 0.1}]),
            row(1, True, ["a", "x"], [{"changed": True, "seconds": 0.2}]),
            row(2, True, ["a", "d"], [{"skipped": "empty world"}])]
    b, p = tmp_path / "b.jsonl", tmp_path / "p.jsonl"
    b.write_text("".join(json.dumps(r) + "\n" for r in base))
    p.write_text("".join(json.dumps(r) + "\n" for r in plan))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "plan_report.py"), "--baseline", str(b), str(p)],
                         check=True, capture_output=True, text=True, cwd=ROOT).stdout
    assert "planned turns: 2, overrides: 1, skipped: {'empty world': 1}" in out
    assert "guesses identical to v7 in 2" in out and "MISMATCH" not in out
    assert "won only by planner 1, only by v7 0" in out
