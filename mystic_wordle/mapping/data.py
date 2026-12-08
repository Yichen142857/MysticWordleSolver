"""Features and training data for the letter-mapping model.

The cipher applies to targets only, so the feedback of a guess is
score(guess, c(target)) = score(d(guess), target) with the decoder d = c^-1.
The model reads an observation history and predicts d(x) for every letter x
typed in some guess (the "active" letters). Labels are free: in generated games
the cipher is known.

`encode_obs` turns an environment observation into fixed-size arrays; it is the
only feature code, used both for generated games and for replayed real games, so
training and evaluation see identical features.

`GameGenerator` makes training games without running a solver: targets from the
train pool, a random cipher, and a guess sequence of probes followed by commit
attempts (true targets and wrong words of a target's length), scored exactly as
the environment scores them. Probes come from v7 guess lists of train-pool games
(`guess_lists`, the realistic source) or from a synthetic probe policy that,
like v7's openers, prefers long words with many new letters.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..cipher import ALPHABET, CipherSampler
from ..dictionary import TargetSampler
from ..scoring import score

KMAX = 24    # guesses (budget N + 16 <= 24)
NMAX = 8     # targets
LMAX = 10    # letters per word
A = 26
PAD = 26
TLENS = (5, 6, 7, 8, 9, 10)

ARRAYS = ("letters", "glen", "fb", "fbm", "solved_by", "kmask", "tlen", "tmask", "active", "ctx")


def encode_obs(obs: dict) -> dict:
    """Observation -> feature arrays (no batch dimension).

    letters (KMAX, LMAX) int8: typed letters of each guess, PAD after the word / after the last guess.
    glen (KMAX,) int8. fb (KMAX, NMAX, 2) int8: green, yellow. fbm (KMAX, NMAX) bool: feedback present
    (target exists and was not solved by an earlier guess). solved_by (KMAX, NMAX) bool: guess k solved
    target u. kmask (KMAX,), tlen (NMAX,) int8, tmask (NMAX,), active (26,) bool: letter typed in some
    guess. ctx (2,) float32: guesses so far / KMAX, targets / NMAX.
    """
    hist = obs["history"]
    if len(hist) > KMAX:
        raise ValueError(f"history longer than {KMAX}")
    n = obs["n"]
    out = {
        "letters": np.full((KMAX, LMAX), PAD, dtype=np.int8),
        "glen": np.zeros(KMAX, dtype=np.int8),
        "fb": np.zeros((KMAX, NMAX, 2), dtype=np.int8),
        "fbm": np.zeros((KMAX, NMAX), dtype=bool),
        "solved_by": np.zeros((KMAX, NMAX), dtype=bool),
        "kmask": np.zeros(KMAX, dtype=bool),
        "tlen": np.zeros(NMAX, dtype=np.int8),
        "tmask": np.zeros(NMAX, dtype=bool),
        "active": np.zeros(A, dtype=bool),
        "ctx": np.array([len(hist) / KMAX, n / NMAX], dtype=np.float32),
    }
    out["tlen"][:n] = obs["target_lengths"]
    out["tmask"][:n] = True
    K = len(hist)
    for k, (guess, feedback) in enumerate(hist):
        idx = np.frombuffer(guess.encode(), dtype=np.uint8) - 97
        out["letters"][k, :len(guess)] = idx
        out["glen"][k] = len(guess)
        out["kmask"][k] = True
        out["active"][idx] = True
        for u, f in enumerate(feedback):
            if f is None:
                continue
            out["fb"][k, u] = (f.green, f.yellow)
            out["fbm"][k, u] = True
            # The solving guess is the last one that scored target u.
            later = hist[k + 1][1][u] if k + 1 < K else None
            if later is None and (k + 1 < K or obs["solved"][u]):
                out["solved_by"][k, u] = True
    return out


def decoder_labels(cipher) -> np.ndarray:
    """(26,) int64: plaintext letter index of each typed (cipher) letter, d = c^-1."""
    m = np.frombuffer(cipher.mapping.encode(), dtype=np.uint8) - 97  # m[i] = cipher letter of plaintext i
    return np.argsort(m).astype(np.int64)


def stack(items: list[dict]) -> dict:
    return {k: np.stack([it[k] for it in items]) for k in items[0]}


def load_guess_lists(paths, train_pool) -> list[list[str]]:
    """Guess lists from results files, refusing any game whose targets are not all in the train pool
    (val or test guess lists contain their targets: training on them would leak)."""
    pool = set(train_pool)
    lists = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r or "guess_list" not in r:
                continue
            if "targets" in r and not set(r["targets"]) <= pool:
                raise ValueError(f"{path}: game n={r.get('n')} g={r.get('game')} has targets outside the "
                                 "train pool; use only runs played with --split train")
            lists.append(list(r["guess_list"]))
    return lists


class GameGenerator:
    """Random training games with a known cipher (see module doc)."""

    def __init__(self, dictionary, train_pool, guess_lists=None, p_real=0.7, budget_extra=16, p_right=(0.3, 0.9)):
        self.sampler = TargetSampler(train_pool)
        self.pool_by_len: dict[int, list[str]] = {}
        for w in sorted(train_pool):
            self.pool_by_len.setdefault(len(w), []).append(w)
        self.guess_by_len: dict[int, np.ndarray] = {}
        for w in sorted(dictionary.guesses):
            self.guess_by_len.setdefault(len(w), []).append(w)
        self.guess_by_len = {L: np.array(ws) for L, ws in self.guess_by_len.items()}
        self.valid = dictionary.guesses
        self.guess_lists = [gl for gl in (guess_lists or []) if gl]
        self.p_real = p_real if self.guess_lists else 0.0
        self.budget_extra = budget_extra
        self.p_right = p_right  # range of the chance that a commit attempt is a true target
        self.ciphers = CipherSampler("random")

    def synthetic_probes(self, rng, count) -> list[str]:
        """Long words with many letters not yet used (v7-like openers), with noise."""
        out, used = [], set()
        lens = [L for L in (7, 8, 9, 10) if L in self.guess_by_len]
        for _ in range(count):
            L = int(rng.choice(lens)) if rng.random() < 0.85 else int(rng.choice(sorted(self.guess_by_len)))
            cand = rng.choice(self.guess_by_len[L], size=min(40, len(self.guess_by_len[L])), replace=False)
            best, best_s = None, -1.0
            for w in cand:
                if w in out:
                    continue
                s = len(set(w) - used) + 0.5 * len(set(w)) + rng.random()
                if s > best_s:
                    best, best_s = str(w), s
            out.append(best)
            used |= set(best)
        return out

    def sample(self, rng) -> tuple[dict, object, tuple]:
        """-> (observation, cipher, targets) of a game cut at a random turn."""
        n = int(rng.integers(4, NMAX + 1))
        targets = self.sampler.sample(n, rng)
        cipher = self.ciphers.sample(rng)
        budget = min(n + self.budget_extra, KMAX)
        n_guesses = int(rng.integers(1, budget + 1))
        if rng.random() < self.p_real:
            probes = [w for w in self.guess_lists[int(rng.integers(len(self.guess_lists)))] if w in self.valid]
        else:
            probes = self.synthetic_probes(rng, n_guesses)
        n_probe = int(rng.integers(1, min(len(probes), n_guesses) + 1)) if probes else 0
        guesses = [w for w in probes[:n_probe] if w not in targets]
        p_right = rng.uniform(*self.p_right)
        ciphered = [cipher.encode(t) for t in targets]
        solved = [False] * n
        history = []

        def play(g):
            fb = []
            for u in range(n):
                if solved[u]:
                    fb.append(None)
                    continue
                fb.append(score(g, ciphered[u]))
                if g == targets[u]:
                    solved[u] = True
            history.append((g, tuple(fb)))

        seen = set()
        for g in guesses:
            if g not in seen:
                seen.add(g)
                play(g)
        while len(history) < n_guesses and not all(solved):
            open_ = [u for u in range(n) if not solved[u]]
            u = open_[int(rng.integers(len(open_)))]
            if rng.random() < p_right:
                g = targets[u]
            else:
                words = self.pool_by_len[len(targets[u])]
                g = words[int(rng.integers(len(words)))]
                if g in targets or g in seen:
                    continue
            if g in seen:
                continue
            seen.add(g)
            play(g)
        obs = {"n": n, "target_lengths": tuple(len(t) for t in targets), "budget_total": budget,
               "budget_left": budget - len(history), "solved": tuple(solved), "history": tuple(history)}
        return obs, cipher, targets

    def batch(self, rng, size) -> tuple[dict, np.ndarray]:
        feats, labels = [], []
        for _ in range(size):
            obs, cipher, _ = self.sample(rng)
            feats.append(encode_obs(obs))
            labels.append(decoder_labels(cipher))
        return stack(feats), np.stack(labels)


def assign(prob: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Greedy one-to-one decoder from per-letter probabilities (26 typed x 26 plaintext):
    active letters first, by decreasing confidence; the rest fill the remaining letters."""
    p = prob.astype(float).copy()
    d = np.full(A, -1, dtype=np.int64)
    free_x, free_y = set(range(A)), set(range(A))
    rows = [x for x in range(A) if active[x]]
    while rows:
        sub = p[np.ix_(rows, sorted(free_y))]
        r, c = np.unravel_index(np.argmax(sub), sub.shape)
        x, y = rows[r], sorted(free_y)[c]
        d[x] = y
        rows.remove(x)
        free_x.discard(x)
        free_y.discard(y)
    for x, y in zip(sorted(free_x), sorted(free_y)):
        d[x] = y
    return d


def decoder_to_cipher_string(d: np.ndarray) -> str:
    """Decoder (typed -> plaintext) -> Cipher mapping string (plaintext i -> typed letter)."""
    m = np.empty(A, dtype=np.int64)
    m[d] = np.arange(A)
    return "".join(ALPHABET[i] for i in m)
