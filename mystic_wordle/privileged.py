"""Privileged probe labels and probe features for the privileged reranker (privrank).

The reranker v1 imitated v7, so it could at best tie it. privrank learns from a
label computed with the hidden truth, which only training games have:

    local posterior mass after a guess
      = sum over decoders d in {d*} + all 325 one-swap variants of d*
        of  prod_i (number of target-list words consistent with every feedback for target i under d)

d* is the true decoder (inverse cipher). Under a uniform prior on the cipher
and on words within a length, prod_i nz_i(d) is exactly the posterior weight of
the full decoder d (the same weight v7 gives its particles), so this is the
posterior mass in the neighbourhood of the truth: wrong ciphers that are one
swap away and still fit, times the candidate words left for each target.
log(mass) falls when a guess rules out plausible wrong ciphers or words, so a
lower label is a more useful guess. The expected fall is the expected
information gain in nats, under the truth's neighbourhood instead of v7's thin
particle pool (median 1 consistent decoder at turns 7-9 on the hard track).

Swaps of two letters that no guess has used change nothing, so they are
counted analytically (each has the truth's mass) instead of evaluated.

The features in `extra_features` use only the guess history, never the truth,
so the model can use them in play.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .baselines import kernels as K
from .baselines.kernels import PAD, _decode_guesses, _word_violation, njit
from .baselines.search import CipherSearch
from .scoring import score

EXTRA_DIM = 6


# -- label kernel ---------------------------------------------------------------

@njit(cache=True)
def _mass(d, g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, w_pos, w_len, w_cnt, lo, hi):
    """prod_i nz_i(d): number of consistent word tuples under decoder d (0 if any target has none)."""
    dg, ddl = _decode_guesses(d, g_pos, g_len, g_dl, g_nd, K_)
    m = 1.0
    for i in range(lo.shape[0]):
        nz = 0
        for w in range(lo[i], hi[i]):
            if _word_violation(w, dg, ddl, g_len, g_dc, g_nd, K_, fb, i, w_pos, w_len, w_cnt, 1) == 0:
                nz += 1
        if nz == 0:
            return 0.0
        m *= nz
    return m


@njit(cache=True)
def local_mass(d0, used, g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, w_pos, w_len, w_cnt, lo, hi):
    """-> (total mass of d0 and its 325 one-swap variants, mass of d0, swap variants with mass > 0).

    used[x]: typed letter x appears in some guess. Swapping two unused letters does
    not change any decoded guess, so those variants have d0's mass and are counted
    without evaluation (and count as alive)."""
    m0 = _mass(d0, g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, w_pos, w_len, w_cnt, lo, hi)
    total = m0
    alive = 0
    n_unused = 0
    for x in range(26):
        if not used[x]:
            n_unused += 1
    d = d0.copy()
    for a in range(26):
        for b in range(a + 1, 26):
            if not used[a] and not used[b]:
                continue
            d[a] = d0[b]
            d[b] = d0[a]
            m = _mass(d, g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, w_pos, w_len, w_cnt, lo, hi)
            d[a] = d0[a]
            d[b] = d0[b]
            if m > 0.0:
                total += m
                alive += 1
    pairs = n_unused * (n_unused - 1) // 2
    total += m0 * pairs
    alive += pairs
    return total, m0, alive


@njit(cache=True)
def alt_mass(D, w, g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, w_pos, w_len, w_cnt, lo, hi):
    """sum_j w[j] * prod_i nz_i(D[j]): weighted mass of a set of other decoders."""
    total = 0.0
    for j in range(D.shape[0]):
        m = _mass(D[j], g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, w_pos, w_len, w_cnt, lo, hi)
        total += w[j] * m
    return total


def true_decoder(cipher) -> np.ndarray:
    """d[typed letter] = plaintext letter, i.e. the inverse cipher as an int64 array."""
    return (np.frombuffer(cipher.inverse().mapping.encode(), dtype=np.uint8) - 97).astype(np.int64)


def _one_swap_keys(d0, active):
    """Restrictions to `active` of d0 and of its 325 one-swap variants (to drop duplicates)."""
    keys = {d0[active].tobytes()}
    d = d0.copy()
    for a in range(26):
        for b in range(a + 1, 26):
            d[a], d[b] = d0[b], d0[a]
            keys.add(d[active].tobytes())
            d[a], d[b] = d0[a], d0[b]
    return keys


def find_alternatives(solver, obs, cipher, targets, seed):
    """Consistent decoders other than the truth at this state, found the way v7 finds its pool.

    solver: an _AltFinder (an ExactSolver with a fixed CP-SAT work budget). The
    true decoder and words are added to its pool and cut from the CP-SAT model
    before the search, so every solution explains a different word tuple: a
    wrong cipher that still fits all feedback. Returns an array [M, 26] of
    decoders, without the truth and its one-swap variants (counted exactly by
    local_mass), deduplicated on the letters used so far. Empty before the first
    guess, when every decoder fits."""
    if not obs["history"]:
        return np.zeros((0, 26), dtype=np.int64)
    solver.reset(obs, seed)
    solver.set_truth(true_decoder(cipher), targets)
    solver._update(obs)
    s = solver.search
    ok = np.flatnonzero(s.consistent())
    skip = _one_swap_keys(true_decoder(cipher), s.active)
    out, seen = [], set()
    for p in ok:
        key = s.D[p][s.active].tobytes()
        if key in skip or key in seen:
            continue
        seen.add(key)
        out.append(s.D[p].copy())
    return np.array(out, dtype=np.int64).reshape(-1, 26)


def make_alt_finder(dictionary, cp_det=30.0, max_particles=64):
    """An ExactSolver that searches for consistent decoders besides the truth (see find_alternatives)."""
    from .baselines.exact import ExactSolver

    class _AltFinder(ExactSolver):
        def set_truth(self, d0, targets):
            t = self.targets
            self._truth = (d0, np.array([t.append(w) for w in targets], dtype=np.int64))

        def _before_search(self, model, obs):
            d0, words = self._truth
            s = self.search
            p = self._add(d0.copy(), words.copy())
            if not s.consistent()[p]:
                raise AssertionError("the truth must be consistent with its own feedback")
            model.cut(p)

    return _AltFinder(dictionary, preset="v7", cp_det=cp_det, boost_det=0.0, max_particles=max_particles)


class ProbeLabeler:
    """Labels for candidate guesses at one game state, using the hidden truth.

    table: the solver's target WordTable (WordTable(dictionary.targets)); solved
           targets outside it are appended, as the solver does.
    obs:   the observation at the state (before the candidate guess).
    cipher, targets: the game's hidden truth.
    alts:  other consistent decoders at this state ([M, 26], from find_alternatives).
           Their images of letters no guess has used yet are arbitrary, so each is
           counted with `n_fill` random completions of those letters, weight 1/n_fill.

    label = log( mass of the truth and its one-swap variants + mass of the alternatives )
    after the candidate's true feedback (lower = more useful guess).
    """

    def __init__(self, table, obs, cipher, targets, alts=None, n_fill=4, seed=0):
        self.table = table
        self.cipher = cipher
        self.targets = list(targets)
        self.ciphered = [cipher.encode(t) for t in self.targets]
        s = CipherSearch(table, obs, 1, np.random.default_rng(0), known_cipher=cipher)
        s.sync(obs)
        self.s = s
        self.d0 = true_decoder(cipher)
        self.solved = list(obs["solved"])
        if obs["budget_left"] < 1:
            raise ValueError("no guess left at this state")
        rng = np.random.default_rng(seed)
        alts = np.zeros((0, 26), dtype=np.int64) if alts is None else np.asarray(alts, dtype=np.int64)
        free = np.setdiff1d(np.arange(26), s.active)
        rows = []
        for d in alts:
            for _ in range(n_fill):
                e = d.copy()
                e[free] = d[free][rng.permutation(free.size)]
                rows.append(e)
        self.alt_D = np.array(rows, dtype=np.int64).reshape(-1, 26)
        self.alt_w = np.full(len(self.alt_D), 1.0 / max(n_fill, 1))
        self.n_alts = len(alts)

    def _run(self, K_, g_pos, g_len, g_dl, g_dc, g_nd, fb, lo, hi):
        t = self.table
        used = np.zeros(26, dtype=np.bool_)
        rows = g_pos[:K_]
        used[np.unique(rows[rows != PAD])] = True
        args = (g_pos, g_len, g_dl, g_dc, g_nd, K_, fb, t.pos, t.lens, t.cnt, lo, hi)
        total, m0, alive = local_mass(self.d0, used, *args)
        if m0 < 1.0:
            raise AssertionError("the true decoder must be consistent with its own feedback")
        far = alt_mass(self.alt_D, self.alt_w, *args) if len(self.alt_D) else 0.0
        return float(np.log(total + far)), float(np.log(m0)), int(alive), float(np.log1p(far))

    def state(self):
        """(label, log mass of the truth, alive swap variants, log(1 + alternatives' mass)) before a new guess."""
        s = self.s
        return self._run(s.K, s.g_pos, s.g_len, s.g_dl, s.g_dc, s.g_nd, s.fb, s.lo, s.hi)

    def label(self, word: str):
        """(label, log mass of the truth, alive swap variants, log(1 + alternatives' mass), solves) after `word`."""
        s = self.s
        k = s.K
        g_pos, g_len, g_dl, g_dc, g_nd = s.g_pos.copy(), s.g_len.copy(), s.g_dl.copy(), s.g_dc.copy(), s.g_nd.copy()
        fb, lo, hi = s.fb.copy(), s.lo.copy(), s.hi.copy()
        g_pos[k], g_len[k], g_dl[k], g_dc[k], g_nd[k] = K.guess_rows(word)
        solves = 0
        for i, (t, ct) in enumerate(zip(self.targets, self.ciphered)):
            if self.solved[i]:
                continue  # solved targets get no feedback (fb stays -1), as in the env
            f = score(word, ct)
            fb[k, i, 0], fb[k, i, 1] = f.green, f.yellow
            if word == t:
                idx = self.table.append(word)
                lo[i], hi[i] = idx, idx + 1
                solves += 1
        return (*self._run(k + 1, g_pos, g_len, g_dl, g_dc, g_nd, fb, lo, hi), solves)


# -- features usable in play (no truth) ----------------------------------------------

def _signatures(history):
    """Typed letter -> class id of its signature (positions it occupies in every past guess)."""
    sig = {}
    for x in "abcdefghijklmnopqrstuvwxyz":
        sig[x] = tuple(tuple(i for i, c in enumerate(g) if c == x) for g in history)
    ids = {}
    return {x: ids.setdefault(s, len(ids)) for x, s in sig.items()}


def _ambiguous(class_of):
    """Letters that share their signature class with another letter (feedback cannot tell them apart)."""
    size = Counter(class_of.values())
    return sum(1 for x in class_of if size[class_of[x]] > 1)


def ambiguous_letters(history) -> int:
    return _ambiguous(_signatures(history))


def extra_features(cands, history) -> np.ndarray:
    """[len(cands), EXTRA_DIM] float32 features of each candidate given the past guesses (typed words).

    0: letters newly separated (ambiguous letters before - after) / 26
    1: ambiguous letters after the guess / 26
    2: distinct letters never used in a past guess / 10
    3: (letter, position) pairs never tested before / 10
    4: distinct letters / length (repeated letters probe less)
    5: letters of the guess that are currently ambiguous / 10
    Two typed letters with the same signature can be swapped in any decoder
    without changing any feedback, so splitting such classes is necessary for
    decoding (not sufficient). The cipher is a uniform permutation, so typed
    letters carry no identity; only this structure matters."""
    history = list(history)
    cls = _signatures(history)
    size = Counter(cls.values())
    amb0 = sum(1 for x in cls if size[cls[x]] > 1)
    used = set("".join(history))
    seen_pos = {(c, i) for g in history for i, c in enumerate(g)}
    out = np.zeros((len(cands), EXTRA_DIM), dtype=np.float32)
    for r, c in enumerate(cands):
        w = c[0]
        groups = defaultdict(int)
        for x in "abcdefghijklmnopqrstuvwxyz":
            groups[(cls[x], tuple(i for i, ch in enumerate(w) if ch == x))] += 1
        amb1 = sum(v for v in groups.values() if v > 1)
        letters = set(w)
        out[r, 0] = (amb0 - amb1) / 26
        out[r, 1] = amb1 / 26
        out[r, 2] = len(letters - used) / 10
        out[r, 3] = sum((ch, i) not in seen_pos for i, ch in enumerate(w)) / 10
        out[r, 4] = len(letters) / len(w)
        out[r, 5] = sum(size[cls[x]] > 1 for x in letters) / 10
    return out


def featurize_priv(cands, ctx, history, kappa: float = 3.0) -> np.ndarray:
    """The reranker's features (rerank.featurize) plus `extra_features`."""
    from .rerank import featurize

    return np.concatenate([featurize(cands, ctx, kappa=kappa), extra_features(cands, history)], axis=1)


# -- v3: features from v7's own decoder pool (play-time, no truth) ------------------------

POOL_DIM = 6
_LN26, _LN64 = float(np.log(26)), float(np.log(64))


def pool_features(search, cands) -> np.ndarray:
    """[len(cands), POOL_DIM] features of each candidate under v7's current decoder pool.

    The pool is v7's consistent particles, weighted as v7 weights them (all particles,
    unweighted fallback, when none is consistent). Recorded on every privrank turn
    (decision["poolfeat"]) and used by v3 checkpoints.
    0: mean over the guess's distinct letters of the entropy of that letter's decoding / ln 26
    1: max of those entropies / ln 26
    2: entropy of the decoded guess across the pool / ln 64 (how much the guess tests the
       pool's disagreement about the cipher)
    3: (distinct decodings of the guess - 1) / 63
    4: no particle is consistent (the pool is v7's inconsistent fallback)
    5: mean decoding entropy over the letters used so far / ln 26 (state level)"""
    s = search
    ok = s.consistent()
    pool = np.flatnonzero(ok) if ok.any() else np.arange(len(s.D))
    w = s.weights()[pool] if ok.any() else np.ones(len(pool))
    w = w / w.sum()
    D = s.D[pool]  # [P, 26]: typed letter -> plaintext letter
    ent = np.zeros(26)
    for x in range(26):
        m = np.bincount(D[:, x], weights=w, minlength=26)
        m = m[m > 0]
        ent[x] = float(-(m * np.log(m)).sum())
    active = np.asarray(s.active)
    state = float(ent[active].mean() / _LN26) if active.size else 1.0
    out = np.zeros((len(cands), POOL_DIM), dtype=np.float32)
    for r, c in enumerate(cands):
        idx = np.frombuffer(c[0].encode(), dtype=np.uint8) - 97
        letters = np.unique(idx)
        out[r, 0] = ent[letters].mean() / _LN26
        out[r, 1] = ent[letters].max() / _LN26
        dec = D[:, idx]
        _, inv = np.unique(dec, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        mass = np.bincount(inv, weights=w)
        mass = mass[mass > 0]
        out[r, 2] = float(-(mass * np.log(mass)).sum()) / _LN64
        out[r, 3] = (len(mass) - 1) / 63
        out[r, 4] = float(not ok.any())
        out[r, 5] = state
    return out


def featurize(cands, ctx, history, poolfeat=None, features: str = "v1", kappa: float = 3.0) -> np.ndarray:
    """Features for a checkpoint's feature set: "v1" (featurize_priv, v1 and v2) or "v3" (+ pool features)."""
    x = featurize_priv(cands, ctx, history, kappa=kappa)
    if features == "v1":
        return x
    if features == "v3":
        if poolfeat is None:
            raise ValueError("v3 features need the pool features recorded with the decision")
        return np.concatenate([x, np.asarray(poolfeat, dtype=np.float32).reshape(len(cands), POOL_DIM)], axis=1)
    raise ValueError(f"unknown feature set {features}")


def feature_dim(features: str = "v1") -> int:
    from .rerank import FEAT_DIM
    return FEAT_DIM + EXTRA_DIM + (POOL_DIM if features == "v3" else 0)
