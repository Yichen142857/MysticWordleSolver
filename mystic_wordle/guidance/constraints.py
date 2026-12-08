"""Exact checks of partial decoders against an observation (numpy only).

A partial decoder fixes the plaintext letter of some typed letters (d[x] = y, or
-1 if unknown). For each target, a dictionary word w stays viable if every
feedback row can still be met:

  greens: F <= G <= F + U, where F counts positions whose typed letter is fixed and
          decodes to w's letter there, and U counts positions whose typed letter is
          still unknown and whose letter in w is not already taken by a fixed letter
          (positions beyond either word's length never count);
  totals: Tk <= T <= Tk + Uc, where Tk is the multiset overlap of w with the fixed
          part of the decoded guess and Uc the smaller of the number of unknown letters
          in the guess and the number of w's letters not taken by fixed letters.

With every typed letter of the history fixed, U = Uc = 0 and the check is exact
consistency. Solved targets keep only their word; a guessed word that did not
solve a target is not that target. Same-length targets must be distinct words,
which `distinct_ok` checks for full decoders.
"""

from __future__ import annotations

import numpy as np

A = 26


class Lexicon:
    """Candidate words per length: letter indices (W, L), letter counts (W, 26), word -> row."""

    def __init__(self, words):
        self.by_len: dict[int, tuple] = {}
        for L in sorted({len(w) for w in words}):
            ws = sorted(w for w in words if len(w) == L)
            idx = np.array([[ord(c) - 97 for c in w] for w in ws], dtype=np.int8)
            cnt = np.zeros((len(ws), A), dtype=np.int8)
            for j in range(L):
                np.add.at(cnt, (np.arange(len(ws)), idx[:, j]), 1)
            self.by_len[L] = (ws, idx, cnt, {w: i for i, w in enumerate(ws)})

    def words(self, L):
        return self.by_len[L][0]


class Constraints:
    """Feedback of one observation, grouped by target, ready for viability checks."""

    def __init__(self, obs, lex: Lexicon):
        self.lex = lex
        hist = obs["history"]
        K = len(hist)
        self.n = obs["n"]
        self.lengths = list(obs["target_lengths"])
        self.active = np.array(sorted({ord(c) - 97 for g, _ in hist for c in g}), dtype=np.int64)
        self.targets = []
        for u in range(self.n):
            L = self.lengths[u]
            ws, idx, cnt, index = lex.by_len[L]
            rows, pinned = [], None
            allowed = np.ones(len(ws), dtype=bool)
            for k, (g, fb) in enumerate(hist):
                f = fb[u]
                if f is None:
                    continue
                gl = np.frombuffer(g.encode(), dtype=np.uint8).astype(np.int64) - 97
                rows.append((gl, int(f.green), int(f.green + f.yellow)))
                solved_here = (k + 1 < K and hist[k + 1][1][u] is None) or (k + 1 == K and obs["solved"][u])
                if g in index:
                    if solved_here:
                        pinned = index[g]
                    else:
                        allowed[index[g]] = False
            if pinned is not None:
                allowed[:] = False
                allowed[pinned] = True
            self.targets.append(dict(L=L, rows=rows, allowed=allowed, solved=pinned is not None))

    def viable(self, d, u):
        """Boolean mask over the words of target u's length that partial decoder d (26,) allows."""
        t = self.targets[u]
        _, idx, cnt, _ = self.lex.by_len[t["L"]]
        ok = t["allowed"].copy()
        taken = np.zeros(A, dtype=bool)
        taken[d[d >= 0]] = True
        free_w = cnt[:, ~taken].sum(1)                     # letters of w an unknown typed letter could match
        for gl, G, T in t["rows"]:
            if not ok.any():
                break
            m = min(len(gl), t["L"])
            dec = d[gl]                                    # plaintext letter or -1, per guess position
            known = dec[:m] >= 0
            F = np.zeros(len(ok), dtype=np.int64)
            U = np.zeros(len(ok), dtype=np.int64)
            for i in range(m):
                if known[i]:
                    F += idx[:, i] == dec[i]
                else:  # an unknown letter can be green only on a plaintext letter no fixed letter took
                    U += ~taken[idx[:, i]]
            kc = np.bincount(dec[dec >= 0], minlength=A)
            Tk = np.minimum(kc[None, :], cnt).sum(1)
            Uc = np.minimum(int((dec < 0).sum()), free_w)
            ok &= (F <= G) & (G <= F + U) & (Tk <= T) & (T <= Tk + Uc)
        return ok

    def viable_counts(self, d):
        """(n,) number of viable words per target; stops early at the first zero."""
        out = np.zeros(self.n, dtype=np.int64)
        for u in range(self.n):
            out[u] = int(self.viable(d, u).sum())
            if out[u] == 0:
                break
        return out

    def distinct_ok(self, masks) -> bool:
        """Same-length targets can take distinct viable words (Hall's condition on each length group)."""
        groups: dict[int, list[int]] = {}
        for u, L in enumerate(self.lengths):
            groups.setdefault(L, []).append(u)
        for us in groups.values():
            if len(us) < 2:
                continue
            for r in range(2, len(us) + 1):
                from itertools import combinations
                for sub in combinations(us, r):
                    if np.logical_or.reduce([masks[u] for u in sub]).sum() < r:
                        return False
        return True


def lexicon_features(obs, lex: Lexicon, kmax: int, nmax: int):
    """Word-list facts for the network: pinned (nmax,) row of a solved target's word, and
    excluded (kmax, nmax) row of guess k's word for target u when k did not solve u (-1 if none)."""
    hist = obs["history"]
    K = len(hist)
    pinned = np.full(nmax, -1, dtype=np.int32)
    excluded = np.full((kmax, nmax), -1, dtype=np.int32)
    for u, L in enumerate(obs["target_lengths"]):
        index = lex.by_len[L][3]
        for k, (g, fb) in enumerate(hist):
            if fb[u] is None or g not in index:
                continue
            solved_here = (k + 1 < K and hist[k + 1][1][u] is None) or (k + 1 == K and obs["solved"][u])
            if solved_here:
                pinned[u] = index[g]
            else:
                excluded[k, u] = index[g]
    return pinned, excluded
