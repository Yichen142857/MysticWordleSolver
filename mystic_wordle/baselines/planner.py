"""Rollout planner on top of the exact solver (Phase 1 of the plan to beat v7).

v7 picks each guess with a one-step rule: expected information plus a solve
bonus, and a fixed commit threshold. It never asks which guess gives the best
chance of solving every target with the guesses left. Near the end of a game
that question decides most losses (README, loss analysis: coin-flips and
"knew the answer, ran out of guesses").

PlannerSolver plays exactly like the wrapped ExactSolver, and on turns where
the slack (guesses left minus unsolved targets) is at most `plan_slack` it
reconsiders v7's guess.

World. v7's consistent decoders, each with the full consistent-word set of every
unsolved target. Under the solver's model (uniform cipher and uniform words
per length) every consistent (decoder, word tuple) pair is equally likely, so a
decoder's mass is the product of its set sizes and, given the decoder, targets
are independent and uniform over their sets. This is the exact posterior over
the decoder pool. An earlier version used v7's ~1,000 sampled word tuples as the
world; inside so few tuples nearly everything looked certain (P(win) near 1 with
six targets unsolved), so its comparisons meant nothing.

Values. For each candidate guess, the probability of solving every target within
the guesses left when the candidate is played first and a greedy policy plays
the rest, averaged over `plan_truths` truths drawn from the world (the same
truths for every candidate, so differences are low-noise). The greedy policy
guesses the word with the highest posterior probability of solving some target,
filtering the world by what it observes: each unsolved target's feedback and
which target (if any) the guess solved. It is a one-step rollout
(policy-improvement) algorithm over the greedy policy. That policy never probes,
so values are most trustworthy with little slack left; `plan_slack` limits
planning to that phase.

Candidates: v7's guess, the `plan_words` most likely words of every unsolved
target, and the `plan_probes` best probes by v7's own utility (entropy +
kappa * P(solve) on v7's hypothesis sample). The planner overrides v7 only when
the best value beats v7's guess by at least `plan_margin`.

Random numbers come from the planner's own generator, so v7's stream is
untouched: until the planner first plays a different guess, a game is identical
to the plain v7 game with the same seed, and paired comparisons isolate the
planner's effect.

Limits: the world is only as complete as v7's decoder pool, so with few
consistent decoders the values inherit v7's overconfidence; with none, the
planner does not run (`plan_min_support`). Worlds with more than
`plan_max_candidates` (decoder, word) entries are skipped (beliefs too broad
for endgame planning), and the greedy policy only guesses the `plan_vocab` most
likely words.
"""

from __future__ import annotations

import time

import numpy as np

from . import kernels as K
from .exact import ExactSolver
from .kernels import MAXLEN, PAD, _score_counts, njit


@njit(cache=True)
def feedback_codes(c_pos, c_len, c_dl, c_dc, c_nd, h_pos, h_len, h_cnt):
    """Feedback code (green * 11 + total) of G guesses against M ciphered strings -> (G, M) uint8."""
    G, M = c_pos.shape[0], h_len.shape[0]
    out = np.empty((G, M), dtype=np.uint8)
    for g in range(G):
        for k in range(M):
            gr, tot = _score_counts(c_pos[g], c_len[g], c_dl[g], c_dc[g], c_nd[g], h_pos[k], h_len[k], h_cnt[k])
            out[g, k] = gr * 11 + tot
    return out


@njit(cache=True)
def rollout_values(actions, F, flat_vid, seg_lo, seg_hi, truth_p, truth_k, budget):
    """P(win) of each first action followed by the greedy policy (see module doc).

    actions: (A,) vocabulary ids.  F: (V, M) feedback code of each vocabulary word
    against each world entry (a candidate word ciphered by its decoder).
    flat_vid: (M,) vocabulary id of each entry's word, -1 if the policy never guesses it.
    seg_lo, seg_hi: (P, U) entry range of decoder p's candidates for unsolved target u.
    truth_p: (T,) decoder of each truth; truth_k: (T, U) its entry for each target.
    """
    A, V, M = actions.shape[0], F.shape[0], F.shape[1]
    P, U = seg_lo.shape[0], seg_lo.shape[1]
    T = truth_p.shape[0]
    vals = np.zeros(A)
    alive_e = np.empty(M, dtype=np.bool_)
    alive_p = np.empty(P, dtype=np.bool_)
    cnt = np.empty((P, U), dtype=np.int64)
    solved = np.empty(U, dtype=np.bool_)
    code = np.empty(U, dtype=np.int64)
    hit = np.empty(U, dtype=np.bool_)
    score = np.zeros(V)
    for a in range(A):
        wins = 0
        for t in range(T):
            alive_e[:] = True
            alive_p[:] = True
            for p in range(P):
                for u in range(U):
                    cnt[p, u] = seg_hi[p, u] - seg_lo[p, u]
            solved[:] = False
            left = budget
            n_solved = 0
            g = actions[a]
            won = False
            while left > 0 and g >= 0:
                for u in range(U):
                    k0 = truth_k[t, u]
                    code[u] = F[g, k0]
                    hit[u] = flat_vid[k0] == g
                for p in range(P):
                    if not alive_p[p]:
                        continue
                    for u in range(U):
                        if solved[u]:
                            continue
                        c = 0
                        for k in range(seg_lo[p, u], seg_hi[p, u]):
                            if alive_e[k]:
                                if F[g, k] != code[u] or (flat_vid[k] == g) != hit[u]:
                                    alive_e[k] = False
                                else:
                                    c += 1
                        cnt[p, u] = c
                        if c == 0:
                            alive_p[p] = False
                            break
                for u in range(U):
                    if not solved[u] and hit[u]:
                        solved[u] = True
                        n_solved += 1
                left -= 1
                if n_solved == U:
                    won = True
                    break
                if left < U - n_solved:
                    break
                # Greedy: P(word solves some target), mass of decoder p = prod of its set sizes.
                best, best_s = -1, 0.0
                mmax = -1.0
                for p in range(P):
                    if alive_p[p]:
                        lm = 0.0
                        for u in range(U):
                            if not solved[u]:
                                lm += np.log(cnt[p, u])
                        if lm > mmax:
                            mmax = lm
                for p in range(P):
                    if not alive_p[p]:
                        continue
                    lm = 0.0
                    for u in range(U):
                        if not solved[u]:
                            lm += np.log(cnt[p, u])
                    wp = np.exp(lm - mmax)
                    for u in range(U):
                        if solved[u]:
                            continue
                        share = wp / cnt[p, u]
                        for k in range(seg_lo[p, u], seg_hi[p, u]):
                            if alive_e[k] and flat_vid[k] >= 0:
                                score[flat_vid[k]] += share
                for v in range(V):
                    if score[v] > best_s:
                        best, best_s = v, score[v]
                    score[v] = 0.0
                g = best
            if won:
                wins += 1
        vals[a] = wins / T
    return vals


class PlannerSolver(ExactSolver):
    """ExactSolver whose endgame guesses are checked by a rollout planner (see module doc).

    plan_slack:          plan on turns where budget_left - unsolved <= this.
    plan_truths:         truths drawn from the world to score candidates.
    plan_words:          most likely words per unsolved target added as candidates.
    plan_probes:         best probes (v7's utility) added as candidates.
    plan_probe_pool:     random dictionary words scored when picking those probes.
    plan_vocab:          words the greedy policy may guess (the most likely ones).
    plan_max_candidates: skip planning when the world has more (decoder, word) entries.
    plan_margin:         override v7 only if the best value exceeds v7's guess by this.
    plan_min_support:    consistent decoders needed to plan at all.
    """

    name = "planner"

    def __init__(self, dictionary, known_cipher=None, preset=None, plan_slack=3, plan_truths=256, plan_words=3,
                 plan_probes=10, plan_probe_pool=2000, plan_vocab=400, plan_max_candidates=30000,
                 plan_margin=0.03, plan_min_support=1, **kw):
        super().__init__(dictionary, known_cipher, preset=preset, **kw)
        self.plan_slack = plan_slack
        self.plan_truths = plan_truths
        self.plan_words = plan_words
        self.plan_probes = plan_probes
        self.plan_probe_pool = plan_probe_pool
        self.plan_vocab = plan_vocab
        self.plan_max_candidates = plan_max_candidates
        self.plan_margin = plan_margin
        self.plan_min_support = plan_min_support

    def reset(self, obs, seed):
        super().reset(obs, seed)
        self.plan_rng = np.random.default_rng([int(seed) % (2 ** 32), 0x5EED])
        self._last_h = None

    def _hypotheses(self, unsolved):
        out = super()._hypotheses(unsolved)
        self._last_h = out
        return out

    def act(self, obs):
        guess = super().act(obs)
        decision = self.last_decision if self.last_decision is not None else {}
        s = self.search
        unsolved = s.unsolved()
        if not unsolved or obs["budget_left"] - len(unsolved) > self.plan_slack:
            return guess
        support = len(s.D) if s.known else int(s.consistent().sum())
        if support < self.plan_min_support:
            self._log(decision, {"skipped": "no consistent decoder"})
            return guess
        t0 = time.time()
        plan = self._plan(obs, guess, decision, unsolved)
        if "skipped" not in plan:
            plan["seconds"] = round(time.time() - t0, 3)
            if plan["changed"]:
                decision["v7_guess"] = guess
                decision["guess"] = plan["guess"]
                decision["p_solve"] = plan["p_solve"]
                guess = plan["guess"]
        self._log(decision, plan)
        return guess

    def _log(self, decision, plan):
        decision["plan"] = plan
        self.last_decision = decision
        if getattr(self, "stats", None):
            self.stats[-1]["plan"] = {k: v for k, v in plan.items() if k != "top"}

    # -- world ------------------------------------------------------------------

    def world(self, unsolved):
        """Consistent decoders with their full candidate sets, flattened.

        -> dict(decoders, seg_lo, seg_hi (P x U), words (M,) target-table ids,
        h_pos, h_len, h_cnt (ciphered entries)), or a string saying why there is none.
        """
        s, tt = self.search, self.targets
        guessed = np.array([tt.index[g] for g in s.guessed if g in tt.index], dtype=np.int64)
        pool = np.flatnonzero(s.consistent()) if not s.known else np.arange(len(s.D))
        segs, decoders = [], []
        total = 0
        for p in pool:
            row = []
            for i in unsolved:
                c = s.candidates(p, i)
                if guessed.size:  # a guessed word that did not solve this target is not it
                    c = c[~np.isin(c, guessed)]
                if c.size == 0:
                    row = None
                    break
                row.append(c)
            if row is None:
                continue
            total += sum(len(c) for c in row)
            if total > self.plan_max_candidates:
                return "world too large"
            segs.append(row)
            decoders.append(int(p))
        if not decoders:
            return "empty world"
        P, U = len(decoders), len(unsolved)
        seg_lo = np.empty((P, U), dtype=np.int64)
        seg_hi = np.empty((P, U), dtype=np.int64)
        words = np.empty(total, dtype=np.int64)
        h_pos = np.full((total, MAXLEN), PAD, dtype=np.uint8)
        h_len = np.empty(total, dtype=np.int64)
        h_cnt = np.empty((total, 26), dtype=np.uint8)
        k = 0
        for a, (p, row) in enumerate(zip(decoders, segs)):
            d = s.D[p]
            dinv = np.argsort(d)  # plaintext letter -> cipher letter
            for u, c in enumerate(row):
                L = int(tt.lens[c[0]])
                seg_lo[a, u], seg_hi[a, u] = k, k + len(c)
                words[k:k + len(c)] = c
                h_pos[k:k + len(c), :L] = dinv[tt.pos[c, :L]]
                h_len[k:k + len(c)] = L
                h_cnt[k:k + len(c)] = tt.cnt[c][:, d]
                k += len(c)
        return dict(decoders=decoders, seg_lo=seg_lo, seg_hi=seg_hi, words=words,
                    h_pos=h_pos, h_len=h_len, h_cnt=h_cnt)

    @staticmethod
    def marginals(wd, n_words):
        """P(word is target u) for every target-table word -> (U, n_words), from the world's exact posterior."""
        seg_lo, seg_hi, words = wd["seg_lo"], wd["seg_hi"], wd["words"]
        sizes = (seg_hi - seg_lo).astype(float)
        logm = np.log(sizes).sum(1)
        pm = np.exp(logm - logm.max())
        pm /= pm.sum()
        out = np.zeros((seg_lo.shape[1], n_words))
        for p in range(seg_lo.shape[0]):
            for u in range(seg_lo.shape[1]):
                c = words[seg_lo[p, u]:seg_hi[p, u]]
                np.add.at(out[u], c, pm[p] / len(c))
        return out, pm

    # -- planning ---------------------------------------------------------------

    def _plan(self, obs, v7_guess, decision, unsolved):
        wd = self.world(unsolved)
        if isinstance(wd, str):
            return {"skipped": wd}
        s, gt, tt = self.search, self.guess_table, self.targets
        guessed = s.guessed
        marg, pm = self.marginals(wd, len(tt.words))
        p_solve = marg.sum(0)

        # Words the greedy policy may guess, and the candidate first guesses.
        top_words = [int(i) for i in np.argsort(-p_solve, kind="stable")[: self.plan_vocab] if p_solve[i] > 0]
        cands = [v7_guess]
        for u in range(marg.shape[0]):
            cands += [tt.words[i] for i in np.argsort(-marg[u], kind="stable")[: self.plan_words] if marg[u, i] > 0]
        if self.plan_probes > 0 and self._last_h is not None:
            _, hp, hl, hc, hw = self._last_h
            pool = set(self.plan_rng.choice(len(gt.words), size=min(self.plan_probe_pool, len(gt.words)),
                                            replace=False).tolist())
            pool.update(gt.index[e[0]] for e in decision.get("top", []) if e and e[0] in gt.index)
            pool = np.array(sorted(i for i in pool if gt.words[i] not in guessed), dtype=np.int64)
            if len(pool):
                H = K.feedback_entropy(gt.pos[pool], gt.lens[pool], gt.dl[pool], gt.dc[pool], gt.nd[pool],
                                       hp, hl, hc, hw)
                bonus = np.array([p_solve[tt.index[gt.words[i]]] if gt.words[i] in tt.index else 0.0
                                  for i in pool])
                cands += [gt.words[pool[j]] for j in np.argsort(-(H + self.kappa * bonus), kind="stable")
                          [: self.plan_probes]]

        vocab, vid = [], {}
        for i in top_words:
            if tt.words[i] in gt.index and tt.words[i] not in guessed:
                vid[tt.words[i]] = len(vocab)
                vocab.append(tt.words[i])
        n_policy = len(vocab)
        actions = []
        for c in cands:  # v7's guess first, so ties keep it
            if c in guessed or c not in gt.index:
                continue
            if c not in vid:
                vid[c] = len(vocab)
                vocab.append(c)
            if vid[c] not in actions:
                actions.append(vid[c])
        if not actions:
            return {"skipped": "no candidates"}

        gi = np.array([gt.index[w] for w in vocab], dtype=np.int64)
        F = feedback_codes(gt.pos[gi], gt.lens[gi], gt.dl[gi], gt.dc[gi], gt.nd[gi],
                           wd["h_pos"], wd["h_len"], wd["h_cnt"])
        # Entries whose word the policy may guess (only words in its vocabulary).
        to_vid = np.full(len(tt.words), -1, dtype=np.int64)
        for w, v in vid.items():
            if w in tt.index and v < n_policy:
                to_vid[tt.index[w]] = v
        # Candidate first guesses outside the top words are target words too, sometimes:
        # give their entries an id so a guess of them can solve (the policy may then
        # also guess them later, which is fine).
        for w, v in vid.items():
            if v >= n_policy and w in tt.index:
                to_vid[tt.index[w]] = v
        flat_vid = to_vid[wd["words"]]

        # Truths: decoder by mass, then a uniform word from each of its sets.
        T = self.plan_truths
        tp = self.plan_rng.choice(len(pm), size=T, p=pm)
        lo, hi = wd["seg_lo"][tp], wd["seg_hi"][tp]
        tk = lo + np.floor(self.plan_rng.random(lo.shape) * (hi - lo)).astype(np.int64)

        actions = np.array(actions, dtype=np.int64)
        vals = rollout_values(actions, F, flat_vid, wd["seg_lo"], wd["seg_hi"], tp.astype(np.int64), tk,
                              int(obs["budget_left"]))
        base = float(vals[0]) if vocab[actions[0]] == v7_guess else None
        best = int(np.argmax(vals))
        chosen = v7_guess
        if base is None or vals[best] >= base + self.plan_margin:
            chosen = vocab[actions[best]]
        order = np.argsort(-vals, kind="stable")[:5]
        val_of = {vocab[a]: float(v) for a, v in zip(actions, vals)}
        return {"guess": chosen, "changed": chosen != v7_guess, "value": round(val_of[chosen], 4),
                "v7_value": None if base is None else round(base, 4),
                "p_solve": round(float(p_solve[tt.index[chosen]]) if chosen in tt.index else 0.0, 4),
                "decoders": len(wd["decoders"]), "entries": int(len(wd["words"])), "actions": int(len(actions)),
                "top": [[vocab[actions[i]], round(float(vals[i]), 4)] for i in order]}
