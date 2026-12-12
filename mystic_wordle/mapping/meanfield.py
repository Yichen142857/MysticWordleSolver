"""Dictionary-aware mean-field inference for the decoder (no learning).

Approximate posterior: an independent distribution q_x over plaintext letters for
every typed letter x (coupled only by a soft one-to-one constraint), and a
distribution r_u over the dictionary words of target u's length. Alternating
updates:

  r_u(w) proportional to prod_k L(G_ku, T_ku | w, q)            (all words of the length)
  q_x(y) proportional to exp( sum_{k,u} E_{w ~ r_u} log L(G_ku, T_ku | w, q with x -> y) )

where G is the green count, T = green + yellow the total, and L is a Gaussian
approximation: given w and q, the green count is a sum of independent
Bernoullis p_i = q_{g_k[i]}(w[i]), and the total is approximated by
sum_y min(E[count of y in d(g_k)], count of y in w). Solved targets are pinned to
their word; guessed words that did not solve a target are excluded for it.

This is the untrained version of the dictionary-aware model: if it already
recovers the cipher far better than per-letter statistics (about 7% top-1),
a learned refinement of these updates is worth training at scale.
"""

from __future__ import annotations

import numpy as np
import torch

A = 26


class Lexicon:
    """Candidate words per length as letter-index tensors."""

    def __init__(self, words):
        self.by_len = {}
        for L in sorted({len(w) for w in words}):
            ws = sorted(w for w in words if len(w) == L)
            idx = torch.tensor([[ord(c) - 97 for c in w] for w in ws], dtype=torch.long)
            cnt = torch.zeros(len(ws), A)
            cnt.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
            self.by_len[L] = (ws, idx, cnt, {w: i for i, w in enumerate(ws)})


def _ll(obs, mu, var):
    return -(obs - mu) ** 2 / (2 * var) - 0.5 * torch.log(var)


def infer(obs, lex: Lexicon, iters=8, top_m=256, damping=0.5, eps=0.5, sinkhorn=20, fixed=None):
    """Observation -> q (26 typed x 26 plaintext) probabilities; rows of inactive letters are uniform.

    fixed: optional {typed letter: plaintext letter} held as certain (a partial assignment, as in a search)."""
    hist = obs["history"]
    n = obs["n"]
    K = len(hist)
    g_idx = [torch.tensor([ord(c) - 97 for c in g], dtype=torch.long) for g, _ in hist]
    active = sorted({ord(c) - 97 for g, _ in hist for c in g})
    q = torch.full((A, A), 1.0 / A)
    fixed = fixed or {}

    def pin(q):
        for x, y in fixed.items():
            q[:, y] = 0.0
        for x, y in fixed.items():
            q[x] = 0.0
            q[x, y] = 1.0
        return q / q.sum(1, keepdim=True)

    q = pin(q)
    if not hist:
        return q.numpy(), active

    # Per target: its feedback rows, and its pinned word if solved.
    targets = []
    for u in range(n):
        L = obs["target_lengths"][u]
        ws, widx, wcnt, windex = lex.by_len[L]
        rows = [(k, fb[u]) for k, (g, fb) in enumerate(hist) if fb[u] is not None]
        allowed = torch.ones(len(ws), dtype=torch.bool)
        pinned = None
        for k, (g, fb) in enumerate(hist):
            if fb[u] is None or g not in windex:
                continue
            solved_here = (k + 1 < K and hist[k + 1][1][u] is None) or (k + 1 == K and obs["solved"][u])
            if solved_here:
                pinned = windex[g]
            else:
                allowed[windex[g]] = False
        targets.append(dict(L=L, widx=widx, wcnt=wcnt, rows=rows, allowed=allowed, pinned=pinned))

    for _ in range(iters):
        score = torch.zeros(A, A)
        for t in targets:
            widx, wcnt, L = t["widx"], t["wcnt"], t["L"]
            # r_u over all words of the length
            if t["pinned"] is not None:
                r = torch.zeros(len(widx))
                r[t["pinned"]] = 1.0
            else:
                lr = torch.zeros(len(widx))
                for k, f in t["rows"]:
                    g = g_idx[k]
                    m = min(len(g), L)
                    P = q[g[:m]][torch.arange(m)[None, :].expand(len(widx), m), widx[:, :m]]   # (W, m)
                    muG = P.sum(1)
                    varG = (P * (1 - P)).sum(1) + eps
                    Ec = q[g].sum(0)                                                         # (26,)
                    muT = torch.minimum(Ec[None, :], wcnt).sum(1)
                    lr += _ll(f.green, muG, varG) + _ll(f.green + f.yellow, muT, muT * 0.3 + eps)
                lr = lr.masked_fill(~t["allowed"], -1e9)
                r = torch.softmax(lr, 0)
            top = torch.topk(r, min(top_m, len(r))).indices
            r_top = r[top] / r[top].sum()
            W = widx[top]                                                                    # (M, L)
            Wc = wcnt[top]                                                                   # (M, 26)
            Woh = torch.nn.functional.one_hot(W, A).float()                                  # (M, L, 26)
            for k, f in t["rows"]:
                g = g_idx[k]
                m = min(len(g), L)
                S = torch.nn.functional.one_hot(g, A).float()                                # (len_g, 26x)
                Sw = S[:m]
                # green: mu(w | x -> y) = mu(w) - sum_{i in S_x} q_x(w_i) + sum_{i in S_x} [w_i == y]
                qx_wi = torch.einsum("xy,miy->mix", q, Woh[:, :m])                          # (M, m, 26x)
                P = torch.einsum("mix,ix->mi", qx_wi, Sw)                                    # (M, m) p_i
                muG = P.sum(1)
                varG = (P * (1 - P)).sum(1) + eps
                a = torch.einsum("mix,ix->mx", qx_wi, Sw)                                    # (M, 26x)
                b = torch.einsum("ix,miy->mxy", Sw, Woh[:, :m])                              # (M, 26x, 26y)
                mu_xy = muG[:, None, None] - a[:, :, None] + b
                llG = _ll(f.green, mu_xy, varG[:, None, None])
                # total: E[count of y'] changes by cnt_x * (onehot(y) - q_x)
                cnt_x = S.sum(0)                                                             # (26x,)
                Ec = q[g].sum(0)                                                             # (26y',)
                Ec_xy = Ec[None, None, :] - cnt_x[:, None, None] * q[:, None, :] \
                    + cnt_x[:, None, None] * torch.eye(A)[None, :, :]                       # (26x, 26y, 26y')
                muT = torch.minimum(Ec_xy[None], Wc[:, None, None, :]).sum(-1)               # (M, 26x, 26y)
                llT = _ll(f.green + f.yellow, muT, muT * 0.3 + eps)
                contrib = torch.einsum("m,mxy->xy", r_top, llG + llT)
                score += contrib * (cnt_x > 0)[:, None]
        # Soft one-to-one: Sinkhorn over active rows, plaintext columns used at most once.
        logits = score[active] - score[active].max(1, keepdim=True).values
        P = torch.exp(logits)
        for _ in range(sinkhorn):
            P = P / P.sum(1, keepdim=True)
            col = P.sum(0, keepdim=True)
            P = P / torch.clamp(col, min=1.0)
        P = P / P.sum(1, keepdim=True)
        q_new = q.clone()
        q_new[active] = P
        q = pin(damping * q + (1 - damping) * q_new)
    return q.numpy(), active
