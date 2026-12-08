"""Learned conditional predictor: unrolled dictionary-aware mean-field with learned updates (torch).

Input: an observation history (mapping.data.encode_obs), word-list facts
(constraints.lexicon_features) and a partial decoder `fixed` (typed letter ->
plaintext letter, -1 if open). Output: logits (26 typed x 26 plaintext) for the
open active letters; fixed letters and taken plaintext letters are masked.

Each of `iters` rounds:
  1. q = soft one-to-one assignment (Sinkhorn) of the current logits; fixed rows are one-hot.
  2. For every target and every dictionary word w of its length, the expected green
     count mu_G(w) and total mu_T(w) of each guess under q (exact expectations for
     greens; totals via sum_y min(E count of y, count of y in w), using a piecewise-linear
     form exact for counts up to 3), and a Gaussian log-likelihood of the observed counts
     with learned scales. Word posterior r_u = softmax over words (solved targets pinned,
     guessed-but-not-solving words excluded).
  3. Evidence for "typed letter x decodes to y": the gradient of the expected
     log-likelihood E_r[ll] with respect to q[x, y], computed in closed form.
  4. logits += eta * evidence + a small learned per-entry correction.
With untrained values (eta etc. at their initial settings) this is close to plain
mean-field; training on generated games with random partial decoders learns step
sizes, likelihood scales and corrections that make the predictions sharper.

The word list is the full target dictionary (the same candidates v7 uses), held as
buffers; typed letters carry no identity, so the network is equivariant over them.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

A = 26
MAXCNT = 3


def sinkhorn(logits, row_mask, col_mask, iters=10):
    """Soft assignment: rows (open typed letters) sum to 1, columns (free plaintext letters) at most 1.

    Masked rows stay exactly zero and are never divided by a tiny number: dividing them by a
    floor such as 1e-12 multiplies their gradient by 1e12 on every round, which overflows."""
    x = logits.masked_fill(~col_mask[:, None, :], -1e4)
    x = x - x.max(-1, keepdim=True).values
    rm = row_mask[..., None]
    P = torch.exp(x) * col_mask[:, None, :] * rm
    one = torch.ones_like(P[..., :1])
    for _ in range(iters):
        P = P / torch.where(rm, P.sum(-1, keepdim=True), one)
        P = P / P.sum(1, keepdim=True).clamp(min=1.0)
    return P / torch.where(rm, P.sum(-1, keepdim=True), one)


class LearnedMeanField(nn.Module):
    def __init__(self, lexicon_words, iters=6, hidden=16):
        super().__init__()
        self.config = dict(iters=iters, hidden=hidden, n_words=len(lexicon_words))
        self.iters = iters
        self.lengths = sorted({len(w) for w in lexicon_words})
        for L in self.lengths:
            ws = sorted(w for w in lexicon_words if len(w) == L)
            idx = torch.tensor([[ord(c) - 97 for c in w] for w in ws], dtype=torch.long)
            oh = F.one_hot(idx, A).float()                                   # (W, L, 26)
            cnt = oh.sum(1)                                                  # (W, 26)
            ge = torch.stack([(cnt >= j).float() for j in range(1, MAXCNT + 1)])   # (3, W, 26)
            self.register_buffer(f"oh{L}", oh, persistent=False)
            self.register_buffer(f"ge{L}", ge, persistent=False)
        # Per-round scalars (softplus-parametrized): green scale, total scale, total variance slope,
        # variance floor, step size.
        init = torch.tensor([1.0, 1.0, 0.3, 0.5, 0.5])
        self.raw = nn.Parameter(torch.log(torch.expm1(init)).repeat(iters, 1))
        self.corr = nn.ModuleList(nn.Sequential(nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, 1))
                                  for _ in range(iters))
        for c in self.corr:
            nn.init.zeros_(c[2].weight)
            nn.init.zeros_(c[2].bias)

    def forward(self, b, return_all=False):
        letters = b["letters"].long()                    # (B, K, Lg), PAD = 26
        B, K, Lg = letters.shape
        dev = letters.device
        fixed = b["fixed"].long()                        # (B, 26), -1 open
        active = b["active"].bool()
        fbm = b["fbm"].bool()
        G = b["fb"][..., 0].float()                      # (B, K, N)
        T = G + b["fb"][..., 1].float()
        tlen = b["tlen"].long()
        tmask = b["tmask"].bool()
        pinned = b["pinned"].long()                      # (B, N)
        excluded = b["excluded"].long()                  # (B, K, N)

        is_fixed = fixed >= 0
        open_rows = active & ~is_fixed
        fixed_oh = F.one_hot(fixed.clamp(min=0), A).float() * is_fixed[..., None]
        taken = fixed_oh.sum(1) > 0   # (scatter_ with the -1 rows clamped to 0 could overwrite a real mark)
        free_cols = ~taken
        bidx = torch.arange(B, device=dev)

        logits = torch.zeros(B, A, A, device=dev)
        outs = []
        for t in range(self.iters):
            a_g, a_t, gam, eps, eta = F.softplus(self.raw[t]).unbind()
            q = sinkhorn(logits, open_rows, free_cols) + fixed_oh                    # (B, 26, 26)
            q_ext = torch.cat([q, torch.zeros(B, 1, A, device=dev)], 1)              # PAD row
            Q = q_ext[bidx[:, None, None], letters]                                  # (B, K, Lg, 26)
            Ec = Q.sum(2)                                                            # (B, K, 26)
            evid = torch.zeros(B, A + 1, A, device=dev)
            for L in self.lengths:
                sel = (tlen == L) & tmask
                if not sel.any():
                    continue
                bi, ui = sel.nonzero(as_tuple=True)
                oh = getattr(self, f"oh{L}")                                         # (W, L, 26)
                ge = getattr(self, f"ge{L}")                                         # (3, W, 26)
                W = oh.shape[0]
                m = min(L, Lg)
                Qp = Q[bi, :, :m]                                                    # (P, K, m, 26)
                muG = torch.einsum("pkiy,wiy->pkw", Qp, oh[:, :m])
                sq = torch.einsum("pkiy,wiy->pkw", Qp * Qp, oh[:, :m])
                varG = (muG - sq).clamp(min=0) + eps
                Ecp = Ec[bi]                                                         # (P, K, 26)
                muT = torch.zeros_like(muG)
                dclamp = []
                for j in range(MAXCNT):
                    s = Ecp - j
                    muT = muT + torch.einsum("pky,wy->pkw", s.clamp(0, 1), ge[j])
                    dclamp.append(((s > 0) & (s < 1)).float())
                varT = gam * muT + eps
                Gp, Tp = G[bi, :, ui], T[bi, :, ui]                                  # (P, K)
                mk = fbm[bi, :, ui].float()
                zG = (Gp[..., None] - muG) / varG
                zT = (Tp[..., None] - muT) / varT
                ll = -(a_g * (Gp[..., None] - muG) ** 2 / (2 * varG)
                       + a_t * (Tp[..., None] - muT) ** 2 / (2 * varT)) * mk[..., None]
                wl = ll.sum(1)                                                       # (P, W)
                ex = excluded[bi, :, ui]                                             # (P, K)
                ban = torch.zeros(len(bi), W, device=dev).scatter_add_(1, ex.clamp(min=0), (ex >= 0).float()) > 0
                pin = pinned[bi, ui]
                has_pin = pin >= 0
                pin_mask = torch.ones(len(bi), W, dtype=torch.bool, device=dev)
                rows = has_pin.nonzero(as_tuple=True)[0]
                pin_mask[rows] = False
                pin_mask[rows, pin[rows]] = True
                wl = wl.masked_fill(ban | ~pin_mask, -1e4)
                r = torch.softmax(wl, -1)                                            # (P, W)
                RG = r[:, None, :] * a_g * zG * mk[..., None]                        # (P, K, W)
                gG = torch.einsum("pkw,wix->pkix", RG, oh[:, :m])                    # (P, K, m, 26)
                RT = r[:, None, :] * a_t * zT * mk[..., None]
                gT = sum(torch.einsum("pkw,wx->pkx", RT, ge[j]) * dclamp[j] for j in range(MAXCNT))
                Epos = torch.zeros(len(bi), K, Lg, A, device=dev)
                Epos[:, :, :m] = gG
                Epos = Epos + gT[:, :, None, :]
                lt = letters[bi]                                                     # (P, K, Lg)
                flat = (bi[:, None, None] * (A + 1) + lt).reshape(-1)
                evid.view(-1, A).index_add_(0, flat, Epos.reshape(-1, A))
            evid = evid[:, :A]
            feat = torch.stack([evid, logits, torch.log(q.clamp(min=1e-6)), q], -1)  # (B, 26, 26, 4)
            logits = logits + eta * evid + self.corr[t](feat).squeeze(-1)
            logits = logits * open_rows[..., None]
            if return_all:
                outs.append(logits)
        return outs if return_all else logits


def masked_log_probs(logits, b):
    """Log-probabilities over free plaintext letters for each typed letter."""
    fixed = b["fixed"].long()
    taken = torch.zeros(logits.shape[0], A, device=logits.device).scatter_add_(
        1, fixed.clamp(min=0), (fixed >= 0).float()) > 0
    return torch.log_softmax(logits.masked_fill(taken[:, None, :], -1e4), -1)


def loss_and_metrics(logits, labels, b):
    """Cross-entropy and top-1/top-3 over open active letters."""
    lp = masked_log_probs(logits, b)
    open_rows = (b["active"].bool() & (b["fixed"] < 0)).float()
    nll = -lp.gather(-1, labels[..., None]).squeeze(-1)
    n = open_rows.sum().clamp(min=1)
    loss = (nll * open_rows).sum() / n
    top3 = lp.topk(3, -1).indices
    hit1 = (top3[..., 0] == labels).float()
    hit3 = (top3 == labels[..., None]).any(-1).float()
    return loss, {"nll": loss.item(), "top1": ((hit1 * open_rows).sum() / n).item(),
                  "top3": ((hit3 * open_rows).sum() / n).item(), "letters": int(n.item())}


def to_torch(batch: dict, device="cpu") -> dict:
    return {k: torch.as_tensor(np.asarray(v), device=device) for k, v in batch.items()}


def save(model, path, extra=None):
    torch.save({"config": model.config, "state": model.state_dict(), **(extra or {})}, path)


def load(path, lexicon_words, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    if cfg["n_words"] != len(lexicon_words):
        raise ValueError(f"{path} was trained with {cfg['n_words']} dictionary words, this dictionary has "
                         f"{len(lexicon_words)}")
    model = LearnedMeanField(lexicon_words, iters=cfg["iters"], hidden=cfg["hidden"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck
