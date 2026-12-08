"""Letter-mapping network (torch).

Graph view of a history: letter nodes (the 26 typed letters), guess nodes, and
(guess, target) feedback edges. Typed letters carry no identity (the cipher is
a uniform random permutation), so letter nodes start from their usage only and
the network is equivariant over them. Plaintext letters do carry identity
(English letter statistics), so the output scores each typed letter against
learned plaintext-letter embeddings.

Each layer:
  guess   <- its letters (with position embeddings) and its feedback edges
  edge    <- its guess, its target (length), its own feedback
  letter  <- the guesses it appears in (with positions)
  letters <- self-attention among active letters (letters compete for plaintext letters)
Output: logits (26 typed x 26 plaintext); trained with cross-entropy on active letters.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .data import A, LMAX, PAD, TLENS


def mlp(d_in, d, d_out=None):
    return nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d_out or d))


class Layer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.g_from_letters = mlp(d, d)
        self.g_from_edges = mlp(d, d)
        self.g_norm = nn.LayerNorm(d)
        self.e_update = mlp(3 * d, d)
        self.e_norm = nn.LayerNorm(d)
        self.x_from_guesses = mlp(d, d)
        self.x_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.a_norm = nn.LayerNorm(d)
        self.ff = mlp(d, 2 * d, d)
        self.f_norm = nn.LayerNorm(d)

    def forward(self, H, G, E, T, oh, pos, fbm, kmask, active):
        # H (B,26,d) letters; G (B,K,d) guesses; E (B,K,N,d) edges; T (B,N,d) targets
        # oh (B,K,L,26) letter incidence; pos (L,d); fbm (B,K,N); kmask (B,K); active (B,26)
        present = oh.sum(-1, keepdim=True)                                   # (B,K,L,1)
        msg = torch.einsum("bklx,bxd->bkld", oh, H) + present * pos[None, None]
        G = self.g_norm(G + self.g_from_letters(msg.sum(2) / LMAX))
        w = fbm.unsqueeze(-1).float()
        G = self.g_norm(G + self.g_from_edges((E * w).sum(2) / w.sum(2).clamp(min=1)))
        G = G * kmask.unsqueeze(-1)
        Gx = G[:, :, None, :].expand_as(E)
        Tx = T[:, None, :, :].expand_as(E)
        E = self.e_norm(E + self.e_update(torch.cat([E, Gx, Tx], -1))) * w
        back = torch.einsum("bklx,bkld->bxd", oh, G[:, :, None, :] + pos[None, None])
        cnt = oh.sum((1, 2)).unsqueeze(-1).clamp(min=1)                       # (B,26,1)
        H = self.x_norm(H + self.x_from_guesses(back / cnt))
        a, _ = self.attn(H, H, H, key_padding_mask=~active)
        H = self.a_norm(H + a)
        H = self.f_norm(H + self.ff(H))
        return H, G, E


class MappingNet(nn.Module):
    def __init__(self, d=128, layers=4, heads=4):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads)
        self.pos = nn.Parameter(torch.randn(LMAX, d) * 0.02)
        self.glen = nn.Embedding(LMAX + 1, d)
        self.tlen = nn.Embedding(LMAX + 1, d)
        self.edge_in = mlp(4 + 2 + len(TLENS), d)
        self.x_in = mlp(2 + LMAX, d)
        self.ctx = nn.Linear(2, d)
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.plain = nn.Parameter(torch.randn(A, d) * 0.02)
        self.plain_bias = nn.Parameter(torch.zeros(A))
        self.out = nn.Linear(d, d)

    def forward(self, batch):
        letters = batch["letters"].long()
        B, K, L = letters.shape
        oh = F.one_hot(letters, PAD + 1)[..., :A].float()                    # (B,K,L,26)
        kmask, fbm, active = batch["kmask"].bool(), batch["fbm"].bool(), batch["active"].bool()
        glen = batch["glen"].long()
        tlen = batch["tlen"].long()
        fb = batch["fb"].float()
        green, yellow = fb[..., 0], fb[..., 1]
        gl = glen.float().clamp(min=1)[:, :, None]
        tl = tlen.float().clamp(min=1)[:, None, :]
        tl_oh = F.one_hot((tlen - TLENS[0]).clamp(min=0, max=len(TLENS) - 1), len(TLENS)).float()
        feats = torch.stack([green / 10, yellow / 10, (green + yellow) / gl, green / tl.expand_as(green),
                             fbm.float(), batch["solved_by"].float()], -1)
        E = self.edge_in(torch.cat([feats[..., :4], feats[..., 4:], tl_oh[:, None].expand(B, K, -1, -1)], -1))
        E = E * fbm.unsqueeze(-1)
        T = self.tlen(tlen) * batch["tmask"].unsqueeze(-1)
        G = (self.glen(glen) + self.ctx(batch["ctx"])[:, None]) * kmask.unsqueeze(-1)
        # Letter nodes start from usage: how often, and at which positions.
        usage = torch.cat([oh.sum((1, 2))[..., None] / 4, (oh > 0).any(2).float().sum(1)[..., None] / 4,
                           oh.sum(1).transpose(1, 2) / 4], -1)                # (B,26,2+L)
        H = self.x_in(usage)
        for layer in self.layers:
            H, G, E = layer(H, G, E, T, oh, self.pos, fbm, kmask, active)
        return self.out(H) @ self.plain.T + self.plain_bias                   # (B,26,26)


def loss_and_metrics(logits, labels, active):
    """Cross-entropy and top-1/top-3 accuracy over active letters."""
    lp = F.log_softmax(logits, -1)
    nll = -lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    m = active.float()
    n = m.sum().clamp(min=1)
    loss = (nll * m).sum() / n
    top3 = logits.topk(3, -1).indices
    hit1 = (top3[..., 0] == labels).float()
    hit3 = (top3 == labels.unsqueeze(-1)).any(-1).float()
    return loss, {"nll": loss.item(), "top1": ((hit1 * m).sum() / n).item(), "top3": ((hit3 * m).sum() / n).item(),
                  "letters": int(n.item())}


def to_torch(batch: dict, device="cpu") -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


def save(model, path, meta):
    torch.save({"config": model.config, "state": model.state_dict(), "meta": meta}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MappingNet(**ck["config"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck.get("meta", {})
