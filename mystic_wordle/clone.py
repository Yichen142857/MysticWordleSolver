"""Behavioral clone of the exact solver (README §7, step 6, first part).

Kept deliberately simple: one network, trained by plain cross-entropy to pick
the expert's guess from the whole guess dictionary.

- Word encoder: a fixed letter feature vector per word (letter at each
  position, letter counts, length) through an MLP. It is shared by every word,
  so the policy never learns per-index weights for words.
- History encoder: one token per past guess (the guess's letter features plus
  each target slot's green/yellow counts), run through a GRU, joined with the
  global state (budget left, N, target lengths, solved flags).
- Policy: logit(word) = query(state) · embed(word), softmax over the guess
  dictionary, with already-guessed words masked out.

Needs torch (CPU is fine). Train with scripts/train_bc.py, evaluate with
`scripts/evaluate.py --agents bc --agent-kwargs '{"bc": {"checkpoint": "..."}}'`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .baselines.agents import Agent

MAX_N = 8
MIN_LEN, MAX_LEN = 5, 10
N_LENS = MAX_LEN - MIN_LEN + 1
WORD_DIM = MAX_LEN * 26 + 26 + N_LENS          # positional one-hot, letter counts, length one-hot
SLOT_DIM = 4 + N_LENS                          # green, yellow, active, already solved, length one-hot
TURN_DIM = WORD_DIM + MAX_N * SLOT_DIM + 1     # + turn index
GLOBAL_DIM = 3 + MAX_N * (2 + N_LENS)          # budget left/total, budget left - unsolved, n; per slot: active, solved, length


def word_features(words: list[str]) -> np.ndarray:
    x = np.zeros((len(words), WORD_DIM), dtype=np.float32)
    for i, w in enumerate(words):
        for p, ch in enumerate(w):
            c = ord(ch) - 97
            x[i, p * 26 + c] = 1.0
            x[i, MAX_LEN * 26 + c] += 1.0 / 3
        x[i, MAX_LEN * 26 + 26 + len(w) - MIN_LEN] = 1.0
    return x


def encode_obs(obs: dict, word_feat: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Observation -> (turn tokens [T, TURN_DIM], global vector [GLOBAL_DIM]). Uses only what the agent sees."""
    n, lens = obs["n"], obs["target_lengths"]
    hist = obs["history"]
    turns = np.zeros((max(len(hist), 1), TURN_DIM), dtype=np.float32)
    for t, (guess, fb) in enumerate(hist):
        turns[t, :WORD_DIM] = word_feat[guess]
        for i in range(n):
            o = WORD_DIM + i * SLOT_DIM
            if fb[i] is None:
                turns[t, o + 3] = 1.0
            else:
                turns[t, o] = fb[i].green / MAX_LEN
                turns[t, o + 1] = fb[i].yellow / MAX_LEN
            turns[t, o + 2] = 1.0
            turns[t, o + 4 + lens[i] - MIN_LEN] = 1.0
        turns[t, -1] = t / 24
    g = np.zeros(GLOBAL_DIM, dtype=np.float32)
    unsolved = n - sum(obs["solved"])
    g[0] = obs["budget_left"] / obs["budget_total"]
    g[1] = (obs["budget_left"] - unsolved) / 16
    g[2] = n / MAX_N
    for i in range(n):
        o = 3 + i * (2 + N_LENS)
        g[o] = 1.0
        g[o + 1] = float(obs["solved"][i])
        g[o + 2 + lens[i] - MIN_LEN] = 1.0
    return turns, g


class ClonePolicy(nn.Module):
    def __init__(self, hidden: int = 256, emb: int = 128):
        super().__init__()
        self.word = nn.Sequential(nn.Linear(WORD_DIM, hidden), nn.ReLU(), nn.Linear(hidden, emb))
        self.turn = nn.Sequential(nn.Linear(TURN_DIM, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.query = nn.Sequential(nn.Linear(hidden + GLOBAL_DIM, hidden), nn.ReLU(), nn.Linear(hidden, emb))

    def state(self, turns, lengths, glob):
        """turns [B, T, TURN_DIM] (zero-padded), lengths [B] (number of real turns, 0 at game start)."""
        h = self.turn(turns)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.clamp(min=1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, last = self.gru(packed)
        last = last[0] * (lengths > 0).float().unsqueeze(1)  # no history yet -> zero state
        return self.query(torch.cat([last, glob], dim=1))

    def logits(self, turns, lengths, glob, word_x):
        return self.state(turns, lengths, glob) @ self.word(word_x).T


class CloneAgent(Agent):
    """Plays by taking the clone's highest-scoring unguessed dictionary word."""

    def __init__(self, dictionary, checkpoint: str, known_cipher=None, **_):
        torch.set_num_threads(1)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.net = ClonePolicy(**ck.get("model_kwargs", {}))
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.words = sorted(dictionary.guesses)
        self.index = {w: i for i, w in enumerate(self.words)}
        x = word_features(self.words)
        self.feat = {w: x[i] for i, w in enumerate(self.words)}
        with torch.no_grad():
            self.emb = self.net.word(torch.from_numpy(x))

    def reset(self, obs, seed):
        self.guessed: set[int] = set()

    def act(self, obs):
        turns, g = encode_obs(obs, self.feat)
        with torch.no_grad():
            q = self.net.state(torch.from_numpy(turns)[None], torch.tensor([len(obs["history"])]),
                               torch.from_numpy(g)[None])[0]
            scores = self.emb @ q
        for guess, _ in obs["history"]:
            scores[self.index[guess]] = -float("inf")
        i = int(scores.argmax())
        self.last_decision = {"mode": "clone", "guess": self.words[i]}
        return self.words[i]
