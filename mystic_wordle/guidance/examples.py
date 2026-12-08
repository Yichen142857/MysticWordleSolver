"""Examples for the conditional predictor: (observation, partial decoder) -> arrays (numpy only)."""

from __future__ import annotations

import numpy as np

from ..mapping.data import KMAX, NMAX, decoder_labels, encode_obs
from .constraints import Lexicon, lexicon_features

A = 26
FIXED_FRACTIONS = (0.0, 0.25, 0.5, 0.75)


def example(obs, lex: Lexicon, fixed: dict | np.ndarray | None = None) -> dict:
    """Feature arrays of one (observation, partial decoder); `fixed` maps typed -> plaintext letter."""
    f = encode_obs(obs)
    f["pinned"], f["excluded"] = lexicon_features(obs, lex, KMAX, NMAX)
    fx = np.full(A, -1, dtype=np.int8)
    if isinstance(fixed, dict):
        for x, y in fixed.items():
            fx[int(x)] = int(y)
    elif fixed is not None:
        fx[:] = fixed
    f["fixed"] = fx
    return f


def random_fixed(rng, active_idx, labels, frac=None):
    """Fix a random share of the active letters to their true plaintext letters (a correct
    partial decoder, as on the true path of a search). frac None: uniform in [0, 0.9]."""
    if frac is None:
        frac = rng.uniform(0.0, 0.9)
    k = int(round(frac * len(active_idx)))
    fx = np.full(A, -1, dtype=np.int8)
    if k:
        pick = rng.choice(active_idx, size=k, replace=False)
        fx[pick] = labels[pick]
    return fx


def training_example(gen, lex, rng, frac=None):
    obs, cipher, _ = gen.sample(rng)
    y = decoder_labels(cipher)
    f = example(obs, lex)
    f["fixed"] = random_fixed(rng, np.flatnonzero(f["active"]), y, frac)
    return f, y


def stack(items):
    return {k: np.stack([it[k] for it in items]) for k in items[0]}
