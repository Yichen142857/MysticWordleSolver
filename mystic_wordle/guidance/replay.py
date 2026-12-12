"""Rebuild real game states from results files written with --record-decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..mapping.data import decoder_labels


def states_from(paths, limit=None, min_turn=1, which="nodecoder"):
    """States (n, seed, guesses so far, ...) of every recorded turn; which="nodecoder" keeps the turns
    v7 ended with no consistent decoder, "all" keeps every turn. `limit` spreads evenly over them."""
    out = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r or not r.get("decisions"):
                continue
            for k, dec in enumerate(r["decisions"]):
                if k < min_turn or not dec:
                    continue
                if which == "nodecoder" and dec.get("support") != 0:
                    continue
                out.append({"source": Path(path).name, "n": r["n"], "game": r["game"], "seed": r["seed"],
                            "k": k, "guesses": r["guess_list"][:k], "targets": r["targets"],
                            "support": dec.get("support")})
    if limit is not None and len(out) > limit:
        idx = np.linspace(0, len(out) - 1, limit).round().astype(int)
        out = [out[i] for i in sorted(set(idx))]
    return out


def replay(env, state):
    """-> (observation after the state's guesses, true decoder (26,), active letters) or None if the
    seed does not reproduce the recorded targets (wrong split)."""
    obs, _ = env.reset(state["seed"], n=state["n"])
    if list(env.state.targets) != list(state["targets"]):
        return None
    for g in state["guesses"]:
        obs, *_ = env.step(g)
    act = np.array(sorted({ord(c) - 97 for g in state["guesses"] for c in g}), dtype=np.int64)
    return obs, decoder_labels(env.state.cipher), act


def key(state):
    return (state["source"], state["n"], state["game"], state["k"])
