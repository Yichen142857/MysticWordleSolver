"""Beam search over partial decoders, guided by a conditional predictor.

State: a partial decoder (typed letter -> plaintext letter for some active letters)
with a score (sum of log predicted probabilities of its choices). Each round, the
predictor is asked about every state in the beam at once; each state fixes its
most confident open letter, branching on the `branch` most likely free plaintext
letters; children that leave some target without a viable dictionary word are
pruned (constraints.Constraints, exact once every active letter is fixed); the
best `beam` children by score go on. A state with every active letter fixed and
distinct viable words for same-length targets is an exactly consistent decoder.

Letters no guess has used do not affect consistency; `full_decoder` gives them
random free plaintext letters, as v7 does.
"""

from __future__ import annotations

import time

import numpy as np

from .constraints import Constraints

A = 26


def guided_search(obs, predictor, lex, beam=8, branch=3, max_rounds=None, seconds=None, max_solutions=4,
                  stop_frac=1.0):
    """-> dict(found=[(decoder (26,) with -1 on inactive letters, viable masks per target)],
    partials=[(score, partial decoder)] best first, rounds, calls, seconds, pruned, depth_reached).

    stop_frac < 1: stop once the beam has fixed that share of the active letters and return the
    beam as `partials`, for an exact solver to complete (the guide is sharpest once some
    letters are fixed, CP-SAT's propagation is best at finishing)."""
    t0 = time.time()
    C = Constraints(obs, lex)
    act = C.active
    out = dict(found=[], partials=[], rounds=0, calls=0, pruned=0, depth_reached=0, seconds=0.0)
    if act.size == 0:
        return out
    d0 = np.full(A, -1, dtype=np.int64)
    if (C.viable_counts(d0) == 0).any():
        out["seconds"] = round(time.time() - t0, 3)
        return out
    states = [(0.0, d0)]
    seen = set()
    while states:
        if max_rounds is not None and out["rounds"] >= max_rounds:
            break
        if seconds is not None and time.time() - t0 > seconds:
            break
        out["rounds"] += 1
        qs = predictor.predict(obs, [d for _, d in states])
        out["calls"] += len(states)
        children = []
        for (lp, d), q in zip(states, qs):
            open_ = [x for x in act if d[x] < 0]
            taken = np.zeros(A, dtype=bool)
            taken[d[d >= 0]] = True
            qo = q[open_][:, ~taken]
            free = np.flatnonzero(~taken)
            r = int(np.argmax(qo.max(1)))
            x = open_[r]
            for j in np.argsort(-qo[r], kind="stable")[:branch]:
                y = int(free[j])
                d2 = d.copy()
                d2[x] = y
                key = d2.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if (C.viable_counts(d2) == 0).any():
                    out["pruned"] += 1
                    continue
                children.append((lp + float(np.log(max(qo[r, j], 1e-12))), d2))
        if not children:
            break
        depth = int((children[0][1][act] >= 0).sum())
        out["depth_reached"] = max(out["depth_reached"], depth)
        done = [c for c in children if (c[1][act] >= 0).all()]
        for lp, d in sorted(done, key=lambda c: -c[0]):
            masks = [C.viable(d, u) for u in range(C.n)]
            if all(m.any() for m in masks) and C.distinct_ok(masks):
                out["found"].append((d, masks))
                if len(out["found"]) >= max_solutions:
                    break
        if len(out["found"]) >= max_solutions:
            break
        rest = [c for c in children if not (c[1][act] >= 0).all()]
        states = sorted(rest, key=lambda c: -c[0])[:beam]
        if stop_frac < 1.0 and states and depth >= int(np.ceil(stop_frac * act.size)):
            out["partials"] = states
            break
        out["partials"] = states  # the deepest beam so far, if the search stops early
    out["seconds"] = round(time.time() - t0, 3)
    return out


def full_decoder(d, rng):
    """Complete a decoder: letters left at -1 get the free plaintext letters in random order."""
    d = d.copy()
    free_y = np.setdiff1d(np.arange(A), d[d >= 0])
    open_x = np.flatnonzero(d < 0)
    d[open_x] = free_y[rng.permutation(len(free_y))][: len(open_x)]
    return d


def pick_words(masks, lengths, lex):
    """Distinct viable words for the targets (greedy, fewest options first) -> list of word strings."""
    order = sorted(range(len(masks)), key=lambda u: masks[u].sum())
    used, words = set(), [None] * len(masks)
    for u in order:
        ws = lex.words(lengths[u])
        for i in np.flatnonzero(masks[u]):
            if ws[i] not in used:
                used.add(ws[i])
                words[u] = ws[i]
                break
    return words


def confident_partial(obs, predictor, lex, tau=0.9, max_rounds=12):
    """Fix only confident letters, letting each round's fixes sharpen the next prediction.

    Each round: predict given the letters fixed so far; every open active letter whose most likely
    free plaintext letter has probability >= tau is fixed to it (most confident first, one-to-one,
    skipping any that would leave a target without a viable word). Stops when a round adds nothing.
    -> dict(d=partial decoder (26,), q0=the first prediction (26, 26), rounds, fixed=count)."""
    C = Constraints(obs, lex)
    act = C.active
    d = np.full(A, -1, dtype=np.int64)
    q0, rounds = None, 0
    while rounds < max_rounds:
        q = predictor.predict(obs, [d])[0]
        rounds += 1
        if q0 is None:
            q0 = q
        used = set(d[d >= 0].tolist())
        cand = []
        for x in act:
            if d[x] >= 0:
                continue
            row = q[x].copy()
            row[list(used)] = 0.0
            y = int(np.argmax(row))
            if row[y] >= tau:
                cand.append((float(row[y]), int(x), y))
        added = 0
        for p, x, y in sorted(cand, reverse=True):
            if y in used:
                continue
            d2 = d.copy()
            d2[x] = y
            if (C.viable_counts(d2) == 0).any():
                continue
            d = d2
            used.add(y)
            added += 1
        if added == 0:
            break
    return {"d": d, "q0": q0, "rounds": rounds, "fixed": int((d[act] >= 0).sum()) if act.size else 0}
