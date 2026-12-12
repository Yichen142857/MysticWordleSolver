"""Guidance benchmark on real v7 states where no decoder fits (README: direction 1, step 1 gate).

  python scripts/bench_guide.py --runs results/hard-track/val-hard-exact-v7det-decisions.jsonl \
      --guides lmf0 models/guide-v1.pt --modes hint partial --workers 4 --out results/guidance/bench.jsonl
  python scripts/bench_guide.py --summarize results/guidance/bench.jsonl

States: every turn of the given runs (val games played with --record-decisions)
whose decision record says v7 ended the turn with no consistent decoder. Each state
is rebuilt by replaying the game's guesses, then searched from scratch with the same
CP-SAT deterministic budget (--det, default 132.7 = v7-det's cp_det + boost_det):

  plain:   CP-SAT started from a random decoder hint (as v7 does on such turns);
  hint:    CP-SAT started from the guide's most likely decoder;
  partial: the guide's beam fixes --frac of the active letters, CP-SAT completes the
           partial decoders best first within the same budget.
  confident: fix only letters the guide gives probability >= --tau, re-predicting after
           each round of fixes (search.confident_partial); CP-SAT completes them with
           --conf-share of the budget, then falls back to a hint with the rest.

Recorded per state and method: found (a consistent decoder), true (it equals the
true decoder on the active letters), CP-SAT work used, guide seconds. The summary
pairs every method with plain on the same states.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mystic_wordle import CipherSampler, Dictionary, TargetSampler, WordleEnv  # noqa: E402

_W = {}


from mystic_wordle.guidance.replay import key, replay, states_from  # noqa: E402,F401


def _init(cfg):
    import torch
    torch.set_num_threads(1)
    from mystic_wordle.baselines.search import WordTable
    from mystic_wordle.guidance.constraints import Lexicon
    from mystic_wordle.guidance.predictors import make_predictor
    d = Dictionary.load()
    words = sorted(d.targets)
    _W.update(cfg=cfg, d=d, table=WordTable(d.targets), lex=Lexicon(words),
              env=WordleEnv(d, TargetSampler(d.target_pool(cfg["split"])), CipherSampler("random"),
                            budget_fn=lambda n: 64),
              preds={g: make_predictor(g, words, cfg["device"]) for g in cfg["guides"]})


def _model(obs):
    from mystic_wordle.baselines.exact import GameModel
    from mystic_wordle.baselines.search import CipherSearch
    s = CipherSearch(_W["table"], obs, 1, np.random.default_rng(0))
    s.sync(obs)
    return s, GameModel(s, obs["history"])


def _run(state):
    from mystic_wordle.guidance.search import guided_search
    from mystic_wordle.mapping.data import assign, decoder_labels
    from mystic_wordle.guidance.search import confident_partial
    cfg, env = _W["cfg"], _W["env"]
    rb = replay(env, state)
    if rb is None:
        return {**{k: state[k] for k in ("source", "n", "game", "k")}, "error": "replay targets differ (wrong --split?)"}
    obs, truth, act = rb
    det = cfg["det"]

    def res(st, d, model, t0, extra=None):
        found = st == "found"
        return {"found": found, "true": bool(found and (d[act] == truth[act]).all()),
                "cp_det": round(model.det_used, 3), "seconds": round(time.time() - t0, 3), **(extra or {})}

    out = {k: state[k] for k in ("source", "n", "game", "k")}
    out["active"] = int(act.size)
    if not cfg["no_plain"]:
        t0 = time.time()
        s, m = _model(obs)
        m.hint(s.D[0], s.T[0])
        st, d, _ = m.solve(cfg["wall"], 0, det=det)
        out["plain"] = res(st, d, m, t0)
    for g, pred in _W["preds"].items():
        for mode in cfg["modes"]:
            t0 = time.time()
            s, m = _model(obs)
            if mode == "confident":
                r = confident_partial(obs, pred, _W["lex"], tau=cfg["tau"])
                mask = np.zeros(26, dtype=bool)
                mask[act] = True
                tg = time.time() - t0
                fixed = [x for x in act if r["d"][x] >= 0]
                st, d = "timeout", None
                if fixed:
                    st, d, _ = m.solve_partial(r["d"], cfg["wall"], 0, det=det * cfg["conf_share"])
                if st != "found":  # fall back to a hint with the rest of the budget
                    m.hint_decoder(assign(r["q0"], mask))
                    st, d, _ = m.solve(cfg["wall"], 0, det=max(det - m.det_used, 1e-3))
                out[f"{g}|confident{cfg['tau']}"] = res(st, d, m, t0, {
                    "guide_seconds": round(tg, 3), "fixed": len(fixed),
                    "fixed_right": bool(fixed) and all(r["d"][x] == truth[x] for x in fixed)})
            elif mode == "hint":
                q = pred.predict(obs, [np.full(26, -1, dtype=np.int64)])[0]
                mask = np.zeros(26, dtype=bool)
                mask[act] = True
                tg = time.time() - t0
                m.hint_decoder(assign(q, mask))
                st, d, _ = m.solve(cfg["wall"], 0, det=det)
                out[f"{g}|hint"] = res(st, d, m, t0, {"guide_seconds": round(tg, 3)})
            else:
                r = guided_search(obs, pred, _W["lex"], beam=cfg["beam"], branch=cfg["branch"], stop_frac=cfg["frac"])
                tg = time.time() - t0
                st, d, tries = "timeout", None, 0
                for _, dp in r["partials"]:
                    left = det - m.det_used
                    if left <= 1e-3:
                        break
                    tries += 1
                    st, d, _ = m.solve_partial(dp, cfg["wall"], 0, det=left)
                    if st == "found":
                        break
                out[f"{g}|partial"] = res(st, d, m, t0, {"guide_seconds": round(tg, 3), "tries": tries,
                                                        "partials": len(r["partials"])})
    return out


def summarize(paths):
    """Merge rows of the same state across files (e.g. plain from one run, new modes from another)."""
    merged = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            merged.setdefault(key(r), {}).update(r)
    rows = [r for r in merged.values() if "plain" in r]
    if not rows:
        print("no rows with a plain result")
        return
    methods = sorted({k for r in rows for k in r if isinstance(r[k], dict)}, key=lambda m: (m != "plain", m))
    print(f"{len(rows)} states (v7-det had no consistent decoder after its turn)\n")
    print("| method | found | true decoder | mean CP-SAT work | mean guide s | found only by method | only by plain |")
    print("|---|---|---|---|---|---|---|")
    for mth in methods:
        rs = [r for r in rows if mth in r]
        f = sum(r[mth]["found"] for r in rs)
        tr = sum(r[mth]["true"] for r in rs)
        cd = np.mean([r[mth]["cp_det"] for r in rs])
        gs = np.mean([r[mth].get("guide_seconds", 0.0) for r in rs])
        a = sum(r[mth]["found"] and not r["plain"]["found"] for r in rs)
        b = sum(r["plain"]["found"] and not r[mth]["found"] for r in rs)
        print(f"| {mth} | {f}/{len(rs)} | {tr}/{len(rs)} | {cd:.1f} | {gs:.2f} | {a} | {b} |")
    for mth in methods:
        rs = [r for r in rows if mth in r and "fixed" in r[mth]]
        if rs:
            fx = [r[mth]["fixed"] for r in rs]
            ok = sum(r[mth]["fixed_right"] for r in rs if r[mth]["fixed"])
            print(f"{mth}: letters fixed per state {np.mean(fx):.1f}; states with fixes {sum(x > 0 for x in fx)}, "
                  f"all fixed letters right in {ok}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[str(ROOT / "results/hard-track/val-hard-exact-v7det-decisions.jsonl")])
    ap.add_argument("--split", default="val")
    ap.add_argument("--guides", nargs="+", default=["lmf0"], help="meanfield, lmf0 (untrained network) or a .pt file")
    ap.add_argument("--modes", nargs="+", default=["hint", "partial"], choices=["hint", "partial", "confident"])
    ap.add_argument("--tau", type=float, default=0.9, help="confident mode: fix letters at or above this probability")
    ap.add_argument("--conf-share", type=float, default=0.5,
                    help="confident mode: share of the budget for completing the fixed letters (rest: hint)")
    ap.add_argument("--no-plain", action="store_true", help="skip plain CP-SAT (already in another --out file)")
    ap.add_argument("--det", type=float, default=132.7)
    ap.add_argument("--wall", type=float, default=900.0, help="wall-clock safety cap per CP-SAT call (s)")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--branch", type=int, default=3)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="at most this many states, spread over the runs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "guidance" / "bench.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summarize", nargs="+")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    states = states_from(args.runs, args.limit)
    done = set()
    if args.resume and args.out.exists():
        done = {key(r) for r in map(json.loads, args.out.read_text().splitlines())}
    todo = [s for s in states if key(s) not in done]
    print(f"{len(states)} states, {len(todo)} to run", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in ("split", "guides", "modes", "det", "wall", "beam", "branch", "frac", "device",
                                         "tau", "conf_share", "no_plain")}
    with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool, args.out.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} states", flush=True)
    summarize([args.out])


if __name__ == "__main__":
    main()
