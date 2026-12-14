"""Label every candidate of recorded v7 decisions with the privileged label (mystic_wordle/privileged.py).

Input: result files from evaluate.py --record-decisions with the exact solver run
with "full_candidates": true, so each decision keeps its candidate set ("cands")
and context ("ctx"). Each game is replayed from its seed and targets, which
gives the hidden cipher. Labelled states: probe turns before complete coverage
(the turns privrank acts on).

Per state, CP-SAT first looks for consistent decoders other than the truth
(--cp-det units of work, fixed, so labels are reproducible); then every
candidate gets [label, log mass of the truth, alive one-swap variants,
log(1 + alternatives' mass), solves]. Lower label = more useful guess.

  python scripts/label_probes.py 'results/privrank/demos-*.jsonl' --out results/privrank/labels-s0.jsonl \
      --shard 0 --shards 10 --workers 4 --resume

Output: one JSON line per labelled state, then a {"game_done": ...} line per game
(--resume skips finished games). Games are assigned to shards by their position
in the sorted input, so shards never overlap.
"""

from __future__ import annotations

import argparse
import glob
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

from mystic_wordle import Dictionary, WordleEnv  # noqa: E402
from mystic_wordle.privileged import ProbeLabeler, find_alternatives, make_alt_finder  # noqa: E402

_W: dict = {}


def _init(cfg):
    d = Dictionary.load(zipf_threshold=cfg["zipf"])
    _W["dict"] = d
    _W["finder"] = make_alt_finder(d, cp_det=cfg["cp_det"])
    _W["cfg"] = cfg


def game_key(src, r):
    return [src, r["n"], r["game"], r["seed"]]


def label_game(job):
    src, r = job
    try:
        return _label_game(src, r)
    except Exception:
        import traceback
        tb = traceback.format_exc()
        print(f"ERROR {src} n={r['n']} game={r['game']}:\n{tb}", file=sys.stderr, flush=True)
        return [{"game_done": game_key(src, r), "error": tb}]


def _label_game(src, r):
    cfg, d, finder = _W["cfg"], _W["dict"], _W["finder"]
    env = WordleEnv(d, budget_fn=lambda n, b=r["budget"]: b)
    obs, _ = env.reset(r["seed"], targets=r["targets"])
    cipher, targets = env.state.cipher, env.state.targets
    G, D = r["guess_list"], r["decisions"]
    out = []
    for k, g in enumerate(G):
        dec = D[k] if k < len(D) else None
        if (dec and "cands" in dec and dec.get("mode") == "probe"
                and (cfg["include_complete"] or not dec["ctx"]["complete"])):
            t0 = time.time()
            alts = find_alternatives(finder, obs, cipher, targets, seed=(r["seed"] * 31 + k) % (2 ** 31))
            lab = ProbeLabeler(finder.targets, obs, cipher, targets, alts=alts, n_fill=cfg["n_fill"],
                               seed=r["seed"] + k)
            state = lab.state()
            labels = [list(lab.label(c[0])) for c in dec["cands"]]
            out.append({"src": src, "n": r["n"], "game": r["game"], "seed": r["seed"], "k": k,
                        "hist": G[:k], "cands": dec["cands"], "ctx": dec["ctx"],
                        "expert": dec.get("expert_guess", dec["guess"]), "played": g,
                        "poolfeat": dec.get("poolfeat"),
                        "state": list(state), "lab": labels, "n_alts": int(len(alts)),
                        "won": r["won"], "seconds": round(time.time() - t0, 2)})
        obs, *_ = env.step(g)
    if env.state.won != r["won"] or [h.guess for h in env.state.history] != G:
        raise AssertionError("replay does not reproduce the recorded game (wrong dictionary or budget?)")
    out.append({"game_done": game_key(src, r), "states": len(out)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demos", nargs="+", help="result files or quoted globs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cp-det", type=float, default=30.0, help="CP-SAT work per state for the alternatives")
    ap.add_argument("--n-fill", type=int, default=4, help="random completions of unused letters per alternative")
    ap.add_argument("--include-complete", action="store_true", help="also label turns with complete coverage")
    ap.add_argument("--zipf", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=None, help="at most this many games (smoke tests)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    paths = sorted({p for spec in args.demos for p in (glob.glob(spec) or [spec])})
    games = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r and r.get("decisions"):
                    games.append((Path(p).name, r))
    games = [g for i, g in enumerate(games) if i % args.shards == args.shard]
    if args.limit:
        games = games[:args.limit]
    done = set()
    mode = "w"
    if args.resume and args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if "game_done" in row and "error" not in row:
                    done.add(tuple(row["game_done"]))
        mode = "a"
    jobs = [g for g in games if tuple(game_key(*g)) not in done]
    print(f"{len(paths)} files, shard {args.shard}/{args.shards}: {len(games)} games, {len(jobs)} to label",
          flush=True)
    cfg = {"zipf": args.zipf, "cp_det": args.cp_det, "n_fill": args.n_fill,
           "include_complete": args.include_complete}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0, n_states, n_games = time.time(), 0, 0
    with open(args.out, mode) as f:
        if args.workers > 1:
            pool = Pool(args.workers, initializer=_init, initargs=(cfg,))
            it = pool.imap_unordered(label_game, jobs)
        else:
            _init(cfg)
            pool, it = None, map(label_game, jobs)
        for rows in it:
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            n_games += 1
            n_states += sum("lab" in row for row in rows)
            print(f"{n_games}/{len(jobs)} games, {n_states} states, {time.time() - t0:.0f}s", flush=True)
        if pool is not None:
            pool.close()
            pool.join()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
