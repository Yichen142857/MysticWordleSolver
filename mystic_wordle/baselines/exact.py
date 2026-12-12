"""Exact-constraint particle solver (plan §7 step 3 reference solver).

Particles are decoders that are *exactly* consistent with all feedback. Each turn:

1. Old particles are re-checked against the new feedback. Broken ones get a
   short local repair (the word-anchored moves of ParticleSolver). Those that
   still fail are dropped.
2. A CP-SAT model of the whole game (cipher, one word per target, every
   feedback constraint) is solved repeatedly within a time budget. Each solve
   adds a *coverage cut*: for every current particle p, the target words may
   not all lie in p's consistent-word sets. The next solution is therefore a
   word tuple that no particle explains yet, which yields a new decoder.
3. If the model with cuts is infeasible, the particles cover every consistent
   word tuple: the support of the posterior is complete.

Weights: a decoder restricted to the active letters (those that appear in
guesses) has posterior mass proportional to the product over targets of
consistent-word counts (uniform priors on the cipher and on words within a
length). Particles are deduplicated by that restriction and weighted by the
product. Coverage is complete once the model is infeasible. Weights can
still miss other decoders that explain the same tuples, so they are exact
only up to that.

Plain depth-first search over the cipher was tried first and was far too slow:
with a partial cipher, the green/total bounds are loose, and the tree explodes
(10M nodes without a solution at 7 guesses). CP-SAT's clause learning finds
a solution in seconds.
"""

from __future__ import annotations

import time

import numpy as np

from .agents import ParticleSolver
from .kernels import PAD

try:
    from ortools.sat.python import cp_model
    from ortools.util.python.sorted_interval_list import Domain
except ImportError:  # pragma: no cover
    cp_model = None

CP_PARAMS = dict(num_workers=1, cp_model_probing_level=0, linearization_level=0)

# Named ExactSolver settings. Explicit keyword arguments override a preset.
#   v7: the stronger solver of 2026-12-03 (results/v7-summary-2026-12-03.md),
#       wall-clock budgets: 25 s of CP-SAT per turn, 60 s on turns with no
#       consistent particle. Add cp_det / boost_det (see calibrate_cpsat.py) to
#       run it with fixed-work budgets instead.
PRESETS = {
    "v7": dict(cp_seconds=25.0, strict_support=True, n_hypotheses=4096, n_probes=10000, boost_seconds=35.0),
}


class GameModel:
    """CP-SAT model of all feedback so far. Build once per turn, add cuts, solve repeatedly."""

    def __init__(self, search, history):
        if cp_model is None:
            raise ImportError("ExactSolver needs ortools: pip install ortools")
        self.s = search
        t = search.table
        m = self.m = cp_model.CpModel()
        self.errors: list[str] = []  # solver exceptions caught by solve()
        self.det_used = 0.0   # CP-SAT deterministic time spent by solve() calls
        self.wall_used = 0.0  # CP-SAT wall-clock time spent by solve() calls
        self.c = [m.NewIntVar(0, 25, f"c{x}") for x in range(26)]  # plaintext x -> cipher letter
        m.AddAllDifferent(self.c)
        self.w = []
        self.words = []  # per target: global word indices (local index = position)
        for i, L in enumerate(search.lengths):
            words = np.arange(search.lo[i], search.hi[i])
            self.words.append(words)
            wv = m.NewIntVar(0, len(words) - 1, f"w{i}")
            tv = [m.NewIntVar(0, 25, f"t{i}_{j}") for j in range(L)]
            rows = np.column_stack([np.arange(len(words)), t.pos[words, :L]]).tolist()
            m.AddAllowedAssignments([wv] + tv, rows)
            z = [m.NewIntVar(0, 25, f"z{i}_{j}") for j in range(L)]
            for j in range(L):
                m.AddElement(tv[j], self.c, z[j])
            eq = {}

            def is_(j, a, z=z, eq=eq):
                if (j, a) not in eq:
                    b = m.NewBoolVar("")
                    m.Add(z[j] == a).OnlyEnforceIf(b)
                    m.Add(z[j] != a).OnlyEnforceIf(b.Not())
                    eq[j, a] = b
                return eq[j, a]

            for guess, fb in history:
                f = fb[i]
                if f is None:
                    continue
                gl = [ord(ch) - 97 for ch in guess]
                m.Add(sum(is_(j, gl[j]) for j in range(min(len(gl), L))) == f.green)
                terms = []
                for a in set(gl):
                    cnt = gl.count(a)
                    if cnt == 1:
                        p = m.NewBoolVar("")
                        m.AddMaxEquality(p, [is_(j, a) for j in range(L)])
                        terms.append(p)
                    else:
                        e = m.NewIntVar(0, cnt, "")
                        sv = m.NewIntVar(0, L, "")
                        m.Add(sv == sum(is_(j, a) for j in range(L)))
                        m.AddMinEquality(e, [sv, cnt])
                        terms.append(e)
                m.Add(sum(terms) == f.green + f.yellow)
            self.w.append(wv)
        # Targets are distinct words: same-length targets share a word range.
        by_range = {}
        for i in range(search.N):
            by_range.setdefault((int(search.lo[i]), int(search.hi[i])), []).append(i)
        for (lo, hi), idx in by_range.items():
            if len(idx) > 1:
                m.AddAllDifferent([self.w[i] for i in idx])
        solved_words = {int(search.lo[i]) for i in range(search.N) if search.hi[i] - search.lo[i] == 1}
        for i in range(search.N):
            if self.words[i].shape[0] > 1:
                for local in np.flatnonzero(np.isin(self.words[i], list(solved_words))):
                    m.Add(self.w[i] != int(local))

    def cut(self, p):
        """Forbid word tuples inside particle p's product of consistent-word sets."""
        s, m = self.s, self.m
        lits = []
        for i in range(s.N):
            if self.words[i].shape[0] == 1:
                continue  # solved target: every particle covers it
            local = np.flatnonzero(np.isin(self.words[i], s.candidates(p, i)))
            outside = Domain.from_values(local.tolist()).complement().intersection_with(
                Domain(0, len(self.words[i]) - 1))
            b = m.NewBoolVar("")  # b false -> w_i outside p's set
            m.AddLinearExpressionInDomain(self.w[i], outside).OnlyEnforceIf(b.Not())
            lits.append(b.Not())
        if not lits:
            m.AddBoolOr([False])  # every target solved: nothing left to find
        else:
            m.AddBoolOr(lits)

    def hint_decoder(self, d):
        """Hint only the cipher letters, from a decoder (typed -> plaintext); no word hints."""
        self.m.ClearHints()
        dinv = np.argsort(d)
        for x in range(26):
            self.m.AddHint(self.c[x], int(dinv[x]))

    def hint(self, d, t):
        self.m.ClearHints()
        dinv = np.argsort(d)
        for x in range(26):
            self.m.AddHint(self.c[x], int(dinv[x]))
        for i in range(self.s.N):
            local = np.flatnonzero(self.words[i] == t[i])
            if local.size:
                self.m.AddHint(self.w[i], int(local[0]))

    def solve_partial(self, d_partial, seconds, seed, det=None):
        """Solve with a partial decoder held fixed (CP-SAT assumptions): typed letter y with
        d_partial[y] = x >= 0 forces plaintext x to encrypt to y. Same return as solve();
        "infeasible" here only means this partial decoder cannot be completed. The fixing
        literals are cached on the model and the assumptions are cleared afterwards."""
        if not hasattr(self, "_fix"):
            self._fix = {}
        lits = []
        for y in np.flatnonzero(np.asarray(d_partial) >= 0):
            x = int(d_partial[y])
            if (x, int(y)) not in self._fix:
                b = self.m.NewBoolVar("")
                self.m.Add(self.c[x] == int(y)).OnlyEnforceIf(b)
                self._fix[x, int(y)] = b
            lits.append(self._fix[x, int(y)])
        self.m.ClearAssumptions()
        self.m.AddAssumptions(lits)
        try:
            return self.solve(seconds, seed, det=det)
        finally:
            self.m.ClearAssumptions()

    def solve(self, seconds, seed, workers=None, det=None):
        """-> (status, decoder, words); status is "found", "infeasible", "timeout" or "error".

        `seconds` is a wall-clock limit. With `det` set, the search also stops
        after `det` units of CP-SAT deterministic time (a machine-independent
        work count); with one worker and a fixed seed the result is then
        reproducible, as long as the wall-clock limit is not reached first.

        CP-SAT has been seen to raise an internal error on some models
        (IndexError: absl::btree_map::at, ortools 9.15, macOS / Python 3.14),
        always with solution hints set. On any solver exception we retry once
        without hints and with another seed; if that also fails, we return
        "error" and the caller treats it like a timeout.
        """
        t0 = time.time()
        try:
            st, solver = self._run(seconds, seed, workers, det)
        except Exception as e:  # noqa: BLE001 - CP-SAT raises plain runtime errors
            self.errors.append(f"{type(e).__name__}: {e}")
            self.m.ClearHints()
            try:
                st, solver = self._run(seconds - (time.time() - t0), seed + 1, workers, det)
            except Exception as e2:  # noqa: BLE001
                self.errors.append(f"retry {type(e2).__name__}: {e2}")
                return "error", None, None
        try:
            self.det_used += float(solver.ResponseProto().deterministic_time)
            self.wall_used += float(solver.WallTime())
        except Exception:  # noqa: BLE001 - accounting only
            pass
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cipher = np.array([solver.Value(v) for v in self.c], dtype=np.int64)
            d = np.empty(26, dtype=np.int64)
            d[cipher] = np.arange(26)
            words = np.array([self.words[i][solver.Value(self.w[i])] for i in range(self.s.N)], dtype=np.int64)
            return "found", d, words
        if st == cp_model.INFEASIBLE:
            return "infeasible", None, None
        return "timeout", None, None

    def _run(self, seconds, seed, workers=None, det=None):
        solver = cp_model.CpSolver()
        for k, v in CP_PARAMS.items():
            setattr(solver.parameters, k, v)
        if workers:
            solver.parameters.num_workers = workers
        solver.parameters.max_time_in_seconds = max(0.05, seconds)
        if det is not None:
            solver.parameters.max_deterministic_time = max(1e-3, det)
        solver.parameters.random_seed = seed
        return solver.Solve(self.m), solver


class ExactSolver(ParticleSolver):
    """ParticleSolver whose particles are exactly consistent decoders from CP-SAT.

    cp_seconds:   CP-SAT time budget per turn.
    max_particles: stop adding particles once the pool reaches this size.
    repair_moves: local-repair budget for particles broken by new feedback.
    spawn_copies, spawn_moves: after the CP-SAT phase, each consistent particle
        is copied and moved locally; copies that stay consistent and are new
        become particles. This is cheap, so it fills out each mode CP-SAT finds.
    strict_support: commit to a word early (P(solve) >= commit) only with complete
        coverage or at least `min_support` consistent particles. Off by default
        (the reported baseline); see _well_supported.
    boost_workers, boost_seconds: on a turn where no particle is consistent,
        run CP-SAT with this many workers and this many extra seconds (0 = off).
    cp_det, boost_det: fixed-work budgets. When cp_det is set, each turn's
        CP-SAT budget is cp_det units of deterministic time (plus boost_det on a
        turn with no consistent particle) instead of cp_seconds / boost_seconds,
        and the solver plays the same game identically on any machine.
        wall_cap seconds per turn remains as a safety limit; if it is ever
        reached, the turn records "wall_capped" and the run is no longer exactly
        reproducible. Not combinable with boost_workers > 1 (multi-worker search
        is not deterministic). See scripts/calibrate_cpsat.py.
    preset: a name from PRESETS (e.g. "v7"); explicit arguments override it.
    `self.complete` is True on turns where the pool provably covers every
    consistent word tuple.
    """

    name = "exact"

    def __init__(self, dictionary, known_cipher=None, preset=None, **kw):
        if preset is not None:
            if preset not in PRESETS:
                raise ValueError(f"unknown preset {preset!r}; known: {sorted(PRESETS)}")
            kw = {**PRESETS[preset], **kw}
        self.preset = preset
        self._init(dictionary, known_cipher, **kw)

    def _init(self, dictionary, known_cipher=None, cp_seconds=10.0, max_particles=64, repair_moves=20,
              spawn_copies=2, spawn_moves=10, strict_support=False, boost_workers=0, boost_seconds=0.0,
              cp_det=None, boost_det=0.0, wall_cap=600.0, **kw):
        if cp_det is not None and boost_workers and boost_workers > 1:
            raise ValueError("cp_det (fixed-work budgets) needs single-worker CP-SAT; drop boost_workers")
        kw.setdefault("n_particles", 16)
        super().__init__(dictionary, known_cipher, **kw)
        self.cp_det = cp_det
        self.boost_det = boost_det
        self.wall_cap = wall_cap
        self.strict_support = strict_support
        self.boost_workers = boost_workers
        self.boost_seconds = boost_seconds
        self.cp_seconds = cp_seconds
        self.max_particles = max_particles
        self.repair_moves = repair_moves
        self.spawn_copies = spawn_copies
        self.spawn_moves = spawn_moves

    def reset(self, obs, seed):
        super().reset(obs, seed)
        self.complete = False
        self.stats = []  # per turn: dict(particles, solves, complete, seconds)

    # -- particle pool --------------------------------------------------------

    def _keep(self, idx):
        s = self.search
        idx = np.asarray(idx, dtype=np.int64)
        for name in ("D", "T", "v", "nz", "logpi", "logw"):
            setattr(s, name, getattr(s, name)[idx].copy())

    def _add(self, d, t):
        s = self.search
        s.D = np.vstack([s.D, d[None]])
        s.T = np.vstack([s.T, t[None]])
        s.v = np.vstack([s.v, np.zeros((1, s.N), np.int64)])
        s.nz = np.vstack([s.nz, np.zeros((1, s.N), np.int64)])
        s.logpi = np.append(s.logpi, 0.0)
        s.logw = np.append(s.logw, 0.0)
        p = len(s.D) - 1
        s._refresh(p)
        return p

    def _dedup(self):
        s = self.search
        seen, keep = set(), []
        for p in range(len(s.D)):
            key = s.D[p][s.active].tobytes()
            if key not in seen:
                seen.add(key)
                keep.append(p)
        self._keep(keep)

    def _spawn(self):
        s = self.search
        base = np.flatnonzero(s.consistent())
        room = self.max_particles - len(s.D)
        if room <= 0 or len(base) == 0 or self.spawn_copies <= 0:
            return
        parents = np.repeat(base, self.spawn_copies)[:room]
        start = len(s.D)
        self._keep(np.concatenate([np.arange(start), parents]))
        new = np.arange(start, len(s.D))
        s.move(self.spawn_moves, stop_at_zero=False, which=new)
        bad = new[~s.consistent()[new]]
        if len(bad):
            s.move(self.repair_moves, stop_at_zero=True, which=bad)
        self._keep(np.flatnonzero(s.consistent()) if s.consistent().any() else np.arange(len(s.D)))
        self._dedup()

    def _update(self, obs):
        s = self.search
        if s.known:
            s.sync(obs)
            s._refresh_all()
            return
        t0 = time.time()
        if not s.sync(obs):
            return
        s._refresh_all()
        bad = np.flatnonzero(~s.consistent())
        if len(bad):
            s.move(self.repair_moves, stop_at_zero=True, which=bad)
        ok = np.flatnonzero(s.consistent())
        fallback = None
        if len(ok) == 0:
            fallback = int(np.argmin(s.v.sum(1)))
        self._keep(ok if len(ok) else [fallback])
        self._dedup()

        solves, self.complete = 0, False
        model = None
        wall_capped = False
        if s.K > 0:
            model = GameModel(s, obs["history"])
            if len(ok):
                for p in range(len(s.D)):
                    model.cut(p)
            self._before_search(model, obs)  # hook (no-op here; GuidedSolver seeds decoders)
            det_mode = self.cp_det is not None
            deadline = t0 + (self.wall_cap if det_mode else self.cp_seconds)
            det_budget = self._turn_det(obs, ok) if det_mode else None  # hook (v7: cp_det every turn)
            boosted = False
            while len(s.D) < self.max_particles or not s.consistent().any():
                workers = None
                if not s.consistent().any() and (self.boost_workers or self.boost_seconds or self.boost_det):
                    # No decoder fits yet: probes chosen now would rest on broken
                    # particles, so spend extra effort on this one search. The boost
                    # is applied before the time check, so a slow repair step cannot
                    # use up the turn before the boosted search starts.
                    workers = None if det_mode else (self.boost_workers or None)
                    if not boosted:
                        if det_mode:
                            det_budget += self.boost_det
                        else:
                            deadline += self.boost_seconds
                        boosted = True
                left = deadline - time.time()
                if left <= 0:
                    if det_mode:
                        wall_capped = True
                    break
                det_left = None
                if det_mode:
                    det_left = det_budget - model.det_used
                    if det_left <= 1e-3:
                        break
                h = int(self.rng.integers(len(s.D)))
                self._hint(model, h)
                status, d, words = model.solve(left, int(self.rng.integers(2 ** 31)), workers, det_left)
                solves += 1
                if status == "infeasible":
                    self.complete = True
                    break
                if status in ("timeout", "error"):
                    break
                if not s.consistent().any():
                    self._keep([])  # drop the inconsistent fallback
                # Random images for letters no guess has used yet (they do not
                # affect consistency, but they matter for new probe letters).
                free = np.setdiff1d(np.arange(26), s.active)
                if free.size:
                    d[free] = d[free][self.rng.permutation(free.size)]
                p = self._add(d, words)
                assert s.consistent()[p], "CP-SAT solution failed the kernel check"
                model.cut(p)
        self._spawn()
        s.logw = s.logpi.copy()  # weight = sum_i log nz_i for consistent particles
        turn = dict(K=s.K, particles=len(s.D), consistent=int(s.consistent().sum()),
                    solves=solves, complete=self.complete, seconds=round(time.time() - t0, 2))
        if model is not None:
            turn["cp_det"] = round(model.det_used, 3)    # CP-SAT deterministic time this turn
            turn["cp_wall"] = round(model.wall_used, 3)  # CP-SAT wall-clock time this turn
            if model.errors:
                turn["solver_errors"] = model.errors
        if wall_capped:
            turn["wall_capped"] = True
        if getattr(self, "_guide_info", None) is not None:
            turn["guide"] = self._guide_info
            self._guide_info = None
        if getattr(self, "_turn_extra", None):
            turn.update(self._turn_extra)
            self._turn_extra = None
        self.stats.append(turn)

    # Hooks for subclasses (baselines/guided.py). v7 behavior is unchanged: the random
    # stream is drawn exactly as before.
    def _before_search(self, model, obs):
        pass

    def _hint(self, model, h):
        s = self.search
        model.hint(s.D[h], s.T[h])

    def _turn_det(self, obs, ok):
        """This turn's CP-SAT budget (deterministic units) before any boost; `ok` = consistent
        particles at the start of the turn, after repair. v7-det: the same cp_det every turn."""
        return self.cp_det

    def _well_supported(self):
        # With complete coverage the posterior support is known, so trust it.
        if self.complete:
            return True
        if self.strict_support and not self.search.known:
            # The base rule accepts min(min_support, pool size) particles, so a
            # pool that CP-SAT filled with one decoder before the deadline
            # counts as well supported and commits at P(solve) = 1.
            return int(self.search.consistent().sum()) >= self.min_support
        return super()._well_supported()


def alternative_exists(table, obs, targets, seconds=60.0, seed=0, det=None):
    """Identifiability check for a finished (or ongoing) game.

    Is there a word tuple other than the true one that is consistent with all
    feedback in `obs` under some cipher? Solved targets are fixed. Returns
    True (ambiguous), False (the feedback pins the targets down) or None (no
    answer within `seconds`, or within `det` units of CP-SAT deterministic time
    if given; a deterministic limit makes the answer machine-independent). This measures the information the guesses
    gathered, independent of how well an agent used it.
    """
    from .search import CipherSearch

    s = CipherSearch(table, obs, 1, np.random.default_rng(seed))
    s.sync(obs)
    model = GameModel(s, obs["history"])
    lits = []
    for i, t in enumerate(targets):
        if model.words[i].shape[0] == 1:
            continue
        local = int(np.flatnonzero(model.words[i] == table.index[t])[0])
        b = model.m.NewBoolVar("")
        model.m.Add(model.w[i] != local).OnlyEnforceIf(b)
        lits.append(b)
    if not lits:
        return False
    model.m.AddBoolOr(lits)
    status, _, _ = model.solve(seconds, seed, det=det)
    return {"found": True, "infeasible": False, "timeout": None, "error": None}[status]
