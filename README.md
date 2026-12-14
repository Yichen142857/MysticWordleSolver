# MysticWordleSolver: Cipher Wordle Multi-Target Solver Plan

## 1. Problem

Each game has N hidden target words (N = 4 to 8) and a hidden letter cipher (a random permutation of a–z). The agent guesses plaintext dictionary words. Feedback is computed against the **ciphered** targets, so the agent must infer the cipher and the targets together from count-based feedback.

Equivalent view: since a bijection preserves matches, `score(g, c(t)) = score(c⁻¹(g), t)`. The game is multi-target count-feedback Wordle in which every guess passes through an unknown cipher before scoring. The agent chooses its words, but not the letters it is actually probing.

## 2. Rules

- **Targets:** N distinct words from the target list (section 5), N uniform over {4..8}.
- **Budget:** two tracks, `BUDGET_TRACKS` in `mystic_wordle/game.py`:
  - **Standard, B(N) = N + 16**, set by the budget study (section 10). The exact solver wins 84% at 10 s of CP-SAT per turn, and v7 about 97%.
  - **Hard, B(N) = N + 12**, chosen on 2026-12-03 on the val pool from v7 alone, before any model was trained or tuned against it. v7 wins 69% (estimated) and 70% (measured, 100 val games), leaving room for a better policy. Use `evaluate.py --track hard`.
- **Cipher:** uniform permutation of a–z, one per game, shared by all targets. Applied to **targets only**. Applying it to guesses too would cancel its effect on feedback.
- **Valid guess:** word in the guess dictionary, length 5–10, lowercase a–z. Test-pool words are allowed.
- **Invalid guess:** rejected. No feedback, no budget cost, not in history. Logged.
- **Rejection cap:** after R_max rejections in one game, the game ends as a loss. This guarantees termination, since rejections cost no budget.
- **Repeated guess:** allowed. Costs budget and returns normal feedback.
- **Solve:** guess equals the plaintext target. The target is marked solved, reported explicitly, and no longer scored. The solving guess still returns its feedback pair. It is generally not all green, because feedback is computed against the ciphered target.
- **Win:** all N solved within budget, including a solve on the last guess. **Loss:** budget or rejection cap runs out first.
- **Agent sees:** N, target lengths, budget left, rejections left, solved flags, and the guess history with per-target feedback. **Never sees** the cipher or the targets.

## 3. Feedback

Feedback is a pair of counts per target, (green, yellow), with no per-position colors. For each target, compare guess g with ciphered target c(t):

1. **Green:** positions 1..min(L_g, L_t) where letters match. Mark both used.
2. **Yellow:** multiset-match the unused guess letters against the unused target letters. Each count is one yellow.

Invariant: green + yellow = size of the multiset intersection of g and c(t).

Example: target `stone`, cipher swaps t↔e, so c(`stone`) = `seont`. Guess `sheets` gives **(2 green, 1 yellow)**. Without the cipher it would be (1, 2).

## 4. Reward

| Event | Reward |
|---|---|
| Target newly solved | +1 |
| Win (all N solved) | +2 bonus |
| Valid guess | −0.02 |
| Rejected guess | −0.1 |

Solves dominate: one solve is worth 50 guesses. Rejections are free in budget, so their penalty is larger than a guess's cost. Rejections can only happen for text-generating policies. Index-based policies always pick a valid word. The reward is for training only. Evaluation uses solve metrics.

## 5. Data

- **Guess dictionary:** words of length 5–10, lowercase a–z, no duplicates, no proper nouns or abbreviations. Can be large.
- **Target list:** the subset of the guess dictionary above a word-frequency threshold. Obscure targets flatten the prior and make cryptogram solutions ambiguous.
- Record counts per length group for both lists.
- **Splits:** train, validation, and test pools drawn from the target list. Evaluation targets come only from the test pool. Guesses use the full guess dictionary.
- **Priors:** every method uses the same prior, the full target list with the target weights. No method may use split membership. A prior restricted to the train pool can never solve test games, and one restricted to the test pool leaks.
- **Target weights:** per-word weight by length group, so rare lengths appear often enough. The same formula is used in every split.

**Final settings (frozen; `data/manifest.json` records them with counts and checksums):**

| Setting | Value | Why |
|---|---|---|
| Guess dictionary | all 120,572 ENABLE words of length 5–10 | public domain, no proper nouns or abbreviations |
| Target list | guess words with Zipf frequency ≥ 3.0: 17,724 words, 1,952–3,649 per length | common words; every budget and baseline result uses this list |
| Pools | train / val / test = 80 / 10 / 10 % per length, seed 0: 14,179 / 1,772 / 1,773 words | stratified, so every length is in every pool |
| Target weights | equal probability per length group, uniform within a group | short targets are the hardest (exact solver: 86% at 5 letters vs 97% at 10) and stay well represented |

- **Frozen pools:** the pools are stored as `data/splits/{train,val,test}.txt` and `Dictionary.target_pool(name)` reads them. Changes to numpy or to the split code cannot move words between pools. The frozen files match the split every earlier run used: all 2,700 target draws from the budget runs fall inside the frozen test pool.
- **Pool use:** train for training data and demonstrations, val for every tuning decision from now on, test only for final evaluations. The budget study used the test pool, before this rule was in place. Other settings (`Dictionary.load(zipf_threshold=...)`, other seeds or ratios) are computed on the fly. They change the difficulty, so the budget study would have to be redone for them.
- `python scripts/freeze_data.py --check` verifies the files against `words.tsv` and the manifest.

## 6. Build

- **Components:** `Dictionary`, `CipherSampler`, `TargetSampler`, `FeedbackScorer` (pure function `score(guess, ciphered_target)`), `GameState`, and `WordleEnv` (`reset(seed)`, `step(guess)`, Gym-style).
- **Practices:** seedable RNG. `step` validates the guess first. `Dictionary` is loaded from a file, so a draft word list can be swapped for the final one without code changes.
- **Tests:**
  - Cipher is a bijection.
  - Identity cipher matches green/yellow counts derived from standard Wordle coloring on hand-checked equal-length cases, including repeated letters.
  - Unequal-length cases match hand-computed counts.
  - green + yellow equals the multiset intersection size (property test).
  - `score(g, c(t)) == score(c⁻¹(g), t)` for random ciphers (property test).
  - A non-identity cipher changes feedback in at least one case.
  - Plaintext match marks solved, and solved targets get no later feedback.
  - Solving the last target on the last guess is a win.
  - Targets are distinct for N = 4..8.
  - Rejected guesses change nothing except the rejection count. The game ends at R_max.
  - Budget starts at B(N) and ends at 0.
  - `reset(seed)` is deterministic.

## 7. Plan

1. **Spec:** resolve the open items in section 9 that block code (N range, one cipher per game, R_max).
2. **Core logic:** `FeedbackScorer`, `CipherSampler`, `GameState`, and `WordleEnv` against a draft word list. Pass the tests.
3. **Reference solver and solvability study:** build the particle solver below and run it for N = 4..8, with and without the cipher, over a range of budgets. Set B(N) as the smallest budget at which the solver reaches the target solve rate. The result is a lower bound: a low rate may reflect solver weakness, not missing information. To separate the two, also run the exact identifiability check (section 8). It asks whether the feedback from a game's guesses leaves only the true target tuple, which does not depend on how well the agent uses that feedback.
4. **Data:** finalize the guess dictionary and target list, then set the frequency threshold, splits, and weights, informed by step 3.
5. **Baselines:**
   - Random dictionary guesser (the floor).
   - Consistent guesser: guess a target-list word consistent with all feedback so far under some cipher consistent with that feedback.
   - Exact solver (`ExactSolver`): the particle solver with particles that are *exactly* consistent. A CP-SAT model of the whole game (cipher, one word per target, all feedback) generates them. Coverage cuts force each new solution outside every current particle's consistent-word product. If the model becomes infeasible, the particles cover the whole posterior support.
   - Particle solver over (cipher, targets), from step 3. Each particle is a decoder (the inverse cipher) plus one working word per target. Weights use the decoder alone, with targets summed out exactly: for a given decoder, each target's consistent words can be counted directly. Feedback is deterministic, so 0/1 reweighting alone collapses, and plain cipher-swap MCMC stalls after about 7 guesses. Rejuvenation therefore moves through word space: replace one target's working word, refit the decoder to the new words by transposition Metropolis (cheap, since only N words are scored), and accept on the total violation. Choose guesses by expected information gain over hypotheses drawn from the particles, plus a bonus for likely solves.
6. **Learned model:**
   - Score each dictionary word from its letters with a shared character-level encoder, not with per-index weights. Otherwise the policy learns that test-pool words never win.
   - Warm-start with behavior cloning or DAgger from the particle solver, since a random policy almost never earns a solve reward.
   - Curriculum: identity cipher, small N, smaller dictionary, and larger budget first.
   - Fine-tune with PPO. Mask already-guessed words.
   - Try an LM-based policy later. This is where rejections and R_max matter.
   - **Done (2026-12-01), differently from this plan:** behavior cloning over the whole dictionary failed, so the learned agent became a reranker over the exact solver's candidates, trained by cloning and then fine-tuned with REINFORCE instead of PPO. DAgger, the curriculum and the LM policy were not tried. Details in section 10, "Learned model".
7. **Evaluate and ablate:** sections 8 and 9.
8. **Write-up.**

The core difficulty is cipher inference. Track it separately from target identification where possible (section 8).

## 8. Evaluation

- Held-out test-pool targets, fixed seeds shared across methods, paired comparisons. Choose the number of games per N so CIs stay useful when solve rates are near 0.
- Report by N and by length group. Metrics: full solve rate, per-target solve rate, guesses used, and rejection rate (text policies only). Include confidence intervals.
- **Identifiability:** after the first B − N guesses, and at the end, is any word tuple other than the true one consistent with all feedback under some cipher? It is checked exactly with CP-SAT and recorded as unique, ambiguous, or unknown on timeout. "Unique after B − N" means an agent with perfect inference could have won with that game's guesses.
- **Cipher-inference metric:** per step, the fraction of target letters whose cipher mapping is correct under the method's best estimate. Letters absent from the targets never affect feedback and are excluded. Read directly from the particle solver. For the learned model, use a trained probe.
- Compare random, consistent guesser, particle solver, and learned model, each with the random cipher and the identity cipher.

## 9. Ablations and Open Items

| Ablation | Purpose |
|---|---|
| Identity cipher (train and test) | Cost of the cipher, for both the particle solver and the learned model |
| Match total only (merge green and yellow) | Value of positional information |
| Per-position colors | Upper reference for feedback richness |
| Fixed cipher across games | Memorizing vs. inferring |
| Varying N and budget | Difficulty scaling |
| Hidden target lengths (future) | Need for length information |

**Resolved:**

- N uniform over {4..8}, one cipher per game.
- R_max = 20.
- Budget B(N) = N + 16: the exact solver wins 84% of games (50 games per N, test pool, 10 s of CP-SAT per turn), with room for a learned agent above and learning signal below. With 25 s per turn, the setting of every learned-model comparison, it wins 90% (224/250 on both val and test). The stronger v7 solver (2026-12-03, see "Stronger exact solver" in section 10) wins about 97% at the same budget: 96.8% on val and 97.0% on test, pooled over two runs of the same games.
- Hard track B(N) = N + 12: chosen on val from v7 alone before any model work. v7 with fixed-work budgets (v7-det) wins 70% (section 10, "Hard-track results").
- Data: Zipf ≥ 3.0 targets, 80/10/10 pools per length (seed 0, frozen), equal length weights (section 5).

**Open:** a model that beats v7-det on the hard track (plan at the end of section 10). The learned models built so far (plain clone, reranker, RL) do not beat the exact solver. Also remaining: the ablations in the table above (identity cipher is done for the exact solver and the reranker) and the write-up.

## 10. Code

Status: plan steps 1–6 are done: spec, data (final and frozen), environment, solvability and budget study, algorithmic baselines, and the learned model. The game's budget is B = N + 16 (standard track), plus a hard track at N + 12 where v7-det wins 74.8% (250 val games). The tests pass (151). **On the hard track the learned model privrank (v1) beats v7-det at equal compute: 81.9% vs 73.9% on 750 test games (sign test p = 1e-5), significant on each of three test samples, and 81.2% vs 74.8% on 1,250 val and test games. With twice the search per turn it reaches 88.8% vs 83.8% for v7-det at the same budget (p = 0.014).** v2 and v3 (more data, ensemble, pool features, list-wise loss) do not improve on v1. The 90% target is not reached (section "privrank").

```
data/
  raw_data.txt            source word list (ENABLE, public domain)
  words.tsv               master file: word, length, zipf (120,572 words, length 5-10)
  by_length/len05..10.txt the same words split by length, one per line
  stats.json              counts per length, and target counts at Zipf 2.5/3.0/3.5/4.0
  splits/{train,val,test}.txt  frozen target pools (final)
  manifest.json           final data settings, counts per length, SHA-256 checksums
scripts/
  build_dictionary.py     rebuilds words.tsv and by_length/ (needs `wordfreq`)
  freeze_data.py          writes/verifies data/splits and manifest.json (--check)
  evaluate.py             paired evaluation of the baselines (section 8 metrics)
  identifiability.py      post-hoc identifiability checks on saved results, at any guess count (--workers, --det-time)
  calibrate_cpsat.py      measures CP-SAT work per second and prints fixed-work budgets matching v7's 25 s / 60 s
  run_hard_track.sh       calibration + v7 at both tracks + identifiability, half the machine, resumable
  train_calibration.py    fits the solve-probability calibrator from decision records (models/calibration-v1.json)
  compare_runs.py         paired comparison of two runs on the same games (sign test, identical-game check)
  analyze_losses.py       loss analysis of a run recorded with --record-decisions
  run_budget.sh           budget run on half the machine (resumable), e.g. `scripts/run_budget.sh 16 50 exact`
  train_bc.py             trains the plain behavioral clone on exact-solver demos
  train_rerank.py         trains the candidate reranker on exact-solver demos (recorded with full_candidates)
  train_rl.py             REINFORCE (RLOO) fine-tune of the reranker on endgame turns
  label_probes.py         privileged labels for every candidate of recorded v7 probe turns (privrank)
  train_privrank.py       trains privrank's value network and runs its offline gate
  privrank_report.py      paired report of privrank vs its control (wins, overrides, coverage)
  run_privrank.sh         submits the whole privrank chain on PACE (pr_*.slurm)
  run_privrank_v2.sh      submits privrank v2 (DAgger data, 5-network ensemble, fresh test games) on PACE
  run_privrank_v3.sh      submits privrank v3 (pool features, list-wise loss) and v1 with twice the search, on PACE
mystic_wordle/
  scoring.py    score(guess, ciphered_target) -> Feedback(green, yellow)
  cipher.py     Cipher, CipherSampler (modes: random / identity / fixed)
  dictionary.py Dictionary (guesses, targets, target_pool, split), TargetSampler
  game.py       GameState, WordleEnv, Rewards, default_budget
  baselines/
    agents.py   Agent interface; RandomGuesser, ConsistentGuesser, ParticleSolver
    search.py   CipherSearch: particles, SMC update, candidate queries; WordTable
    kernels.py  numba kernels: constraint checks, search moves, feedback entropy
    exact.py    CP-SAT game model, ExactSolver, alternative_exists (identifiability)
  clone.py      plain behavioral clone: letter-feature word encoder + GRU over turns (needs torch)
  rerank.py     RerankAgent: exact-solver belief + learned pick among its candidates (needs torch)
  privileged.py privileged probe labels (uses the hidden truth; training only) and play-time probe features
  privrank.py   PrivRankAgent: v7-det + value network over its candidates on pre-complete probe turns (needs torch)
tests/          pytest suite (section 6, plus kernel-vs-reference, agent and learned-model tests)
results/
  budget20/     B = N + 20 study: 20 games per N, exact + particle, identifiability checks
  budget16/     B = N + 16 confirmation: 50 games per N, exact solver
  val-*.jsonl, test-*.jsonl     learned-model comparison runs (exact, rerank, bc, RL), 25 s CP-SAT
  val-summary-2026-11-30.md, test-summary-2026-12-01.md, rl-summary-2026-12-01.md   their tables
  alloc/        compute-allocation val runs (v7-det, learned, schedule), PACE
  privrank/     val/test runs of privrank (v1, v2, v3, 2x search) and their controls, PACE
                (the training demos and labels stay on PACE: large, and regenerated by pr_demos / pr_label)
```

Checkpoints (`checkpoints/`) and demonstrations (`results/demos/`) are git-ignored and are not in the repository.

Final settings: see section 5 (data) and section 2 (rules: B = N + 16, R_max = 20).

Usage:

```python
from mystic_wordle import Dictionary, TargetSampler, WordleEnv, CipherSampler

d = Dictionary.load()                      # final target list (Zipf >= 3.0)
train = d.target_pool("train")             # frozen pool from data/splits/train.txt
env = WordleEnv(d, TargetSampler(train), CipherSampler("random"))   # budget N + 16
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step("sheets")
```

One seed drives N, the targets and the cipher through separate random streams, so the same seed gives the same targets under the identity and random cipher modes. `reset(targets=..., cipher=...)` overrides sampling for tests and analyses. `env.state` exposes the hidden state for analysis; agents must use only the observation.

```
pip install -r requirements.txt
python -m pytest                     # ~2 min; the first run adds 1-2 min to compile the numba kernels
python scripts/freeze_data.py --check
python scripts/build_dictionary.py   # optional: rebuild words.tsv (then freeze_data.py --check must still pass)
```

### Baselines

All agents implement `reset(obs, seed)` and `act(obs) -> guess`, and read only the observation. Passing `known_cipher=Cipher.identity()` gives the identity-cipher ablation, where the cipher is part of the rules.

- `RandomGuesser`: uniform guess-dictionary words, no repeats (the floor).
- `ConsistentGuesser`: keeps one (cipher, words) state. After each guess it searches from the previous state until the state fits all feedback or the move budget runs out, then guesses a consistent word for the unsolved target with the fewest consistent words.
- `ParticleSolver`: SMC over decoders as described in section 7, step 5. Each turn it reweights, resamples when the effective sample size falls below half, and runs search moves, with extra moves for particles that are still inconsistent. It then draws 256 hypotheses and scores 1,000 random dictionary words plus every hypothesised word by feedback entropy + 3 × P(solve). It commits to a word when P(solve) ≥ 0.95 and at least 4 particles agree, and goes only for solves once the budget left equals the number of unsolved targets.

- `ExactSolver`: `ParticleSolver` with exactly consistent particles. Each turn it does four things:
  1. Re-checks old particles against the new feedback and gives broken ones a short local repair.
  2. Solves the CP-SAT game model within `cp_seconds` (default 10), adding a coverage cut after each solution so the next one is a word tuple no particle explains yet.
  3. Spawns local variants of each consistent particle with the cheap word moves.
  4. Weights particles by the product of their targets' consistent-word counts.

  If the cut model becomes infeasible, `complete` is set, the particles cover every consistent tuple, and the agent may commit to a solve without the 4-particle support rule. Every CP-SAT solution is re-checked by the numba kernel.

Search effort is set by `n_particles`, `moves`, `rescue_moves` and `move_params` (and `cp_seconds`, `max_particles` for the exact solver). The defaults keep a random-cipher game at roughly 1–5 minutes on one core.

The CP-SAT model uses one table constraint per target (word index ↔ plaintext letters), element constraints for the ciphered letters, and reified equalities for the feedback counts. Tuned parameters: one worker, probing level 0, linearization level 0, about 2× faster than the defaults. A one-hot boolean formulation and two workers were both slower. Search dominates the time, not presolve: about 5 s and 10k conflicts per solution at N = 4 with 7–13 guesses. A plain depth-first search with count bounds explored 10M nodes without finding any solution.

```
python scripts/evaluate.py --agents random consistent particle --cipher identity --n 4 5 6 7 8 --games 20 --workers 2
python scripts/evaluate.py --agents particle --cipher random --n 4 --games 50 \
    --agent-kwargs '{"particle": {"n_particles": 32, "rescue_moves": 100}}'
python scripts/evaluate.py --agents exact --cipher random --n 4 --games 4 --split val --identifiability 60
python scripts/evaluate.py --agents exact --cipher random --n 4 5 6 7 8 --games 10 --split train \
    --record-decisions --out results/demos/train-part1.jsonl        # expert data for imitation learning
python scripts/identifiability.py results/budget20/n4.jsonl --at 8 12 16 end --seconds 60 --out /tmp/id.jsonl
python scripts/identifiability.py --summarize /tmp/id.jsonl
python scripts/evaluate.py --summarize results/budget16/all.jsonl
scripts/run_budget.sh 16 50 exact            # half the machine, resumable
```

`--record-decisions` stores one record per turn: mode (`probe`, `commit` or `forced`), the guess, its entropy and P(solve), the top 5 alternatives, the number of consistent particles, whether coverage was complete, and the top 5 posterior words per unsolved target. The observation itself is not stored, because `replay(env, seed, n, guess_list)` in `scripts/evaluate.py` rebuilds it exactly.

Game seeds depend only on (N, game index), so every agent and both cipher modes play the same targets.

### Early pilots (historical: B = N + 10, earlier code)

These runs came before the exact solver's final form and the budget decision. They are superseded by the budget studies below, and their raw files were removed in the cleanup.

Identity cipher (cipher known), 20 games per N:

| agent | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---|---|---|---|---|
| random | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| consistent | 20/20, 7.3 guesses | 20/20, 8.6 | 20/20, 9.1 | 20/20, 10.2 | 20/20, 10.8 |
| particle | 20/20, 7.2 guesses | 20/20, 8.3 | 20/20, 9.2 | 20/20, 10.0 | 20/20, 11.0 |

Random cipher, 4 games per N (very small; the CIs span 0–0.49):

| agent | N=4 | N=8 | final cipher accuracy | s/game |
|---|---|---|---|---|
| random | 0/4 | 0/4 | - | 0 |
| consistent | 0/4, 0 targets | 0/4, 0 targets | 0.06–0.08 | 10–33 |
| particle | 0/4, 0 targets | 0/4, 0 targets | 0.10 | 57–162 |

Exact solver vs particle solver, random cipher. 4 games at N = 4 and 3 at N = 8, identifiability checks at 60 s each. Fractions count only checks that finished within the time limit:

| agent | N | per-target solve | final cipher accuracy | unique after B − N guesses | unique at end of game | s/game |
|---|---|---|---|---|---|---|
| particle | 4 | 0/16 | 0.10 | 0/4 | 2/4 | 96 |
| exact | 4 | 0/16 | 0.17 | 0/4 | 1/4 | 138 |
| particle | 8 | 0/24 | 0.11 | 0/1 (+2 timeouts) | 2/3 | 230 |
| exact | 8 | 3/24 (all in one game) | 0.32 | 0/2 (+1 timeout) | 2/3 | 217 |

Exact-solver internals:
- It averaged 20 consistent particles per turn at N = 4 and 11–15 at N = 8.
- At N = 8 the 10 s CP-SAT budget often ran out, leaving no consistent particle on 9–13 turns per game (0–6 at N = 4).
- Coverage was complete on 2 turns, both in the game where it solved 3 targets.


### Budget study (B = N + 20, 20 games per N, random cipher, macOS, 8 cores / 8 GB)

| agent | N | full solve (95% CI) | per-target solve | guesses used | final cipher acc | s/game |
|---|---|---|---|---|---|---|
| exact | 4 | 0.95 (0.76–0.99) | 0.99 | 17.9 | 0.88 | 158 |
| exact | 5 | 0.90 (0.70–0.97) | 0.97 | 19.1 | 0.87 | 192 |
| exact | 6 | 1.00 (0.84–1.00) | 1.00 | 19.4 | 0.89 | 138 |
| exact | 7 | 0.85 (0.64–0.95) | 0.95 | 21.4 | 0.90 | 164 |
| exact | 8 | 0.90 (0.70–0.97) | 0.98 | 21.4 | 0.87 | 151 |
| particle | 4–8 | 0.00 | ≤ 0.03 | full budget | 0.05–0.08 | 108–238 |

Exact-solver per-target solve rate by target length: 0.94 (L = 5), 0.98, 0.99, 0.99, 0.96, 0.99 (L = 10). Short words are slightly harder, since they carry fewer letters to anchor the cipher.

Wins within a smaller budget B = N + e, read off the guess counts of the exact solver's won games. This approximates a rerun at that budget, because the solver only plays differently in the last few guesses.

| N | e=10 | e=12 | e=14 | e=16 | e=18 | e=20 |
|---|---|---|---|---|---|---|
| 4 | 0.15 | 0.40 | 0.65 | 0.75 | 0.90 | 0.95 |
| 5 | 0.10 | 0.55 | 0.60 | 0.70 | 0.85 | 0.90 |
| 6 | 0.20 | 0.35 | 0.65 | 0.85 | 1.00 | 1.00 |
| 7 | 0.05 | 0.35 | 0.65 | 0.75 | 0.85 | 0.85 |
| 8 | 0.20 | 0.35 | 0.70 | 0.90 | 0.90 | 0.90 |
| **pooled (100 games)** | **0.14** | **0.40** | **0.65** | **0.79** | **0.90** | **0.92** |

Identifiability: the share of the exact solver's games whose targets are unique after k guesses (CP-SAT, 120 s per check; timeouts excluded). The exact solver's own guesses include solves, which reveal the cipher.

| N | k=10 | k=12 | k=14 | k=16 | k=18 | k=20 | k=22 | k=24 | median first unique k |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 1/20 | 4/20 | 8/20 | 13/20 | 17/20 | 17/20 | 18/20 | 19/20 | 16 |
| 5 | 3/20 | 3/20 | 5/20 | 11/20 | 13/20 | 15/20 | 17/20 | 18/20 | 16 |
| 6 | 1/18 | 5/19 | 6/19 | 8/19 | 12/20 | 14/20 | 18/20 | 20/20 | 18 |
| 7 | 3/15 | 5/19 | 5/20 | 6/19 | 9/20 | 12/20 | 15/20 | 16/20 | 19.5 |
| 8 | 2/15 | 5/18 | 7/19 | 9/20 | 9/20 | 12/20 | 18/20 | 18/20 | 20 |

Checks at k ≤ 10 often time out for N ≥ 6: CP-SAT cannot find an alternative within 120 s even when many exist, so early timeouts almost certainly mean ambiguous. The particle solver's own probes become unique *earlier* in many games (N = 8, k = 12: 11/20; N = 5, k = 12: 10/19), but its share then plateaus at 40–75% and it solves almost nothing.

Raw files: `results/budget20/` (n*.jsonl, ident-n*.jsonl, summary.txt). No game crashed in the N = 5 and 6 runs (no `error` rows). CP-SAT errors that were caught and retried are listed in `turn_stats[*].solver_errors`.

### Budget confirmation (B = N + 16, 50 games per N, exact solver, test pool)

Run with `scripts/run_budget.sh 16 50 exact` (macOS, 2 processes, 4 h 42 m). Raw files: `results/budget16/`.

| N | full solve (95% CI) | per-target solve | guesses used | final cipher acc | s/game |
|---|---|---|---|---|---|
| 4 | 0.84 (0.71–0.92) | 0.93 | 17.2 | 0.84 | 120 |
| 5 | 0.76 (0.63–0.86) | 0.87 | 18.7 | 0.77 | 138 |
| 6 | 0.90 (0.79–0.96) | 0.96 | 19.1 | 0.86 | 133 |
| 7 | 0.84 (0.71–0.92) | 0.94 | 20.3 | 0.85 | 142 |
| 8 | 0.84 (0.71–0.92) | 0.92 | 21.1 | 0.87 | 144 |
| **all (250)** | **0.84** | | | | |

- **Matches the estimate.** The N + 20 study predicted 70–90% for N + 16, and the direct run gives 84%. Reading wins off guess counts is a reliable shortcut.
- **No trend with N.** N = 5 is lowest, but its interval overlaps the others.
- **Most losses are near-misses.** 16 of 41 losses ended with one target unsolved.
- **The rest are mostly search failures.** 9 games solved nothing or almost nothing. In those, many turns had no consistent particle because CP-SAT hit its 10 s limit, especially at N = 7–8: 11–13 turns per lost game, against about 6 in won games. Lost games also reached complete coverage later (median guess 18, against 13 for wins).
- **Length:** per-target solve rate rises from 86% (5 letters) to 97% (10 letters).
- **CP-SAT crash:** 11 crashes in 8 games, all caught by the retry; 7 of those 8 games were won.

### Findings so far

1. **Without the cipher the game is easy.** Both search baselines win every game in about N + 3 guesses.
2. **With the cipher, the exact solver plays well and the particle solver does not.** The exact solver wins 84% at N + 16 and 85–100% at N + 20, with about 85% of the targets' cipher letters right. The particle solver wins none, because approximate particles never keep up with the posterior.
3. **Difficulty is roughly flat in N once the budget is written as N + e.** Exact solver at N + 16 (direct run): 84%. Pooled estimates: about 12% at N + 10, 36% at N + 12, 65% at N + 14.
4. **Inference, not just information, still limits play.** The particle solver's guesses often pin the targets down by guess 12, yet it solves almost nothing. The exact solver's losses come mostly from CP-SAT timeouts at larger N.
5. **A learned policy matches the exact solver only when the solver does the inference.** Cloning over the whole dictionary wins nothing, even without the cipher. A reranker over the solver's candidates plays as well as the solver (no significant gap), and RL fine-tuning did not improve it. See "Learned model" below.
6. **Most of the remaining losses were search failures, not missing information.** Fixing an early-commit bug, scoring probes on more hypotheses, and giving CP-SAT 60 s instead of 25 s on turns where no decoder fits raised the exact solver from 90% to about 97% (v7, two runs pooled). See "Stronger exact solver" below.

### Decision: B(N) = N + 16

The exact solver wins 84%. That leaves room above for a learned agent to beat it, and room below for a weaker agent to still get learning signal. This resolves the target-solve-rate item in section 9.

### Learned model (plan step 6)

Three learned agents, all trained on exact-solver demonstrations from the **train** pool (500 games, seed base 100000), tuned on **val**, and reported on **test**. Every comparison row uses the same seeds, B = N + 16, and 25 s of CP-SAT per turn (`cp_seconds=25`), on one c7a.16xlarge. CP-SAT's limit is wall-clock time, so a slower CPU gives a weaker expert: the default 10 s won only 17% on a Graviton machine.

1. **Plain behavioral clone** (`clone.py`, `scripts/train_bc.py`). Letter features for each word through a shared MLP, a GRU over past turns, and a dot-product score for every one of the 120k guesses, trained by cross-entropy to the expert's guess. **It does not learn.** It wins 0/250 games on val and 0/250 on test, with 5 of 1,500 test targets solved, and it also wins 0/50 with the identity cipher, where both search baselines win every game. The expert's commits need the one word that fits every constraint, and its probes come from a random 1,000-word sample, so there is no stable word to copy. It stays in the results as the negative baseline.
2. **Shortlist reranker** (`rerank.py`, `scripts/train_rerank.py`). The exact solver still does all the inference. Each turn it proposes its top 32 probes by utility and its top 32 hypothesised words (41 candidates on average), each with its feedback entropy and P(solve). A small per-candidate MLP (two hidden layers; size set by `--hidden`) scores each candidate from those numbers and the turn context, and a softmax over the list is trained by cross-entropy to the expert's pick. Candidates the expert's rule cannot tell apart from its pick (equal P(solve), which covers about two thirds of commits) count as correct. It agrees with the expert on 99.9% of held-out decisions.
3. **RL fine-tune of the reranker** (`scripts/train_rl.py`). REINFORCE with a leave-one-out baseline (RLOO). It samples only on endgame turns (budget left − unsolved ≤ 6, temperature 3) and adds 0.5 × the cloning loss. It ran 12 rounds of 64 train-pool games × 2 rollouts, 3.4 h on 64 cores, about $11. The training curve is flat. The rows in `results/{val,test}-rl.jsonl` say `"agent": "rerank"`, but they come from the RL checkpoint (round 11).

Wins out of 50 games per N, random cipher:

| pool | agent | N=4 | N=5 | N=6 | N=7 | N=8 | total |
|---|---|---|---|---|---|---|---|
| val | exact | 48 | 42 | 43 | 45 | 46 | 224 (90%) |
| val | rerank | 45 | 42 | 45 | 45 | 46 | 223 (89%) |
| val | RL | 42 | 42 | 43 | 41 | 47 | 215 (86%) |
| val | plain clone | 0 | 0 | 0 | 0 | 0 | 0 |
| test | exact | 44 | 44 | 46 | 43 | 47 | 224 (90%) |
| test | rerank | 43 | 39 | 42 | 44 | 47 | 215 (86%) |
| test | RL | 43 | 40 | 42 | 45 | 48 | 218 (87%) |
| test | plain clone | 0 | 0 | 0 | 0 | 0 | 0 |

- **Identity cipher (20 games per N):** exact and rerank both win 100/100 on val and on test.
- **No significant differences.** Paired sign tests on the games only one agent won:
  - rerank vs exact on test: 12 vs 21, p = 0.16.
  - rerank vs exact on val + test: 438 vs 448 of 500, p = 0.23.
  - RL vs rerank on val + test: 33 vs 38, p = 0.64.
  - RL vs exact on val + test: 30 vs 45, p = 0.11.
- **Where the reranker loses.** 27 of its 35 lost test games ended one target short (exact: 15 of 26), so its misses are mostly in commit timing near the end of the budget. RL was aimed at exactly this, and did not fix it.
- **Caveats for the write-up:**
  - The reranker is not a standalone policy. It runs the full exact solver every turn, so it costs the same ~5 minutes per game.
  - Recording candidates (`full_candidates=True`) also changes the solver's random stream, and CP-SAT's time limit adds run-to-run noise. Since the reranker almost always picks what the expert would, most of the gap to `exact` is that noise. A cleaner control would run `exact` with `full_candidates=True` and the default `_select`.
  - The plan's DAgger, curriculum and PPO were not tried. REINFORCE was used instead of PPO.

Full tables: `results/val-summary-2026-11-30.md`, `results/test-summary-2026-12-01.md`, `results/rl-summary-2026-12-01.md`.

```
python scripts/evaluate.py --agents exact --cipher random --n 4 5 6 7 8 --games 100 --split train --seed-base 100000 \
    --record-decisions --agent-kwargs '{"exact": {"full_candidates": true, "cp_seconds": 25}}' \
    --out results/demos/train-exact25.jsonl                    # demonstrations with candidate sets
python scripts/train_rerank.py results/demos/train-exact25.jsonl --out checkpoints/rerank.pt   # minutes on a CPU
python scripts/evaluate.py --agents rerank --cipher random --n 4 5 6 7 8 --games 50 --split test \
    --agent-kwargs '{"rerank": {"checkpoint": "checkpoints/rerank.pt", "cp_seconds": 25}}'
python scripts/train_rl.py --init checkpoints/rerank.pt --demos results/demos/train-exact25.jsonl \
    --rounds 12 --seeds 64 --k 2 --workers 64 --out-dir checkpoints/rl
```

### Stronger exact solver (v7, 2026-12-03)

`ExactSolver` has three opt-in settings. Their defaults keep the reported baseline unchanged.

- **`strict_support`** fixes a bug. A pool that CP-SAT had filled with a single decoder counted as well supported, so the solver committed at P(solve) = 1 and could guess wrong.
- **`n_hypotheses=4096`, `n_probes=10000`** (were 256 and 1000). The probe entropy is computed over the sampled hypotheses, so with 256 samples it cannot exceed 8 bits, and many probes tied at that cap.
- **`boost_seconds=35`** gives CP-SAT 60 s instead of 25 s on turns where no particle is consistent. This was the largest single gain.

On the same 250 val games:

| version | val wins |
|---|---|
| rerun of the old solver | 86.8% |
| commit fix + more hypotheses and probes (v3) | 92.4% |
| v3 + boost (v6) | 96.8% |
| v7 (all three, larger probe settings) | 98.0%, p < 0.001 against v3 |

**On test, v7 wins 244/250 (97.6%), against 224/250 before.** A game takes about 10 minutes instead of 5. Details, the ablation and the remaining losses: `results/v7-summary-2026-12-03.md`.

The learned-model rows above use the old solver. The reranker was then retrained on 300 v7 games and agrees with v7 on 100% of held-out decisions:
- val: 244/250 (97.6%)
- test: 239/250 (95.6%)

Neither gap to v7 is significant (sign test p = 1.00 and 0.23). The checkpoint is `checkpoints/rerank-v7.pt`.

**Repeat run (2026-12-03).** All four v7 runs were repeated on the same seeds, settings and instance type:

| | run 1 | run 2 | games that flipped (only run 2 won / only run 1 won) | pooled, 95% CI |
|---|---|---|---|---|
| exact, val | 98.0% | 95.6% | 3 / 9, p = 0.15 | 96.8% (94.9–98.0) |
| exact, test | 97.6% | 96.4% | 3 / 6, p = 0.51 | 97.0% (95.1–98.2) |
| reranker, val | 97.6% | 96.4% | 5 / 8, p = 0.58 | 97.0% (95.1–98.2) |
| reranker, test | 95.6% | 96.4% | 6 / 4, p = 0.75 | 96.0% (93.9–97.4) |

No run-to-run difference is significant. Over all 1,000 games each, v7 wins 96.9% (95.6–97.8) and the reranker 96.5% (95.2–97.5). Every run stays between 95.6% and 98.0%, and the first run's 98% was the high end. Most losses do not repeat: exact v7 lost 26 different games across the two runs (val and test), and only 5 of them in both runs. CP-SAT's wall-clock limit makes the rest depend on timing. Raw rows: `results/*-v7-r2.jsonl`.

### Hard track (B = N + 12) and fixed-work CP-SAT budgets (2026-12-03)

**Why a hard track.** At N + 16 v7 wins about 97%, and run-to-run noise is ±1–2 points, so a better model could not show a measurable gain. v7 also ignores the budget, apart from forcing solves at the very end. When guesses are scarce, budget-aware probe choice and commit timing are what a learned policy could improve. N + 16 stays the standard track. Both tracks and the full win-rate-by-budget curve are reported for every method.

**How N + 12 was chosen.** On the val pool, from v7 alone, before any model was trained against it. The figures are the share of v7's games won within N + e guesses (both runs, 500 games per pool):

| Budget | N+10 | N+11 | N+12 | N+13 | N+14 | N+16 |
|---|---|---|---|---|---|---|
| v7, val | 32% | 52% | 69% | 79% | 86% | 97% |
| v7, test | 31% | 51% | 68% | 80% | 88% | 97% |

At N + 12 the per-N range is 51–80%, with small N hardest. A direct v7 run at N + 12 confirms the estimate (commands below).

**Fixed-work budgets.** v7's CP-SAT limits are wall-clock seconds, so the same games give 95.6–98.0% from run to run, and results shift between machines. With `cp_det` set, each turn's CP-SAT budget is counted in CP-SAT deterministic time, a machine-independent work count, instead (`boost_det` adds the boost). With one worker and fixed seeds, a game is then played identically on the same platform; `tests/test_exact.py` checks this. **Correction (2026-12-11): not across platforms.** The MacBook and PACE v7-det runs of the same 250 hard-track val games share 0 identical guess sequences (most split at guess 4–6), and each wins 43–45 games the other loses. Two v7-det runs on PACE differ in only 6 of 250 outcomes. Compare runs only within one platform. `scripts/calibrate_cpsat.py` converts v7's 25 s / 60 s into work units on the calibration machine, measured with as many parallel games as the real runs use:
- MacBook (M-series, 8 cores, 4 workers): 2.21 units per second, so 25 s → 55.3 units and the 35 s boost → 77.4 units;
- this repo's CI sandbox: about 1.3 units per second.

**Reference setting from now on: `v7-det` = `{"preset": "v7", "cp_det": 55.3, "boost_det": 77.4}`** (the MacBook calibration). It is as strong as the timed v7 (98% at N + 16, below), it is reproducible on any machine, and every new method is compared against it. A wall-clock safety cap (`wall_cap`, 600 s per turn) remains; a turn that hits it records `wall_capped`.

**Other changes:**
- `--track standard|hard`, a `--label` per configuration, and the solver settings stored in every row (`agent_kwargs`), so different settings are never pooled.
- The summary groups by budget and prints the win-rate-by-budget curve (N+8 … the run's budget, per N plus pooled).
- `identifiability.py --workers N --det-time X`.
- `ExactSolver(preset="v7")`.
- Every turn records `cp_det` and `cp_wall`.
- Boost fix: with timed budgets, the boost is now applied before the out-of-time check. Previously, a repair step that used up the base budget ended the turn before the boosted search started. That was rare at 25 s; with fixed-work budgets repair time does not count. The flaky boost test now creates the no-consistent-particle situation directly.

### Hard-track results (2026-12-04, val pool, v7-det, MacBook, 4 workers)

Run with `scripts/run_hard_track.sh 20 10` (12 h in total). Raw files and the summary are in `results/hard-track/`.

| Track | Games | Won (95% CI) | N=4 | N=5 | N=6 | N=7 | N=8 | Guesses used | s/game |
|---|---|---|---|---|---|---|---|---|---|
| Hard, N + 12 | 100 | **70% (60–78%)** | 55% | 80% | 85% | 55% | 75% | 15.7–18.6 | 400–600 |
| Standard, N + 16 | 50 | **98% (89–100%)** | 100% | 100% | 100% | 100% | 90% | 16.1–19.3 | 400–600 |

- **The fixed-work budgets kept v7's strength:** 98% at N + 16, against about 97% for the timed v7.
- **The hard track lands on its estimate:** 70% measured against 69% estimated. Reading the standard-track games at N + 12 gives 66%, so the shortcut agrees with a direct run again.
- **N = 4 is the hardest at a tight budget,** as predicted. It solves only 72% of its targets and often loses several in one game; other N solve 91–97%. Per-N intervals are about ±20 points with 20 games, so N = 7's 55% is probably noise.
- **Short targets are hardest:** 80% of 5-letter targets solved, against 90–97% for longer ones.
- **Reproducibility:** no turn hit the wall-clock cap. Two hard-track games caught a CP-SAT crash and recovered through the fallback.

**Identifiability after 8 / 10 / 12 guesses (hard-track games).** The checks use a fixed-work limit of 265 units, about 120 s on the MacBook. Counts are unique / decided, with timeouts in brackets:

| Guesses | N=4 | N=5 | N=6 | N=7 | N=8 | all |
|---|---|---|---|---|---|---|
| 8 | 0/20 | 0/19 (1) | 0/13 (7) | 0/8 (12) | 0/3 (17) | 0/63 (37) |
| 10 | 0/20 | 2/19 (1) | 4/15 (5) | 6/10 (10) | 0/3 (17) | 12/67 (33) |
| 12 | 6/20 | 7/19 (1) | 8/19 (1) | 11/18 (2) | 5/13 (7) | 37/89 (11) |

Being unique after B − N guesses is a *sufficient* condition for a guaranteed win with perfect inference, not a necessary one. v7 wins 70% of games while only 42% are unique at guess 12: it solves targets along the way, and each solve shrinks the remaining ambiguity. So these numbers are a lower bound on what perfect inference could guarantee, **not a ceiling** on the win rate. (An earlier version of this README said the opposite.) Timeouts at 8–10 guesses, mostly at N = 7–8, mean CP-SAT could not even find a second consistent answer within the limit. Every early check that did finish came back ambiguous, so those games are almost certainly ambiguous too. A real estimate of the room above v7 needs the *number* of consistent answers remaining, not only whether there is more than one.

**How to run it again:** `scripts/run_hard_track.sh` does all the steps on half the machine (half the cores, low priority, resumable). It calibrates once, saving to `results/hard-track/calibration.json` and reusing it on restart, then runs v7 on the hard track, the standard-track check and the identifiability checks, and writes `results/hard-track/summary.txt`.

```
mkdir -p logs
nohup caffeinate -i scripts/run_hard_track.sh 20 10 > logs/hard-track.log 2>&1 &   # games per N: hard, standard
```

Re-running with larger numbers, e.g. `50 50`, plays only the missing games. `SMOKE=1` runs a 4-minute pipeline test. One v7 process peaks at about 0.45 GB of RAM.

### Loss analysis and calibrated v7 (2026-12-05)

**Loss analysis (Phase 0).** The 100 hard-track val games were replayed with `--record-decisions`. Wins, mean guesses per N and caught CP-SAT errors all match the original run exactly. `scripts/analyze_losses.py` reproduces everything below.

How often v7's "≥ 95% sure" word is the true target, by how many consistent particles back it:

| Consistent particles | 0 | 1 | 2–3 | 4–15 | 16+ |
|---|---|---|---|---|---|
| Right | 0/992 = **0%** | 949/1406 = 67% | 400/502 = 80% | 168/174 = 97% | 86/86 = 100% |

With no consistent particle, v7 falls back to the least-inconsistent one, and its "certain" words are then always wrong. v7's 4-particle rule stops it from committing on those, but the probe choice still gives them full solve credit. Solve attempts (P(solve) ≥ 0.25) before the forced phase are right 44% of the time: about 5 wrong attempts per won game and 7 per lost game. The 30 losses, by v7's belief at its last guess:
- 10 still ambiguous (the true word in its top 5, at low probability);
- 9 near coin-flips (rank 1–2 at p ≥ 0.3);
- 9 "knew the answer" but had run out of guesses after many wrong attempts;
- 2 wrong posteriors (the true word not in its top 5).

**Gate: passed.** Only 2 of 30 losses are pure inference failures. Most come from acting on beliefs that look certain but are not.

**Calibration model (`mystic_wordle/calibration.py`).** Logistic regression for P(word is the target), with one example per (turn, unsolved target, word in that target's top-5 list). Features: the word's probability and rank, the top-1 probability and the gap to the second, the number of consistent particles (0 / 1 / 2–3 / 4+, plus interactions with the probability), complete coverage, turn, budget left, slack, N and word length. Labels are free, because the true targets are known in training games. Training and play compute features from the same recorded top-5 lists; a test checks they agree.

Preview, fitted on 50 val games and scored on the other 50 (not the final model, which is trained on the train pool):

| | log loss | Brier | words at ≥ 95%: right |
|---|---|---|---|
| raw v7 probability | 0.571 | 0.086 | 53% (1,384 words) |
| calibrated | 0.081 | 0.024 | 100% (394 words) |

**Calibrated v7.** `ExactSolver(..., calibrator="models/calibration-v1.json")` uses the calibrated probability wherever v7 used its raw solve probability: the commit rule (commit at ≥ 0.95; the 4-particle rule is dropped, since calibration accounts for support), the forced-phase choice and the probe bonus. Nothing else changes, so a paired comparison with v7-det isolates the calibration.

**Runs (MacBook, half the machine):**
```
python scripts/train_calibration.py results/demos/train-hard-v7det.jsonl \
    --eval results/hard-track/val-hard-exact-v7det-decisions.jsonl --out models/calibration-v1.json
nohup caffeinate -i nice -n 15 python scripts/evaluate.py --agents exact --cipher random --split val \
    --n 4 5 6 7 8 --games 20 --workers 4 --track hard --label exact-v7-det-cal --record-decisions \
    --agent-kwargs '{"exact": {"preset": "v7", "cp_det": 55.3, "boost_det": 77.4, "calibrator": "models/calibration-v1.json"}}' \
    --out results/hard-track/val-hard-exact-v7det-cal.jsonl > logs/cal.log 2>&1 &
python scripts/compare_runs.py results/hard-track/val-hard-exact-v7det.jsonl results/hard-track/val-hard-exact-v7det-cal.jsonl
python scripts/analyze_losses.py results/hard-track/val-hard-exact-v7det-cal.jsonl
```
`models/calibration-v1.json` is a few KB and is tracked in git.

**Result (val hard track, 250 paired games, 2026-12-07).** The calibrator, trained on 200 train-pool games, holds up on val: log loss 0.66 → 0.075, and its high bins are right (0.98 predicted → 99.9% observed). It does not move the win rate significantly:

| | wins | 95% CI | targets solved |
|---|---|---|---|
| v7-det | 187/250 = 74.8% | 69.1–79.8% | 1406/1500 |
| v7-det + calibration | 195/250 = 78.0% | 72.5–82.7% | 1417/1500 |

29 games were won only by v7-det and 37 only by the calibrated version: sign test p = 0.39. The first 100 games showed +6 points; the next 150 showed +2. Detecting a 3-point gain at this discordance rate would take about 2,000 games. **Decision: v7-det stays the baseline** (74.8% at N + 12 on val); calibration is an optional component. A post-hoc split (better at N = 6–8, worse at N = 4–5) is a hypothesis only. 51 of the 55 calibrated-v7 losses are decision problems (20 near coin-flips, 19 still ambiguous, 12 ran out of guesses knowing the answer), not wrong posteriors (4), which motivates the planner.

### Planner (plan step 1, 2026-12-07)

`mystic_wordle/baselines/planner.py`, agent `planner` in `evaluate.py`. `PlannerSolver` is v7 (same arguments, same preset) plus an endgame check on its guesses:

- **When.** On turns where the slack (guesses left minus unsolved targets) is at most `plan_slack` (default 3), and at least one decoder is consistent.
- **World.** v7's consistent decoders, each with the full consistent-word set of every unsolved target, minus words already guessed without solving. Under the solver's model every consistent (decoder, word tuple) pair is equally likely, so this is v7's exact posterior over its decoder pool, not a sample. A first version used v7's ~1,000 sampled tuples as the world. Inside so few tuples nearly every guess looked like a certain win (P(win) ≈ 1 with six targets unsolved), so it was replaced.
- **Candidates.** v7's guess, the 3 most likely words of each unsolved target, and the 10 best probes by v7's own utility.
- **Value.** P(solve every target within the guesses left) when the candidate is played first and a greedy policy (always guess the word most likely to solve some target, filtering the world by each unsolved target's feedback and by which target a guess solved) plays the rest. It is averaged over 256 truths drawn from the world, the same truths for every candidate. This is a one-step rollout (policy-improvement) algorithm.
- **Override.** Only if the best value beats v7's guess by `plan_margin` (default 0.03).
- **Pairing.** The planner draws from its own random stream, so a planner game is identical to the v7-det game with the same seed until its first override. `scripts/plan_report.py` uses this. Games without an override must match v7 guess for guess (a reproducibility check), and the planner's effect is read off the games where it overrode.

Known limits. The world is only as complete as v7's decoder pool, which is capped at 64 decoders, so values are optimistic when the pool is incomplete (the calibration analysis measured how often). The greedy continuation never probes, so values are most trustworthy with little slack; `plan_slack` is the main setting to tune. Planning costs about 0.3–1 s per planned turn on the test dictionary, small next to v7's CP-SAT time.

On v7's own hypothesis sample, the world also showed a small v7 bug. v7 keeps decoders whose only candidate for a target is a word already guessed without solving it, so it gives weight to impossible scenarios. The planner drops them; v7 is unchanged, to keep the baseline fixed.

**Dev protocol (val, paired with `results/hard-track/val-hard-exact-v7det.jsonl`).** Replay v7-det's 63 lost games and 37 of its won games (to catch harm) with `--games-from`, for `plan_slack` 2 and 4, then compare:
```
nohup caffeinate -i nice -n 15 python scripts/evaluate.py --agents planner --cipher random --split val \
    --n 4 5 6 7 8 --games 50 --workers 2 --track hard --label planner-s2 --record-decisions \
    --agent-kwargs '{"planner": {"preset": "v7", "cp_det": 55.3, "boost_det": 77.4, "plan_slack": 2}}' \
    --games-from results/hard-track/val-hard-exact-v7det.jsonl --games-filter lost \
    --out results/planner/val-lost-s2.jsonl > logs/planner-lost-s2.log 2>&1 &
python scripts/plan_report.py --baseline results/hard-track/val-hard-exact-v7det.jsonl \
    results/planner/val-lost-s2.jsonl results/planner/val-won-s2.jsonl
```
Then the chosen setting runs on all 250 val games (paired, with `compare_runs.py`), and once on the test pool.

**Result: no gain (val dev runs, 2026-12-07).** Replays of v7-det's 63 lost and 37 of its 187 won val games:

| | slack 2 | slack 4 |
|---|---|---|
| overridden lost games won by the planner | 7 of 25 | 10 of 26 |
| overridden won games lost by the planner | 5 of 12 | 4 of 13 |
| sign test on overridden games | p = 0.77 | p = 0.18 |
| rough net over all 250 games (rescues − 187 × harm rate) | ≈ −18 | ≈ −10 |

Overrides flip outcomes in both directions at similar rates, which is what a different but not better policy looks like. The lost-heavy dev set made it look better than it is: any change to a game v7 lost by bad luck wins some back. A fair dev set samples wins in proportion. Gating on complete coverage does not help: at slack 4 all five harmful overrides had complete coverage, and two of them were rated P(win) = 1.0. Two design flaws explain the overconfidence:
1. **Unseen letters treated as known.** A decoder pins down only letters that have appeared in guesses; its mapping of the others is an arbitrary filler. The planner's world takes those fillers as fact, and the simulated truth comes from the same world, so in the lookahead a guess with new letters reveals exactly what the world expects.
2. **Wrong continuation.** The lookahead assumes greedy guessing after the planner's guess; in play, v7 continues and keeps probing.

Fixing either properly needs v7's inference (CP-SAT over the new letters) inside the lookahead. Planner v1 is recorded as a negative result; its runs are in `results/planner/`.

Side finding: about 4% of no-override planner games differed from v7-det without any error or wall cap, while v7-det rerun on its own reproduced 8 of 8 games exactly. The most likely cause is the math-library thread count: `run_hard_track.sh` sets one thread per process, and the later commands did not. `evaluate.py` now sets it itself before numpy loads.

### Mapping model (2026-12-07, first result: weak signal)

Idea: v7 has no consistent decoder on about 21% of endgame turns (planner runs, slack 4). A network that predicts the decoder (typed letter → plaintext letter) from the history could seed v7's search on those turns. Code: `mystic_wordle/mapping/` (`data.py`: features and game generator, numpy only; `model.py`: network, torch), `scripts/train_mapping.py`, `tests/test_mapping.py`.

- **Data.** Generated games with known ciphers: targets from the train pool, a random cipher, probes from v7 guess lists of train-pool games (other files are refused) or from a synthetic v7-like probe policy, then commit attempts. `encode_obs` is the only feature code, shared by generated and replayed real games; a test checks that generated games match the environment exactly.
- **Model.** Message passing between letter nodes, guess nodes and (guess, target) feedback edges, plus self-attention among active letters. Typed letters have no identity (the cipher is a uniform permutation), so the network is equivariant over them (tested); plaintext letters have learned embeddings.
- **Baseline.** Uniform: before any feedback every typed letter is equally likely to decode to any plaintext letter, so NLL log 26 = 3.258 and top-1 = 1/26 = 3.8%.

| | NLL | top-1 | top-3 |
|---|---|---|---|
| uniform | 3.258 | 3.8% | 11.5% |
| network (20,000 games, 3 epochs) | 3.139 | 6.6% | 18.2% |
| naive Bayes (hand-built, no training) | 3.328 | 6.9% | 18.1% |

Held-out generated games, active letters. The naive-Bayes estimate scores each "x decodes to y" by the Poisson likelihood of every observed green and total count, given the positional letter frequencies of the train words. Both reach about 7% top-1, and it barely rises late in the game (network: 5.5% in guesses 1–4, 7.1% in guesses 13+) or after targets are solved. Each count says little about any single letter. What pins the cipher down is the joint constraint that every target is a dictionary word, and so far only search (v7's CP-SAT) extracts it. At about 7% top-1 the predictions would be mostly wrong as hints for v7, so the v7 integration was not built. More data or a bigger network could still help, but closing the gap means learning to solve the constraint problem itself.

**Dictionary-aware inference (untrained), and what it implies.** `mystic_wordle/mapping/meanfield.py` keeps a distribution over plaintext letters for each typed letter and a distribution over the dictionary words of each target. It alternates updates using a Gaussian approximation of each green and total count, with a soft one-to-one constraint (Sinkhorn). On generated games with no target solved and at least 8 guesses it reaches 10% top-1 and 23% top-3 (30 games), and 20 iterations do no better than 6. The true posterior is concentrated (v7's search usually leaves a handful of decoders), but averaging methods cannot find it among the many partial fits. When part of the true mapping is fixed, as a search would do, the rest becomes predictable:

| letters already fixed | top-1 on the rest | top-3 on the rest |
|---|---|---|
| none | 10% | 23% |
| 25% | 15% | 34% |
| 50% | 35% | 58% |
| 75% | 76% | 93% |

(30 games each, active letters not fixed.) So the learned model should **guide a search** rather than predict the decoder in one pass: choose which letter to fix next and which plaintext letter to try first, with exact consistency checks doing the rest. Direction 1 as revised (2026-12-07):

1. **Guidance gate, laptop.** Give v7's CP-SAT a decision strategy (variable and value order) from the conditional predictions (mean-field for now) on turns with no consistent decoder. Measure, on replayed val states at the same deterministic budget, how often it finds a consistent decoder, and the true one, compared with plain CP-SAT. Gate: a clear gain.
2. **Learned conditional predictor, PACE.** Train a network to map (history, partial assignment) to the remaining letters, with free labels: generated games times random partial assignments, millions of samples on a GPU. It replaces mean-field as the guide if it is more accurate or faster.
3. **Integration.** Paired val run of v7-det with learned guidance against v7-det at equal compute, then test.

### Direction 1: learned search guidance (implemented 2026-12-08)

Code: `mystic_wordle/guidance/` (`constraints.py` exact checks of partial decoders, `examples.py`, `lmf.py` the network, `predictors.py`, `search.py` beam search), `mystic_wordle/baselines/guided.py` (v7 + guidance), `scripts/train_guide.py`, `scripts/bench_guide.py`, `tests/test_guidance.py`, and three Slurm files in the project root (gitignored).

- **Exact checks.** `Constraints` keeps, for each target, the dictionary words a partial decoder still allows: bounds on every green and total count from the fixed letters, exact once every active letter is fixed. A test checks the full-decoder case against brute-force scoring.
- **Predictor.** `LearnedMeanField` unrolls the dictionary-aware mean-field: a word posterior per target over the full target dictionary, then closed-form evidence for each "typed x decodes to y", with learned scales, step sizes and a small per-entry correction (612 parameters). Untrained ("lmf0") it matches the earlier mean-field. It is trained on generated train-pool games with random correct partial decoders (30% with nothing fixed, the hint use).
- **Guidance modes** (`GuidedSolver`, agent `guided` in `evaluate.py`), used only on turns that start with no consistent decoder:
  - `hint`: CP-SAT's first search starts from the predictor's most likely decoder instead of a random inconsistent particle. The search stays complete.
  - `partial`: a beam search fixes the predictor's most confident letters (half the active letters), then CP-SAT tries to complete each partial decoder within a quarter of the turn's budget.

  ExactSolver got two no-op hooks for this. v7-det's play is unchanged (its reproducibility tests pass).

**Laptop results with the untrained predictor (lmf0), generated hard states** (no target solved, 8+ guesses, CP-SAT budget 20 units each):

| method | found a consistent decoder | mean CP-SAT work |
|---|---|---|
| plain CP-SAT (random hint) | 14/16 | 9.0 |
| hint mode | 14/16 | 8.3 |
| plain CP-SAT | 8/10 | |
| partial mode (beam to 50%, then CP-SAT) | 0/10 | |

Partial mode fails because the predictor's first letter choices are rarely right: every partial decoder handed to CP-SAT is a dead end. A pure beam search without CP-SAT dies after fixing 14–18 of 22–26 letters. Hint mode is a draw, at most a small saving of work. Training must make the early predictions much sharper for either mode to help. The PACE runs measure whether it does.

**Plan and gates (PACE; Slurm files in the project root):**
1. `sbatch train_guide.slurm`: 20,000 steps of batch 64 on one L40S, checkpointed and requeue-safe. Watch `logs/train_guide.jsonl`: held-out top-1 with 0% and 25% of letters fixed, against the untrained line at step 0 (about 20% and 27% on generated games). If those two numbers barely move, stop here.
2. `sbatch bench_guide.slurm`: real val states where v7-det had no consistent decoder, at v7's budget (132.7 units). Plain vs untrained vs trained guide, both modes. Gate: the trained guide finds decoders in clearly more states than plain CP-SAT, paired on the same states.
3. Only if the gate passes: `sbatch --export=ALL,AGENT=exact eval_guided.slurm` and `sbatch --export=ALL,AGENT=guided eval_guided.slurm` (250 val games each, same machine, so pairing is exact until the guide first acts), then `compare_runs.py`. Then test.

**PACE results (2026-12-10).** Training (20,000 steps, about 0.19 s per step on one L40S) converged by step 19,000. Held-out generated games:

| letters fixed | top-1 untrained → trained | top-3 untrained → trained |
|---|---|---|
| 0% | 17.6% → 22.9% | 33.0% → 36.9% |
| 25% | 22.5% → 29.5% | 40.7% → 46.3% |
| 50% | 32.3% → 41.7% | 53.6% → 61.0% |
| 75% | 51.9% → 58.3% | 75.3% → 79.6% |

Gate, 120 real val turns where v7-det ended with no consistent decoder, CP-SAT budget 132.7 units each:

| method | found a consistent decoder | true decoder | found only by method | only by plain |
|---|---|---|---|---|
| plain CP-SAT | 26/120 | 0 | | |
| untrained guide, hint | 22/120 | 0 | 10 | 14 |
| untrained guide, partial | 6/120 | 0 | 2 | 22 |
| trained guide, hint | 25/120 | 0 | 11 | 12 |
| trained guide, partial | 5/120 | 0 | 0 | 21 |

The gate fails: the hint mode is a coin flip against plain CP-SAT, and partial mode is clearly worse. No method ever finds the true decoder in these states. What CP-SAT finds there is a wrong decoder that happens to fit the feedback so far, which caps what any guidance could win back. The paired 250-game runs (step 3) were not started.

Two possible causes, each with a tool (2026-12-10):
- **Use.** Partial mode fixed half the letters whatever their confidence; one wrong letter dooms the partial decoder. New `confident` mode (`search.confident_partial`): fix only letters the guide gives probability ≥ tau, re-predict after each round of fixes, let CP-SAT complete them, and fall back to a hint. `bench_guide.slurm` now runs it (TAU, GUIDE variables).
- **Distribution shift.** The guide learned on generated games; v7's hard states may look different. `scripts/guide_diagnostics.py` (`diag_guide.slurm`, about 15 minutes) measures accuracy on real no-decoder val turns at 0/25/50% fixed, calibration, and how often every letter the cascade fixes is right. A 6-state local smoke test suggests a large gap: 7.9% top-1 with nothing fixed on real turns, against 17.6% on generated games. `train_guide.py` can now fine-tune on replayed train-split v7 turns (`--init`, `--real-train`, `--real-val`; `finetune_guide.slurm`) and choose the model by NLL on real val turns.

Decision rule: run the diagnostic first. Confident mode is worth benchmarking only at a tau where nearly every state's fixed letters are all right (the cascade line of the diagnostic). Fine-tuning is worth it only if real-state accuracy is far below generated. If the fine-tuned guide still does not beat plain CP-SAT on the bench, direction 1 stops there.

**Result: direction 1 closed, negative (2026-12-10).** Fine-tuning (10,000 steps from guide-v1, half of each batch from replayed train-split v7 turns, 0.19 s per step) did not move accuracy on real val no-decoder turns. Top-1 on open letters, guide-v1 → guide-v2:

| letters fixed | generated games | real no-decoder val turns |
|---|---|---|
| 0% | 22.2% → 22.1% | 8.6% → 8.4% |
| 25% | 31.8% → 32.2% | 12.9% → 12.7% |
| 50% | 47.4% → 47.7% | 29.1% → 30.3% |

The states where v7 needs help are far harder than generated games, and the network cannot learn them even with real examples. On those states the guide is almost never confident. Confident mode fixed letters in only 1–2 of 120 states, at tau 0.9 and 0.8, and in each of them at least one fixed letter was wrong, so it behaved as hint mode. Final gate, same 120 states and budget:

| method | found a consistent decoder | true decoder | found only by method | only by plain |
|---|---|---|---|---|
| plain CP-SAT | 26/120 | 0 | | |
| guide-v1, confident 0.9 | 25/120 | 0 | 11 | 12 |
| guide-v2, confident 0.9 (and 0.8) | 29/120 | 0 | 12 | 9 |

guide-v2 is +3 states with sign-test p = 0.66, which is noise. Even a real +3 would hardly matter: no method ever recovers the true decoder in these states, and they are a small share of turns, so the expected effect on the 250-game win rate is under one game. The paired full runs were not started. Direction 1 is the fifth learned approach that does not beat v7-det, after behavior cloning, calibration (not significant), the rollout planner and the one-pass mapping model. The common cause: the cipher is pinned down by the joint dictionary constraint, which exact search extracts and the learned predictors tried here do not, least of all in the states where search itself struggles.

### Compute allocation (implemented 2026-12-10)

Idea: v7-det gives CP-SAT the same budget (55.3 units) on every turn, plus 77.4 on turns with no consistent decoder. More compute wins more games (84% → 90% → 97% as per-turn budgets grew), but many turns would make the same decision with a fraction of the budget. A controller that moves budget from those turns to the turns where it changes the decision could beat v7-det **at equal total compute**. It works with v7's search instead of replacing it. Code: `mystic_wordle/baselines/alloc.py` (agent `alloc`), `scripts/alloc_data.py`, `scripts/fit_alloc.py`, `tests/test_alloc.py`, and three CPU Slurm files (`cpu-small`).

1. **Counterfactual data** (`alloc_data.py`). 200 train-split games played by v7-det (hard track). At 35% of turns the solver is forked before it acts, and the same turn is replayed with 0.25× and 4× v7's budget, from the same state with the same random numbers. Recorded per turn: features known before the search (turn, slack, unsolved targets, consistent decoders at the start, the previous turn's work and outcome, letters used) and, per budget, the guess, the work used and whether the guess is a true target.
2. **Controller** (`fit_alloc.py`). A logistic model predicts P(the low budget's guess differs from the high budget's). A turn gets the low budget if p < t_lo, the high one if p ≥ t_hi, and v7's otherwise. The thresholds maximize how often the chosen budget's guess equals the high budget's, subject to mean work per turn ≤ v7-det's. A hand-made schedule (low budget for the first k0 guesses, high once slack ≤ s0) is fitted the same way as an ablation. Held-out (by game) numbers are printed: this is the **offline gate**.
3. **Budget guard** (in play). Each game banks what it saved relative to v7-det's mean work per turn; a turn may take the high budget only if the bank covers the extra cost. `compare_runs.py` now prints the CP-SAT work per game of both runs, so equal compute is checked, not assumed.
4. **Paired val runs** (`eval_alloc.slurm`, one array task per N, 50 games each): v7-det, learned and schedule, all on PACE so the pairing is on the same machine.

With no recorded features, `AllocSolver` plays exactly like v7-det (tested); the hook in `ExactSolver` is a no-op for v7.

Decision rules: if the learned policy's held-out agreement is not clearly above v7-det's at equal work (offline gate), expect no gain. The result that counts is the paired val run: learned vs v7-det wins, sign test, and CP-SAT work per game B/A at or below about 1.0. The learned controller is worth more than a hand-made rule only if it also beats the schedule.

**Result (PACE, 250 hard-track val games each): negative.**

| Run | Wins | CP-SAT work per game | Games only this run won / only v7-det won | Sign test |
|---|---|---|---|---|
| v7-det | 189/250 = 75.6% | 941 | | |
| learned controller | 176/250 = 70.4% | 759 (81%) | 33 / 46 | p = 0.18 |
| schedule | 186/250 = 74.4% | 749 (80%) | 36 / 39 | p = 0.82 |

The budget guard under-spent, so neither run is at equal compute. The schedule matches v7-det at 80% of its work, but that is not significant either. Not pursued further.

### privrank: a reranker trained on privileged labels (2026-12-11)

**Why.** On the hard track v7 solves almost nothing before its decoder pool is complete (complete at guess 9.7 in won games, 12.3 in lost ones; 0.1 targets solved before that), and after that it wastes only about one guess (0.8 in wins, 1.2 in losses). The reranker, RL, calibration, planner and allocation all acted mostly on decisions or late turns, where at most about one guess is recoverable, and the reranker was trained to copy v7, so it could at best tie it. In the middle game v7 picks probes from a thin pool: median 1 consistent decoder at turns 7–9, none on 25–39% of turns 6–10.

**What.** `mystic_wordle/privrank.py` keeps v7's inference and candidate list (top-32 probes plus top-32 hypothesised words, `full_candidates`) and replaces v7's pick on probe turns before complete coverage when a value network predicts a better candidate by more than a margin. Everywhere else it plays v7's guess, and with margin = inf it plays exactly like the control (tested).

**Label** (`mystic_wordle/privileged.py`, computed by code from the hidden truth of training games): after the candidate's true feedback, log of the posterior mass of (a) the true decoder and its 325 one-swap variants and (b) other consistent decoders that CP-SAT finds at that state when the truth is cut from the model (30 units of work, unused letters averaged over 4 random completions). Each decoder weighs prod_i (consistent words for target i), v7's own particle weight. Target = label − 2.08 × solves (v7's exchange rate, 3 bits per solve); lower is better. The network sees only play-time features: rerank.py's 31 features plus 6 from the guess history (37 in all) (how many indistinguishable letters the guess separates, new letters, new letter positions, repeats).

**Pipeline (PACE, 13 jobs of 16 CPUs; the embers QOS caps submitted jobs per user):** `bash scripts/run_privrank.sh` submits 300 train-split v7-det games with candidate sets (`pr_demos.slurm`, 4 tasks) → labels (`pr_label.slurm`, 4 tasks) → training and the offline gate (`pr_train.slurm`) → paired val runs of privrank and its control (`pr_eval.slurm`, 2 tasks each, AGENT=privrank / control). The control is v7-det with `full_candidates`, which plays exactly like privrank until its first override. More games: `sbatch --array=2-3 --export=ALL,AGENT=privrank pr_eval.slurm` (games 50–99); test: `SPLIT=test`. Report: `python scripts/privrank_report.py --split val`. A preempted task is resubmitted with `--array=<task>` and resumes (drop a cut-off last line of its file first).

**Labels.** In turns 0–5, candidate labels spread 5–10 nats, with v7's pick often in the middle of the range. From about turn 6 they are flat: even CP-SAT given the truth finds no other consistent decoder, so v7's difficulty there is finding the decoder, not missing information.

**Offline gate (held-out train games, 315 states): passed.** At the margin chosen on dev (0.1 nats), privrank overrides v7 in 178 states. The label of its pick is lower than v7's in 117 states and higher in 53 (sign test p = 1e-6). Mean gain is 0.17 nats per state, against 2.5 nats for an oracle pick.

**Results (hard track, N + 12, PACE; control = v7-det with `full_candidates`, same games and seeds):**

| Games | privrank v1 | control | Games only privrank won / only control won | Sign test |
|---|---|---|---|---|
| val, games 0–99 per N (500) | 401 = 80.2% | 381 = 76.2% | 74 / 54 | p = 0.09 |
| test, games 0–49 per N (250; the planned test) | 205 = 82.0% | 187 = 74.8% | 39 / 21 | p = 0.027 |
| test, games 50–99 per N (250; played later) | 207 = 82.8% | 185 = 74.0% | 42 / 20 | p = 0.007 |
| test, games 100–149 per N (250; played later) | 202 = 80.8% | 182 = 72.8% | 42 / 22 | p = 0.017 |
| **test, all (750)** | **614 = 81.9% (78.9–84.5%)** | **554 = 73.9% (70.6–76.9%)** | **123 / 63** | **p = 1.3e-5** |
| val + test (1,250) | 1,015 = 81.2% (78.9–83.3%) | 935 = 74.8% (72.3–77.1%) | 197 / 117 | p = 7e-6 |

- The model and margin were fixed before any val or test game and never changed. Test games 0–49 were the planned test. Games 50–99 and 100–149 were played later as fresh test sets for v2 and v3, with v1 unchanged, so all three test samples are clean measurements of v1, and each is significant on its own.
- The control matches the earlier PACE v7-det run (75.6% on val games 0–49) within 2 games, and every test game in which privrank never overrode matches the control guess for guess (14 of 14).
- **By N (test, 750 games):** N = 4 is flat (99/150 vs 100/150). N = 5–8 gain about 10 points (515/600 vs 454/600).
- **How it acts:** about 5.5 overrides per game, on turns 0–11. It changes the first guess in about 78% of games.
- **Open question:** coverage is not consistently complete any earlier (val 10.53 vs 10.38, test 10.43 vs 10.60), so the gain does not come from finishing inference sooner, as the motivation assumed. Where it does come from (the opening, better-informed commits, other) is not yet analysed.
- **Compute:** privrank runs v7-det's search unchanged (same per-turn CP-SAT budget) plus a small MLP. Games differ in length, so check work per game with `python scripts/compare_runs.py 'results/privrank/test-control-h*.jsonl' 'results/privrank/test-privrank-h*.jsonl'`.
- **Against the 90% target:** not reached at equal compute. With twice the search, privrank reaches 88.8% (section "privrank v3 and twice the search"). privrank is the first learned model that significantly beats v7-det.

### privrank v2 (2026-12-12): no gain over v1

Three changes to v1, nothing else (same label, features, candidates and margin rule):

1. **DAgger data.** v1 was trained only on states v7 reaches; after its first override it plays from states it never saw. privrank-v1 plays 300 new train games (games 60–119 of each N), recording its candidates. Those states are labelled the same way, with v7's pick at each state as the reference. v2 trains on both sets (600 games).
2. **Ensemble.** 5 networks, same split, different seeds; their predictions are averaged for the margin, the gate and in play (`--ensemble 5`).
3. **N = 4 option.** `skip_n` leaves the listed N to v7. Without overrides privrank plays exactly like the control, so this variant's result is read off the control's games (`privrank_report.py --skip-n 4`); it needs no extra runs.

**Selection rule (fixed before any v2 game).** Pick one of v1, v2 and v2 without N = 4 by wins against the control on the 500 val games (games 0–99 of each N). Report the pick's result on 250 **fresh test games** (games 50–99 of each N, never played before). The test runs of v1, v2 and the control start alongside the val run, but only val decides.

**Run (PACE):** `bash scripts/run_privrank_v2.sh` submits 19 jobs: demos-v1 → labels-v1 → train v2 (gate) → val v2 and test v2, plus test v1 and test control at once. Reports:

```
python scripts/privrank_report.py --split val --model privrank-v2 --compare privrank --skip-n 4
python scripts/privrank_report.py --split test --games 50 99 --model privrank-v2 --compare privrank --skip-n 4
```

**Results.** Offline gate passed (held-out: better 311 / worse 166, p = 3e-11, mean −0.21 nats; v1: −0.17). Margin 0.0 on dev, so v2 overrides about 9 times per game, in every game (v1: 5.5).

| Games | v2 | v2 without N = 4 | v1 | control |
|---|---|---|---|---|
| val, games 0–99 (500) | 412 = 82.4% (85 / 54 vs control, p = 0.011) | 412 = 82.4% (64 / 33, p = 0.002) | 401 = 80.2% | 381 = 76.2% |
| test, games 50–99 (250, fresh) | 202 = 80.8% (39 / 22, p = 0.040) | 206 = 82.4% (35 / 14, p = 0.004) | 207 = 82.8% | 185 = 74.0% |

v2 vs v1: +11 on val (63 / 52, p = 0.35), −5 on test (20 / 25, p = 0.55). The selection rule tied (v2 and v2 without N = 4 both 412 on val; no tie-break was set), and neither beats v1. So DAgger data and the ensemble raise the offline gate but not wins: **v1 stays the reported model; v2 is an ablation.** The offline gate does not predict online gains between versions.

### privrank v3 and twice the search (2026-12-13): v3 no gain; twice the search 88.8%

Two routes toward +5 points over v1, run together (`bash scripts/run_privrank_v3.sh`, 35 jobs):

- **A. v3, equal compute.** v1's model sees little of what the label offers (about 0.2 of 2.1 nats per state for the oracle pick), so v3 adds what v1 could not see: 6 features of v7's own decoder pool per candidate (`privileged.pool_features`: how uncertain the candidate's letters still are, how many different decodings of it the pool holds and their entropy, whether the pool is v7's inconsistent fallback). Every privrank turn now records them (`decision["poolfeat"]`). Training adds a list-wise loss (`--loss both`: MSE plus cross-entropy between softmax(−target / 0.5) and softmax(−prediction)), which weights telling the best candidates apart. Data: privrank-v1 plays 600 new train games (games 120–239 of each N); 5 networks; v1 and v2 checkpoints still load and play unchanged (feature set "v1").
- **B. Twice the search.** privrank-v1 and the control with twice v7-det's CP-SAT work per turn (cp_det 110.6, boost 154.8; `pr_eval.slurm` CP_DET / BOOST) on test games 0–99, paired with the 1x runs. A compute result, not a model result: it shows whether the learned gain holds with more search, and what more search buys.

**Fixed before any run.** A: v3 improves on v1 if it wins more of the 500 val games (games 0–99) than v1; its reported result is v3 vs v1 and vs the control on fresh test games 100–149 (never played). B: privrank-2x vs control-2x, and vs v1 at 1x, on test games 0–99.

```
python scripts/privrank_report.py --split val --model privrank-v3 --compare privrank
python scripts/privrank_report.py --split test --games 100 149 --model privrank-v3 --compare privrank
python scripts/privrank_report.py --split test --games 0 99 --model privrank-2x --control control-2x --compare privrank
python scripts/privrank_report.py --split test --games 0 99 --model control-2x --compare control
```

**A. v3: no gain over v1 (fails the rule).** Offline gate passed (held-out: better 255 / worse 155, p = 9e-7, mean −0.23 nats against v1's −0.17); margin 0.0, about 8.7 overrides per game.

| Games | v3 | v1 | control |
|---|---|---|---|
| val, games 0–99 (500) | 394 = 78.8% | 401 = 80.2% | 381 = 76.2% |
| test, games 100–149 (250, fresh) | 200 = 80.0% (40 / 22 vs control, p = 0.03) | 202 = 80.8% | 182 = 72.8% |

v3 vs v1: −7 on val (55 / 62, p = 0.58), −2 on fresh test (24 / 26). v3 still beats v7-det on fresh test, but not v1. With v2 this is the second time that a better offline gate does not give more wins: the offline gate tells whether a model beats v7, not which of two models is better.

**B. Twice the search: 88.8%** (test games 0–99, 500 paired games):

| Run | Wins | Compared with | Only this run won / only the other won | Sign test |
|---|---|---|---|---|
| **privrank v1, 2x search** | **444 = 88.8% (85.7–91.3%)** | control, 2x | 61 / 36 | **p = 0.014** |
| | | privrank v1, 1x (412 = 82.4%) | 63 / 31 | p = 0.001 |
| control (v7-det), 2x search | 419 = 83.8% (80.3–86.8%) | control, 1x (372 = 74.4%) | 82 / 35 | p = 1.7e-5 |

- The learned gain holds with more search: +5.0 points over v7-det at 2x (+8 at 1x). By N at 2x: N = 4 76 vs 74, N = 5 89 vs 84, N = 6 88 vs 84, N = 7 95 vs 86, N = 8 96 vs 91 (of 100).
- More search alone gives v7-det +9.4 points, and coverage completes earlier (control 9.97 at 2x vs 10.64 at 1x; privrank 9.80 vs 10.44).
- 88.8% is a compute result (twice the CP-SAT work per turn, about twice the time per game), not a better model. It is 1.2 points short of 90%.

### Next steps

1. **Toward 90%.** privrank v1 at twice the search reaches 88.8%; 3x or 4x search would likely pass 90% (a compute result). At equal compute, v2 and v3 did not improve on v1, and the offline gate does not rank versions, so the next model change needs an online signal (for example labels that look more than one guess ahead, or the reason for v1's gain: it is not earlier coverage). Also open: N = 4, where privrank is flat or slightly worse than v7.
2. **Ablations (section 9), on both tracks with v7-det:** match-total-only feedback, a fixed cipher across games, per-position colors, varying N and budget. The identity cipher is done for the exact solver and the reranker at N + 16.
3. **Tighter hard-track numbers:** `scripts/run_hard_track.sh 50 50` (plays only the missing games), on a big machine.
4. **Write-up (plan step 8).** Report compute per game (deterministic units or wall-clock seconds) next to win rates.
5. **Store the checkpoints and demos** somewhere the group can reach. They are git-ignored, and `rerank.pt` is 86 KB.
6. **CP-SAT crash (macOS / Python 3.14, ortools 9.15.6755):** `GameModel.solve` retries without hints and otherwise treats the turn as a timeout. Recurrences are logged in `turn_stats[*].solver_errors`.

### Plan: a model that beats v7-det at N + 12

What the earlier attempts showed:
- The plain behaviour clone failed even without a cipher: it had to infer the posterior from raw history and pick one word out of 120k.
- The reranker matched v7 but couldn't beat it: imitation only reaches the teacher.
- RL found no gain at N + 16: there was almost no room, and the reward was noisy.

So the plan keeps v7's exact posterior as the model's input, works on the hard track where there is room, and learns from **search**, which can exceed the teacher, rather than from imitation.

0. **Loss analysis: done (2026-12-05), gate passed.** v7 acts on overconfident beliefs from small or inconsistent particle pools; only 2 of 30 losses are pure inference failures.
0b. **Calibrated v7: done, not significant** (78.0% vs 74.8%, p = 0.39 on 250 val games). Kept as an optional component.
1. **Rollout planner, no learning yet: done, negative** (section "Planner"): no gain once harm on won games is counted; its lookahead is overconfident about letters not yet seen.
2. **Learned policy and value (the model).** A small set transformer over the candidate shortlist plus budget and per-target posterior summaries, with a policy head and a P(win) value head. Train it by expert iteration: the policy learns from the planner's search results (not v7's choices), and the value from game outcomes, on train-pool self-play. Then let the network guide the search (prior and leaf values) and iterate. Gate: beats v7-det on val with significance, then a single test-pool run.
3. **Optional: amortized inference.** A belief network (cipher and target heads, supervised with the true hidden state on cheap trajectories) to warm-start or replace CP-SAT. The claim there would be equal win rate at a fraction of the compute.
4. **Done instead: privrank (2026-12-11).** Rather than expert iteration, a value network over v7's own candidates, trained on labels computed from the hidden truth of training games and acting only on probe turns before complete coverage. It beats v7-det on test (82.0% vs 74.8%, p = 0.027). Section "privrank".

Protocol: val for development, test only once per final method, paired seeds, both tracks, the full budget curve, and compute per game.

### Repository hygiene

`.gitignore` keeps the virtual environment, caches, logs, zips and generated training artefacts (`results/demos/`, checkpoints, run directories) out of git. Study results (`results/budget*/`) are small and tracked.
