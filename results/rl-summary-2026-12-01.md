# RL fine-tune of the reranker (2026-12-01)

**Result: no gain.** Twelve rounds of REINFORCE did not make the reranker better than the
reranker it started from, or than the exact solver it copies. Over val and test together the RL
policy won 433 of 500 games, the reranker 438 and the exact solver 448. None of these gaps is
significant (paired sign tests below). The reranker (checkpoints/rerank.pt) stays the learned
agent to report.

## What was run

`scripts/train_rl.py`, started from the reranker:
- RLOO REINFORCE: 64 train-pool games per round (random cipher, N cycling 4..8), each played twice;
  advantage = return minus the other rollout's return, scaled by its std.
- Exploration only on endgame turns (slack = budget left - unsolved targets <= 6): the guess is
  sampled from softmax(logits / 3); every other turn takes the argmax, as at evaluation.
- Loss = policy gradient + 0.5 x the tie-aware cloning loss on 256 expert decisions per step,
  4 Adam steps per round (lr 3e-4), 12 rounds (1,536 training games).
- Exact solver budget per call: 25 s CP-SAT, as for every other row. One c7a.16xlarge,
  64 workers, 3.4 h including both evaluations, about $11.

Evaluation: `scripts/evaluate.py --agents rerank` with checkpoints/rl/rl.pt (round 11), same 250
val and 250 test games (same seeds) as the other agents. Raw rows: results/val-rl.jsonl,
results/test-rl.jsonl (their agent field says "rerank"; it is the RL checkpoint).

## Training curve (results/rl-rounds.jsonl)

Win rate here includes the sampled endgame turns, so it is not the greedy policy's win rate.

| round | win rate | mean return | sampled turns | deviations from argmax | pg loss | bc loss | minutes |
|---|---|---|---|---|---|---|---|
| 0 | 0.828 | 6.75 | 1066 | 106 | -0.0768 | 0.0006 | 13.4 |
| 1 | 0.867 | 7.06 | 1112 | 122 | -0.0503 | 0.0002 | 15.0 |
| 2 | 0.852 | 6.90 | 1101 | 128 | -0.0547 | 0.0003 | 13.5 |
| 3 | 0.852 | 7.04 | 1056 | 84 | -0.0334 | 0.0059 | 12.3 |
| 4 | 0.914 | 7.28 | 977 | 68 | -0.0751 | 0.0273 | 11.4 |
| 5 | 0.914 | 7.20 | 1054 | 50 | 0.0045 | 0.0003 | 14.6 |
| 6 | 0.906 | 7.21 | 1115 | 72 | 0.0131 | 0.0239 | 12.7 |
| 7 | 0.836 | 6.97 | 1109 | 78 | 0.017 | 0.0255 | 13.1 |
| 8 | 0.883 | 7.15 | 1165 | 53 | -0.0074 | 0.0009 | 14.2 |
| 9 | 0.828 | 6.91 | 1104 | 61 | -0.084 | 0.0008 | 12.9 |
| 10 | 0.859 | 7.02 | 1151 | 82 | -0.0268 | 0.0012 | 12.7 |
| 11 | 0.812 | 6.81 | 1043 | 68 | -0.0125 | 0.0167 | 13.1 |

The curve is flat: win rate moves between 0.81 and 0.91 with no trend, which is the noise of
128 games. Sampling left the argmax on 5-11% of endgame turns, so exploration did happen; the
returns it produced were too noisy for 1,536 games to move the policy.

## Paired comparison on the same games

### val: rl vs exact (250 paired games)
| N | rl | exact |
|---|---|---|
| 4 | 42/50 | 48/50 |
| 5 | 42/50 | 42/50 |
| 6 | 43/50 | 43/50 |
| 7 | 41/50 | 45/50 |
| 8 | 47/50 | 46/50 |
| all | 215/250 | 224/250 |
both won 199, both lost 10, rl only 16, exact only 25, sign test p = 0.21

### val: rl vs rerank (250 paired games)
| N | rl | rerank |
|---|---|---|
| 4 | 42/50 | 45/50 |
| 5 | 42/50 | 42/50 |
| 6 | 43/50 | 45/50 |
| 7 | 41/50 | 45/50 |
| 8 | 47/50 | 46/50 |
| all | 215/250 | 223/250 |
both won 195, both lost 7, rl only 20, rerank only 28, sign test p = 0.31

### test: rl vs exact (250 paired games)
| N | rl | exact |
|---|---|---|
| 4 | 43/50 | 44/50 |
| 5 | 40/50 | 44/50 |
| 6 | 42/50 | 46/50 |
| 7 | 45/50 | 43/50 |
| 8 | 48/50 | 47/50 |
| all | 218/250 | 224/250 |
both won 204, both lost 12, rl only 14, exact only 20, sign test p = 0.39

### test: rl vs rerank (250 paired games)
| N | rl | rerank |
|---|---|---|
| 4 | 43/50 | 43/50 |
| 5 | 40/50 | 39/50 |
| 6 | 42/50 | 42/50 |
| 7 | 45/50 | 44/50 |
| 8 | 48/50 | 47/50 |
| all | 218/250 | 215/250 |
both won 205, both lost 22, rl only 13, rerank only 10, sign test p = 0.68

Pooled and losses:

- pooled val+test rl vs exact: rl only 30, exact only 45, p = 0.11
- pooled val+test rl vs rerank: rl only 33, rerank only 38, p = 0.64
- val rl: 250 games, lost 35, one target short 15
- val exact: 250 games, lost 26, one target short 10
- val rerank: 250 games, lost 27, one target short 11
- test rl: 250 games, lost 32, one target short 21
- test exact: 250 games, lost 26, one target short 15
- test rerank: 250 games, lost 35, one target short 27

## RL agent, val pool

| agent | cipher | N | games | full solve (95% CI) | per-target solve (95% CI) | guesses used | rejections/game | final cipher acc | identified after B-N | identified at end | s/game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rl | random | 4 | 50 | 0.84 (0.71-0.92) | 0.95 (0.92-0.98) | 17.4 | 0.0 | 0.87 | - | - | 276 |
| rl | random | 5 | 50 | 0.84 (0.71-0.92) | 0.93 (0.87-0.98) | 18.3 | 0.0 | 0.86 | - | - | 293 |
| rl | random | 6 | 50 | 0.86 (0.74-0.93) | 0.93 (0.87-0.99) | 18.9 | 0.0 | 0.85 | - | - | 303 |
| rl | random | 7 | 50 | 0.82 (0.69-0.90) | 0.93 (0.88-0.99) | 19.9 | 0.0 | 0.88 | - | - | 320 |
| rl | random | 8 | 50 | 0.94 (0.84-0.98) | 0.98 (0.96-1.00) | 19.8 | 0.0 | 0.88 | - | - | 292 |

## RL agent, test pool

| agent | cipher | N | games | full solve (95% CI) | per-target solve (95% CI) | guesses used | rejections/game | final cipher acc | identified after B-N | identified at end | s/game |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rl | random | 4 | 50 | 0.86 (0.74-0.93) | 0.91 (0.84-0.98) | 17.5 | 0.0 | 0.79 | - | - | 284 |
| rl | random | 5 | 50 | 0.80 (0.67-0.89) | 0.93 (0.89-0.97) | 18.0 | 0.0 | 0.88 | - | - | 293 |
| rl | random | 6 | 50 | 0.84 (0.71-0.92) | 0.97 (0.94-0.99) | 18.9 | 0.0 | 0.87 | - | - | 301 |
| rl | random | 7 | 50 | 0.90 (0.79-0.96) | 0.99 (0.97-1.00) | 19.8 | 0.0 | 0.88 | - | - | 301 |
| rl | random | 8 | 50 | 0.96 (0.87-0.99) | 0.99 (0.99-1.00) | 19.8 | 0.0 | 0.90 | - | - | 286 |

## Why it did not help, and what would

- Reward per game is dominated by things the endgame choice cannot change (how fast the
  solver pins the cipher), so the leave-one-out advantage is mostly noise. Two rollouts per game
  and 64 games per round give few informative pairs: in a pair that both win or both lose the
  advantage is near zero.
- The cloning term (weight 0.5) keeps the policy close to the solver, which is the target RL
  was meant to beat.
- What would be needed: many more games (each takes ~5 min of CP-SAT time), more rollouts per
  game (k = 8), and a reward closer to the decision (solved targets by end, not the win bonus).
  That is days of 64-core compute, outside the time box for this project.

