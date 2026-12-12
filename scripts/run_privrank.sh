#!/bin/bash
# Submit the whole privrank chain on PACE, from the project root:
#   bash scripts/run_privrank.sh
#
#   demos (4 tasks) -> labels (4 tasks) -> train + offline gate -> val run of privrank (2 tasks)
#   control val run (2 tasks), submitted now: it does not depend on training.
# 13 jobs in all, 16 CPUs each (the embers QOS caps how many jobs a user may have submitted).
#
# Each step starts only if the previous one succeeded (afterok). If the offline gate fails,
# train exits 3 and the privrank val run is cancelled (--kill-on-invalid-dep); see
# logs/slurm-mws-pr-train-<job>.out. FORCE=1 runs the val run anyway.
# SKIP_DEMOS=1: demos already in results/privrank/ (labels start at once).
# SKIP_CONTROL=1: do not submit the control run (e.g. it already finished).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/privrank models
id() { echo "${1%%;*}"; }

dep=""
if [ -z "${SKIP_DEMOS:-}" ]; then
  demos=$(id "$(sbatch --parsable pr_demos.slurm)")
  dep="--dependency=afterok:$demos"
  echo "demos:   $demos"
fi
label=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes $dep pr_label.slurm)")
echo "labels:  $label"
train=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$label \
              --export=ALL,FORCE=${FORCE:-} pr_train.slurm)")
echo "train:   $train"
evalp=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$train \
              --export=ALL,AGENT=privrank pr_eval.slurm)")
echo "privrank val run: $evalp"
if [ -z "${SKIP_CONTROL:-}" ]; then
  evalc=$(id "$(sbatch --parsable --export=ALL,AGENT=control pr_eval.slurm)")
  echo "control val run:  $evalc"
fi
echo "watch: squeue -u \$USER    report: python scripts/privrank_report.py --split val"
