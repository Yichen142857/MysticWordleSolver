#!/bin/bash
# privrank v2 on PACE, from the project root:   bash scripts/run_privrank_v2.sh
#
#   1. demos-v1:  privrank-v1 plays 300 new train games (games 60-119 of each N),
#                 recording its candidates (DAgger: the states v1 itself visits)        4 tasks
#   2. labels-v1: privileged labels for those states                                    4 tasks, after 1
#   3. train v2:  v7 labels + v1 labels, ensemble of 5 networks, offline gate          1 job,   after 2
#   4. val v2:    games 0-99 of each N, paired with the existing val control runs      4 tasks, after 3
#   5. fresh test games 50-99 of each N (never played): control and v1 now,
#                 v2 after 3                                                            6 tasks
# 19 jobs. If the gate fails, train exits 3 and the v2 runs are cancelled; FORCE=1 runs them anyway.
#
# Selection rule, fixed before any v2 game: on the 500 val games pick, by wins against the control,
# one of v1 (privrank), v2 (privrank-v2) and v2 with N = 4 left to v7 (--skip-n 4, exact from the
# control's games). The pick's result on the fresh test games 50-99 is the reported test result.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/privrank models
id() { echo "${1%%;*}"; }
[ -f models/privrank-v1.pt ] || { echo "models/privrank-v1.pt is missing"; exit 1; }
[ -n "$(ls results/privrank/labels-s*.jsonl 2>/dev/null)" ] || { echo "v1 labels (results/privrank/labels-s*.jsonl) are missing"; exit 1; }

demos=$(id "$(sbatch --parsable --export=ALL,AGENT=privrank,CKPT=models/privrank-v1.pt,START=60,TAG=v1 pr_demos.slurm)")
echo "demos-v1 (privrank-v1 on train games 60-119): $demos"
label=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$demos \
              --export=ALL,DEMOS='results/privrank/demos-v1-c*.jsonl',TAG=v1 pr_label.slurm)")
echo "labels-v1: $label"
train=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$label \
              --export=ALL,OUT=models/privrank-v2.pt,ENSEMBLE=5,FORCE=${FORCE:-} pr_train.slurm)")
echo "train v2:  $train"
valv2=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$train --array=0-3 \
              --export=ALL,AGENT=privrank,CKPT=models/privrank-v2.pt,TAG=privrank-v2 pr_eval.slurm)")
echo "val v2 (games 0-99):        $valv2"
testv2=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$train --array=2-3 \
              --export=ALL,AGENT=privrank,CKPT=models/privrank-v2.pt,TAG=privrank-v2,SPLIT=test pr_eval.slurm)")
echo "test v2 (games 50-99):      $testv2"
testv1=$(id "$(sbatch --parsable --array=2-3 --export=ALL,AGENT=privrank,SPLIT=test pr_eval.slurm)")
echo "test v1 (games 50-99):      $testv1"
testc=$(id "$(sbatch --parsable --array=2-3 --export=ALL,AGENT=control,SPLIT=test pr_eval.slurm)")
echo "test control (games 50-99): $testc"
echo "watch: squeue -u \$USER"
echo "val:   python scripts/privrank_report.py --split val --model privrank-v2 --compare privrank --skip-n 4"
echo "test:  python scripts/privrank_report.py --split test --games 50 99 --model privrank-v2 --compare privrank --skip-n 4"
