#!/bin/bash
# Both routes on PACE, from the project root:   bash scripts/run_privrank_v3.sh
#
# B. More search: privrank-v1 and the control with twice v7-det's CP-SAT work per turn
#    (cp_det 110.6, boost 154.8), test games 0-99 of each N, paired with the 1x runs.   8 tasks, now
#
# A. v3 at equal compute (features of v7's own decoder pool + list-wise loss):
#    1. demos-v3d: privrank-v1 plays 600 new train games (games 120-239 of each N),
#       recording candidates and pool features                                        8 tasks, now
#    2. labels-v3d                                                                     8 tasks, after 1
#    3. train v3: --features v3 --loss both, 5 networks, offline gate                  1 job,   after 2
#    4. val v3: games 0-99 of each N (paired with val v1 and control)                  4 tasks, after 3
#    5. fresh test games 100-149 of each N (never played): v1 and control now, v3 after 3   6 tasks
# 35 jobs. If the gate fails, train exits 3 and the v3 runs are cancelled; FORCE=1 runs them anyway.
#
# Fixed before any run:
#   A: v3 improves on v1 if it wins more of the 500 val games than v1 (paired); its reported test
#      result is v3 vs v1 (and vs the control) on the fresh test games 100-149.
#   B: v1-2x vs control-2x and vs v1 at 1x on test games 0-99 (500); a compute result, not a model result.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/privrank models
id() { echo "${1%%;*}"; }
[ -f models/privrank-v1.pt ] || { echo "models/privrank-v1.pt is missing"; exit 1; }
X2="CP_DET=110.6,BOOST=154.8"

# B
b1=$(id "$(sbatch --parsable --array=0-3 --export=ALL,AGENT=privrank,$X2,TAG=privrank-2x,SPLIT=test pr_eval.slurm)")
b2=$(id "$(sbatch --parsable --array=0-3 --export=ALL,AGENT=control,$X2,TAG=control-2x,SPLIT=test pr_eval.slurm)")
echo "B: test 0-99 at 2x search: privrank-v1 $b1, control $b2"

# A
demos=$(id "$(sbatch --parsable --array=0-7 --export=ALL,AGENT=privrank,CKPT=models/privrank-v1.pt,START=120,TAG=v3d pr_demos.slurm)")
label=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$demos --array=0-7 \
              --export=ALL,DEMOS='results/privrank/demos-v3d-c*.jsonl',TAG=v3d,SHARDS=8 pr_label.slurm)")
train=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$label \
              --export=ALL,OUT=models/privrank-v3.pt,ENSEMBLE=5,FEATURES=v3,LOSS=both,LABELS='results/privrank/labels-v3d-s*.jsonl',FORCE=${FORCE:-} pr_train.slurm)")
valv3=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$train --array=0-3 \
              --export=ALL,AGENT=privrank,CKPT=models/privrank-v3.pt,TAG=privrank-v3 pr_eval.slurm)")
testv3=$(id "$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$train --array=4-5 \
              --export=ALL,AGENT=privrank,CKPT=models/privrank-v3.pt,TAG=privrank-v3,SPLIT=test pr_eval.slurm)")
testv1=$(id "$(sbatch --parsable --array=4-5 --export=ALL,AGENT=privrank,SPLIT=test pr_eval.slurm)")
testc=$(id "$(sbatch --parsable --array=4-5 --export=ALL,AGENT=control,SPLIT=test pr_eval.slurm)")
echo "A: demos $demos -> labels $label -> train $train -> val v3 $valv3, test v3 $testv3"
echo "   fresh test games 100-149: v1 $testv1, control $testc"
echo "watch: squeue -u \$USER"
echo "B:      python scripts/privrank_report.py --split test --games 0 99 --model privrank-2x --control control-2x --compare privrank"
echo "        python scripts/privrank_report.py --split test --games 0 99 --model control-2x --compare control"
echo "A val:  python scripts/privrank_report.py --split val --model privrank-v3 --compare privrank"
echo "A test: python scripts/privrank_report.py --split test --games 100 149 --model privrank-v3 --compare privrank"
