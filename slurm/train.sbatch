#!/usr/bin/env bash
# Template: adjust partition, GPU type and paths to your cluster.
#SBATCH --job-name=pertflow
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=runs/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
CONFIG=${1:-configs/d2000.yaml}
# --resume makes a requeued or restarted job continue from the last checkpoint.
python scripts/train.py "$CONFIG" --resume
