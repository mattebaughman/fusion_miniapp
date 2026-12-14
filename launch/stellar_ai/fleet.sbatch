#!/bin/bash
#SBATCH --job-name=fusion-fleet
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@240
#SBATCH --output=fusion-miniapp-fleet-%j.out

# Submit from the checkout root, or export FUSION_MINIAPP_DIR. Choose an
# account and a node count at submission. One allocation runs one layout.
set -euo pipefail
umask 077
: "${FUSION_ENV:?set FUSION_ENV to the campaign Python environment}"
: "${FUSION_SCRATCH:?set FUSION_SCRATCH to an absolute shared directory}"
cd "${FUSION_MINIAPP_DIR:-$SLURM_SUBMIT_DIR}"
export PATH="$FUSION_ENV/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
root="$FUSION_SCRATCH/fusion-miniapp/stellar-${SLURM_JOB_ID}-${SLURM_RESTART_COUNT:-0}"
echo "Fleet directory $root"
exec "$FUSION_ENV/bin/python" launch/stellar_ai/suite.py --job "$root" "$@"
