#!/bin/bash
#SBATCH --job-name=pseudo_finalize
#SBATCH --partition=standard
#SBATCH --account=spinquest_standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/combined_finalize_%j.out
#SBATCH --error=logs/combined_finalize_%j.err

set -euo pipefail

module purge
module load gcc/11.4.0
module load openmpi/4.1.4
module load python/3.11.4

STUDY_ROOT="${STUDY_ROOT:-$SLURM_SUBMIT_DIR}"
RUN_DIR="${RUN_DIR:?RUN_DIR must be exported by run_combined_study.slurm}"

cd "$STUDY_ROOT"
export PYTHONPATH="$STUDY_ROOT:${PYTHONPATH:-}"

python3 aggregate_combined_results.py \
    --indir "$RUN_DIR/combined_outputs" \
    --outdir "$RUN_DIR/diagnostics" \
    --make-html
