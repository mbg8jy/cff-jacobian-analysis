#!/bin/bash
#SBATCH --job-name=pseudo_point
#SBATCH --partition=standard
#SBATCH --account=spinquest_standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/combined_point_%A_%a.out
#SBATCH --error=logs/combined_point_%A_%a.err

set -euo pipefail

module purge
module load gcc/11.4.0
module load openmpi/4.1.4
module load python/3.11.4
module load apptainer pytorch/2.7.0

STUDY_ROOT="${STUDY_ROOT:-$SLURM_SUBMIT_DIR}"
RUN_DIR="${RUN_DIR:?RUN_DIR must be exported by run_combined_study.slurm}"
JOBLIST="$RUN_DIR/combined_joblist.json"
OUTDIR="$RUN_DIR/combined_outputs"

mkdir -p "$RUN_DIR/logs" "$OUTDIR"

apptainer exec "$CONTAINERDIR/pytorch-2.7.0.sif" bash -c "
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd \"$STUDY_ROOT\"
export PYTHONPATH=\"$STUDY_ROOT:\${PYTHONPATH:-}\"

python3 combined_point_worker.py \
    --config \"$RUN_DIR/study_config.json\" \
    --joblist \"$JOBLIST\" \
    --task-id \"$SLURM_ARRAY_TASK_ID\" \
    --outdir \"$OUTDIR\" \
    --n-procs \"$SLURM_CPUS_PER_TASK\"
"
