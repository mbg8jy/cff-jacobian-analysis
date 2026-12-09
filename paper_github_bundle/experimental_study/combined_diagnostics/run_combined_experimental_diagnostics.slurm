#!/bin/bash
# =============================================================================
# One array task = one experimental kinematic point.
#
# Each task computes the KM15-reference Jacobian metrics and then performs the
# 8-CFF, 200-replica LBFGS extraction against experimental {XS,BSA}.
#
# Run from this folder on Rivanna:
#
#   mkdir -p logs
#   sbatch run_combined_experimental_diagnostics.slurm
#
# After the array finishes:
#
#   python3 aggregate_experimental_combined_diagnostics.py
# =============================================================================

#SBATCH --job-name=exp_combined
#SBATCH --partition=standard
#SBATCH --account=spinquest_standard
#SBATCH --array=0-82
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/combined_%A_%a.out
#SBATCH --error=logs/combined_%A_%a.err

set -euo pipefail

module purge
module load gcc/11.4.0
module load openmpi/4.1.4
module load python/3.11.4
module load apptainer pytorch/2.7.0

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
DATA_CSV="${DATA_CSV:-$PROJECT_ROOT/experimental_study/data_preparation/experimental_dvcs_final.csv}"
SWEEP_DIR="${SWEEP_DIR:-$SCRIPT_DIR/combined_experimental_sweep}"
JOBLIST="$SWEEP_DIR/joblist.json"
KM15_CSV="${KM15_CSV:-$SWEEP_DIR/km15_reference_cffs.csv}"
OUTDIR="$SWEEP_DIR/point_outputs"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

mkdir -p "$SCRIPT_DIR/logs" "$SWEEP_DIR" "$OUTDIR"

if [ "$TASK_ID" -eq 0 ] && [ ! -f "$JOBLIST" ]; then
    python3 "$SCRIPT_DIR/build_experimental_combined_joblist.py" \
        --csv "$DATA_CSV" \
        --outdir "$SWEEP_DIR"
fi

for _ in $(seq 1 120); do
    [ -f "$JOBLIST" ] && break
    sleep 5
done
if [ ! -f "$JOBLIST" ]; then
    echo "Timed out waiting for $JOBLIST"
    exit 2
fi

N_JOBS="$(python3 - <<PY
import json
print(len(json.load(open("$JOBLIST"))))
PY
)"
if [ "$N_JOBS" -ne 83 ]; then
    echo "Expected 83 experimental kinematic points, found $N_JOBS in $JOBLIST."
    echo "Edit #SBATCH --array if the prepared experimental CSV intentionally changed."
    exit 2
fi

if [ "$TASK_ID" -eq 0 ] && [ ! -f "$KM15_CSV" ]; then
    python3 "$SCRIPT_DIR/build_km15_reference_cffs.py" \
        --joblist "$JOBLIST" \
        --out "$KM15_CSV"
fi

for _ in $(seq 1 120); do
    [ -f "$KM15_CSV" ] && break
    sleep 5
done
if [ ! -f "$KM15_CSV" ]; then
    echo "Timed out waiting for $KM15_CSV"
    exit 2
fi

apptainer exec "$CONTAINERDIR/pytorch-2.7.0.sif" bash -c "
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd \"$SCRIPT_DIR\"
export PYTHONPATH=\"$PROJECT_ROOT/multikinematic_extractions:$PROJECT_ROOT/jacobian_computation:\${PYTHONPATH:-}\"

python3 experimental_combined_worker.py \
    --joblist \"$JOBLIST\" \
    --task-id \"$TASK_ID\" \
    --outdir \"$OUTDIR\" \
    --km15-csv \"$KM15_CSV\" \
    --n-replicas ${N_REPLICAS:-200} \
    --n-procs \"$SLURM_CPUS_PER_TASK\" \
    --lbfgs-steps ${LBFGS_STEPS:-200} \
    --base-seed ${BASE_SEED:-3333}
"
