#!/bin/bash
# =============================================================================
# One-command combined repeatable pseudodata study.
#
# One array task = one selected kinematic point.  Each task computes Jacobian
# diagnostics and runs all configured observable-subset extractions for that
# point, so no later Jacobian/extraction merge is needed.
#
# Usage:
#   mkdir -p logs
#   sbatch --export=ALL,CONFIG=configs/baseline_uncertainty.json run_combined_study.slurm
#
# CONFIG is required.  This intentionally avoids silently falling back to the
# template/baseline configuration when an --export value is mistyped.
# =============================================================================

#SBATCH --job-name=pseudo_combined_submit
#SBATCH --partition=standard
#SBATCH --account=spinquest_standard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0-00:30:00
#SBATCH --output=logs/combined_submit_%j.out
#SBATCH --error=logs/combined_submit_%j.err

set -euo pipefail

module purge
module load gcc/11.4.0
module load openmpi/4.1.4
module load python/3.11.4

STUDY_ROOT="${STUDY_ROOT:-$SLURM_SUBMIT_DIR}"
if [ -z "${CONFIG:-}" ]; then
    echo "ERROR: CONFIG is required."
    echo "Example:"
    echo "  sbatch --export=ALL,CONFIG=configs/baseline_uncertainty.json run_combined_study.slurm"
    exit 2
fi
CONFIG_ABS="$(python3 - <<PY
from pathlib import Path
p = Path("$CONFIG").expanduser().resolve()
if not p.exists():
    raise SystemExit(f"CONFIG file does not exist: {p}")
print(p)
PY
)"
STUDY_NAME="$(python3 - <<PY
import json
from pathlib import Path
cfg=json.load(open("$CONFIG_ABS"))
print(cfg.get("study_name", Path("$CONFIG_ABS").stem))
PY
)"
RUN_BASE="${RUN_BASE:-$STUDY_ROOT/runs}"
RUN_DIR="$RUN_BASE/$STUDY_NAME"

mkdir -p "$STUDY_ROOT/logs" "$RUN_DIR"/{combined_outputs,diagnostics,logs}
cp "$CONFIG_ABS" "$RUN_DIR/study_config.json"
cat > "$RUN_DIR/submission_info.txt" <<EOF
submit_job_id=${SLURM_JOB_ID:-unknown}
submit_host=$(hostname)
submit_time=$(date -Is)
study_root=$STUDY_ROOT
run_base=$RUN_BASE
run_dir=$RUN_DIR
config_requested=$CONFIG
config_resolved=$CONFIG_ABS
study_name=$STUDY_NAME
EOF

cd "$STUDY_ROOT"
export PYTHONPATH="$STUDY_ROOT:${PYTHONPATH:-}"

python3 generate_kin_grid.py --config "$RUN_DIR/study_config.json" --out "$RUN_DIR/kin_grid.json"
python3 build_combined_joblist.py \
    --config "$RUN_DIR/study_config.json" \
    --grid "$RUN_DIR/kin_grid.json" \
    --outdir "$RUN_DIR"

N_JOBS="$(python3 - <<PY
import json
print(len(json.load(open("$RUN_DIR/combined_joblist.json"))))
PY
)"
if [ "$N_JOBS" -lt 1 ]; then
    echo "No selected combined jobs generated."
    exit 1
fi
JMAX=$((N_JOBS - 1))

ARRAY_ID="$(sbatch --parsable \
    --array=0-$JMAX \
    --export=ALL,STUDY_ROOT="$STUDY_ROOT",RUN_DIR="$RUN_DIR" \
    combined_point_array.slurm)"

FINAL_ID="$(sbatch --parsable \
    --dependency=afterok:$ARRAY_ID \
    --export=ALL,STUDY_ROOT="$STUDY_ROOT",RUN_DIR="$RUN_DIR" \
    finalize_combined_study.slurm)"

echo "Study root       : $STUDY_ROOT"
echo "Run dir          : $RUN_DIR"
echo "Config requested : $CONFIG"
echo "Config resolved  : $CONFIG_ABS"
echo "Config copied to : $RUN_DIR/study_config.json"
echo "Study name       : $STUDY_NAME"
echo "Selected points  : $N_JOBS"
echo "Combined array   : $ARRAY_ID"
echo "Finalize job     : $FINAL_ID"
