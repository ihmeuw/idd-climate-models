#!/bin/bash
# Full ERA5 tc_risk run (1950-2025, 1.0 deg, 16 five-year periods x 7 basins x 100 draws) through the orchestrator.
#
# Before submitting:
#   1. Write access to /mnt/team/rapidresponse/pub/tropical-storms/tc_risk (input/ and output/).
#   2. /mnt/team/.../climada/input/era5 holds no old track files (the orchestrator stops if it does).
#   3. Dry run first:  DRY_RUN=1 sbatch run_era5_orchestrator.sbatch   (writes nothing; check the log)
# Submit:  sbatch run_era5_orchestrator.sbatch
# Resume after a failure: START_LEVEL=<level> RESUME=1 sbatch run_era5_orchestrator.sbatch
#   (existing outputs are kept; Level 4 skips draws that are already done)
#
# The orchestrator (jobmon client) runs from climada_env; the Slurm tasks run with tropical_cyclones python and
# this repo's src on PYTHONPATH. The orchestrator waits for the workflow (up to 48 h), so it runs on long.q.
#SBATCH -J era5_tc_risk_orchestrator
#SBATCH -p long.q
#SBATCH -A proj_rapidresponse
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 3-00:00:00
#SBATCH -o /mnt/share/scratch/users/%u/era5_tc_risk_orchestrator_%j.log
set -euo pipefail
SCRIPT_DIR=/mnt/share/homes/mfiking/github_repos/idd-climate-models/src/idd_climate_models/01_process_raw_through_climada_input
ORCH_PY=/mnt/share/code/mfiking/miniconda3/envs/climada_env/bin/python
WORKER_PY=/mnt/share/code/mfiking/miniconda3/envs/tropical_cyclones/bin/python
export PYTHONPATH=$(dirname $(dirname $SCRIPT_DIR))
export PYTHONUNBUFFERED=1
EXTRA=()
[ "${DRY_RUN:-0}" = 1 ] && EXTRA+=(--dry_run)
[ "${RESUME:-0}" = 1 ] && EXTRA+=(--allow_existing_era5_outputs)
# OUTPUT_ROOT: write tc_risk/ and climada/ under this folder instead of the team folder (e.g. scratch while
# waiting for tc_risk/ write access; copy into the team folder afterwards)
[ -n "${OUTPUT_ROOT:-}" ] && EXTRA+=(--output_root "$OUTPUT_ROOT")
# ERA5_TIME_BINS: storm count table (long format) to use instead of the default constant-count table,
#   e.g. /mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5/era5_ibtracs_all_agency_time_bins_1yr.csv
[ -n "${ERA5_TIME_BINS:-}" ] && EXTRA+=(--era5_time_bins "$ERA5_TIME_BINS")
# DRAWS_PER_BATCH: draws per Level 4 task (default 10; 50 suits one-year periods)
[ -n "${DRAWS_PER_BATCH:-}" ] && EXTRA+=(--draws_per_batch "$DRAWS_PER_BATCH")
# START_YEAR / END_YEAR: only periods inside these years (e.g. START_YEAR=1970, later END_YEAR=1969)
[ -n "${START_YEAR:-}" ] && EXTRA+=(--start_year "$START_YEAR")
# ERA5_VARIANTS: resolutions to run, e.g. "deg0p25" (default deg1p0)
[ -n "${ERA5_VARIANTS:-}" ] && EXTRA+=(--era5_variants $ERA5_VARIANTS)
[ -n "${END_YEAR:-}" ] && EXTRA+=(--end_year "$END_YEAR")
echo "ERA5 orchestrator on $(hostname) $(date); output root ${OUTPUT_ROOT:-team folder}; counts ${ERA5_TIME_BINS:-default}; draws/batch ${DRAWS_PER_BATCH:-10}; years ${START_YEAR:-1950}-${END_YEAR:-2025}; git $(git -C $SCRIPT_DIR rev-parse --short HEAD) $(git -C $SCRIPT_DIR status --porcelain | wc -l) uncommitted"
$ORCH_PY $SCRIPT_DIR/00_orchestrator.py --data_source era5 --start_level ${START_LEVEL:-1} --end_level 4 \
  --worker_python $WORKER_PY ${EXTRA[@]+"${EXTRA[@]}"}
