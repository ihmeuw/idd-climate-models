#!/bin/bash
# Combine the one-year ERA5 CLIMADA input files into 5-year files (07_combine_era5_yearly_to_5yr.py).
# Usage: RUN_ROOT=<one-year ERA5 run output root> sbatch [--dependency=afterany:<orchestrator job>] run_era5_combine_5yr.sbatch
# Rerunning keeps finished files and fills any gaps.
#SBATCH -J era5_combine_5yr
#SBATCH -p all.q
#SBATCH -A proj_rapidresponse
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 4:00:00
#SBATCH -o /mnt/share/scratch/users/%u/era5_combine_5yr_%j.log
set -euo pipefail
D=/mnt/share/homes/mfiking/github_repos/idd-climate-models/src/idd_climate_models/01_process_raw_through_climada_input
PY=/mnt/share/code/mfiking/miniconda3/envs/climada_env/bin/python
export PYTHONUNBUFFERED=1
echo "combine on $(hostname) $(date); run root ${RUN_ROOT:?set RUN_ROOT}"
# Optional: COUNTS=<wide one-year count table> (default all-agency IBTrACS), FIRST_YEAR / LAST_YEAR (5-year periods inside),
# VARIANT=<tc_risk variant folder> (default deg1p0), FRACTIONAL=1 (runs with fractional storm counts),
# AXISYMMETRIC_WIND=1 (carry tc_risk's v_trks for CLIMADA's ER11 wind field)
EXTRA=()
[ -n "${COUNTS:-}" ] && EXTRA+=(--counts "$COUNTS")
[ -n "${FIRST_YEAR:-}" ] && EXTRA+=(--first_year "$FIRST_YEAR")
[ -n "${LAST_YEAR:-}" ] && EXTRA+=(--last_year "$LAST_YEAR")
[ -n "${VARIANT:-}" ] && EXTRA+=(--variant "$VARIANT")
[ "${FRACTIONAL:-}" = 1 ] && EXTRA+=(--fractional)
[ "${AXISYMMETRIC_WIND:-}" = 1 ] && EXTRA+=(--axisymmetric_wind)
$PY $D/07_combine_era5_yearly_to_5yr.py --run_root "$RUN_ROOT" --workers 8 ${EXTRA[@]+"${EXTRA[@]}"}
