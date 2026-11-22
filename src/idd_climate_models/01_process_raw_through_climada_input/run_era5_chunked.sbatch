#!/bin/bash
# ERA5 tc_risk in year chunks, keeping disk use low: for each chunk, run the orchestrator (Levels 1-4, one-year
# periods), check that every draw finished, then delete that chunk's staged input copies (Level 2 output, read only by
# Level 3; Level 4 reads the thermo/env_wnd fields in tc_risk/output). At the end, combine into 5-year CLIMADA inputs.
# 0.25 deg pilot: staged inputs 6.1 GB/yr, outputs ~2.5 GB/yr -> ~680 GB for 1950-2025 unchunked, ~330 GB peak chunked.
# Stops at the first chunk that is not complete; resubmitting resumes (finished draws are skipped, a chunk whose
# staged inputs were deleted is restaged only if it still has work).
# Usage: RUN_ROOT=<scratch folder> ERA5_VARIANT=deg0p25 COUNTS_LONG=<1yr long count table> sbatch run_era5_chunked.sbatch
#   optional CHUNKS="1950-1964 1965-1979 ..." (default 15-year chunks 1950-2025)
#   optional FIRST_YEAR=1970: combine only 5-year periods from this year (count table starts there)
#   optional DRAWS_PER_BATCH=10 (default 50): draws per tc_risk task; smaller batches mean more, shorter tasks running
#     at once (0.25 deg: ~60 s per draw, 48 GB per task) and no tasks near the 3 h limit
# Exits non-zero if the combine step fails, so a dependent CLIMADA chain (afterok) does not start.
#SBATCH -J era5_chunked
#SBATCH -p long.q
#SBATCH -A proj_rapidresponse
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 6-00:00:00
#SBATCH -o /mnt/share/scratch/users/%u/era5_chunked_%j.log
set -uo pipefail
SCRIPT_DIR=/mnt/share/homes/mfiking/github_repos/idd-climate-models/src/idd_climate_models/01_process_raw_through_climada_input
ORCH_PY=/mnt/share/code/mfiking/miniconda3/envs/climada_env/bin/python
WORKER_PY=/mnt/share/code/mfiking/miniconda3/envs/tropical_cyclones/bin/python
export PYTHONPATH=$(dirname $(dirname $SCRIPT_DIR)) PYTHONUNBUFFERED=1
: "${RUN_ROOT:?set RUN_ROOT}" "${ERA5_VARIANT:?set ERA5_VARIANT}" "${COUNTS_LONG:?set COUNTS_LONG}"
case "$RUN_ROOT" in /mnt/share/scratch/users/$USER/*) ;; *) echo "RUN_ROOT must be under /mnt/share/scratch/users/$USER"; exit 1;; esac
COUNTS_WIDE=${COUNTS_LONG/_time_bins/_time_bins_wide}
CHUNKS=${CHUNKS:-"1950-1964 1965-1979 1980-1994 1995-2009 2010-2025"}
STAGED=$RUN_ROOT/tc_risk/input/era5/ERA5/$ERA5_VARIANT/historical
MARKERS=$RUN_ROOT/climada/input/era5/ERA5/$ERA5_VARIANT/historical
echo "ERA5 chunked run ($ERA5_VARIANT) on $(hostname) $(date); root $RUN_ROOT; counts $COUNTS_LONG; git $(git -C $SCRIPT_DIR rev-parse --short HEAD)"

for chunk in $CHUNKS; do
  y0=${chunk%-*}; y1=${chunk#*-}
  echo; echo "===== chunk $y0-$y1 ($(date)); scratch free $(df -h --output=avail "$RUN_ROOT" | tail -1)"
  $ORCH_PY $SCRIPT_DIR/00_orchestrator.py --data_source era5 --start_level 1 --end_level 4 --worker_python $WORKER_PY \
    --output_root "$RUN_ROOT" --era5_time_bins "$COUNTS_LONG" --era5_variants "$ERA5_VARIANT" --draws_per_batch ${DRAWS_PER_BATCH:-50} \
    --start_year $y0 --end_year $y1 --allow_existing_era5_outputs 2>&1 | grep -vE "getfattr|^\{'"
  # Every basin-year with storms must have all 100 draw markers
  if ! $ORCH_PY - "$COUNTS_LONG" "$ERA5_VARIANT" $y0 $y1 "$MARKERS" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
counts, variant, y0, y1, markers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
d = pd.read_csv(counts, keep_default_na=False)
d = d[(d.variant == variant) & (d.basin != "GL") & (d.int_storms > 0) & d.start_year.between(y0, y1)]
bad = []
for r in d.itertuples():
    n = len(list((markers / f"{r.start_year}-{r.start_year}" / r.basin).glob("*.complete")))
    if n != 100:
        bad.append(f"{r.basin} {r.start_year}: {n}/100")
print(f"draw markers: {len(d) - len(bad)}/{len(d)} basin-years complete")
if bad:
    print("incomplete:", bad[:20]); sys.exit(1)
EOF
  then echo "===== chunk $y0-$y1 NOT complete; staged inputs kept; stopping. Resubmit with CHUNKS starting at $chunk"; exit 1; fi
  # Chunk done: remove its staged input copies (only ERA5_*.nc staged files inside the run root)
  freed=0
  for y in $(seq $y0 $y1); do
    dir=$STAGED/$y-$y
    [ -d "$dir" ] || continue
    s=$(du -sk "$dir" | cut -f1); freed=$((freed + s))
    find "$dir" -maxdepth 1 -type f -name "ERA5_historical_${ERA5_VARIANT}_*_${y}.nc" -delete
  done
  echo "===== chunk $y0-$y1 done ($(date)); staged inputs removed ($((freed / 1048576)) GB)"
done

echo; echo "===== combine one-year files into 5-year CLIMADA inputs ($(date))"
$ORCH_PY $SCRIPT_DIR/07_combine_era5_yearly_to_5yr.py --run_root "$RUN_ROOT" --variant "$ERA5_VARIANT" \
  --counts "$COUNTS_WIDE" --workers 8 ${FIRST_YEAR:+--first_year $FIRST_YEAR} 2>&1 | grep -v getfattr
rc=${PIPESTATUS[0]}
echo "ERA5 chunked run finished $(date) (combine exit $rc)"
exit $rc
