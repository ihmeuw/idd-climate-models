#!/bin/bash
# Run the CLIMADA stages in order for one track source (CLIMADA_SOURCE, required: cmip6 or era5):
#   1 intensity -> 2 relative risk (+ Stage 3 count parquets) -> 3 PAF (admin 0, 1) -> 4A (admin 0+1) -> 4B (admin 0, 1)
# Each launcher waits for its jobmon workflow. A step passes when the launcher exits 0 and its workflow (if it
# submitted one) finished with status D; otherwise the chain stops. Launchers skip work already on disk, so
# resubmitting resumes: FROM_STEP=<n> skips the steps before n; TO_STEP=<n> stops after step n (exit 0), e.g.
# FROM_STEP=2 TO_STEP=2 runs stage 3 admin 0 alone, so separate jobs can run steps side by side.
# Usage: CLIMADA_SOURCE=era5 sbatch run_climada_chain.sbatch
# STAGE1_ARGS: extra stage 1 launcher options, e.g. "--memory_gb 60" (ERA5 pilot: 18.8 GB for 2 draws)
# STAGE2_ARGS: extra stage 2 launcher options, e.g. "--memory_gb 10"
# STAGE3_ARGS / STAGE4B_ARGS: extra options for both stage 3 / both 4B steps, e.g. "--max_concurrent 600"
# STAGE4A_ARGS: extra 4A launcher options, e.g. "--max_concurrent 1500" (default cap 300)
# STAGE3_ADMIN0_ARGS / STAGE3_ADMIN1_ARGS / STAGE4B_ADMIN0_ARGS / STAGE4B_ADMIN1_ARGS: options for one admin level
#   only; they follow the shared STAGE3_ARGS / STAGE4B_ARGS, so a repeated option (e.g. --max_concurrent) wins
#SBATCH -J climada_chain
#SBATCH -p long.q
#SBATCH -A proj_rapidresponse
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 14-00:00:00
#SBATCH -o /mnt/share/scratch/users/%u/climada_chain_%j.log
set -uo pipefail
# Outputs go to shared team folders: make new files and folders group-writable (files 664, folders 775). Jobmon
# submits its tasks with this job's environment and Slurm sets each task's umask from SLURM_UMASK, so export it too.
umask 002
export SLURM_UMASK=0002
D=/mnt/share/homes/mfiking/github_repos/idd-climate-models/src/idd_climate_models/climada/main
# Launchers start tasks with `python`; it must be climada_env's.
export PATH=/mnt/share/code/mfiking/miniconda3/envs/climada_env/bin:$PATH
export CLIMADA_SOURCE=${CLIMADA_SOURCE:?set CLIMADA_SOURCE=era5 or cmip6} PYTHONUNBUFFERED=1
cd $D
STEPS=(
  "01_climada_intensity_launcher.py --reestimate_central_pressure --convert_wind_to_knots ${STAGE1_ARGS:-}"
  "02_relative_risk_launcher.py ${STAGE2_ARGS:-}"
  "03_admin_level_paf_launcher.py --admin_level 0 ${STAGE3_ARGS:-} ${STAGE3_ADMIN0_ARGS:-}"
  "03_admin_level_paf_launcher.py --admin_level 1 ${STAGE3_ARGS:-} ${STAGE3_ADMIN1_ARGS:-}"
  "04_admin_level_exposure_a_launcher.py ${STAGE4A_ARGS:-}"
  "04_admin_level_exposure_b_launcher.py --admin_level 0 ${STAGE4B_ARGS:-} ${STAGE4B_ADMIN0_ARGS:-}"
  "04_admin_level_exposure_b_launcher.py --admin_level 1 ${STAGE4B_ARGS:-} ${STAGE4B_ADMIN1_ARGS:-}"
)
echo "CLIMADA chain ($CLIMADA_SOURCE) on $(hostname) $(date); git $(git -C $D rev-parse --short HEAD)"
for i in "${!STEPS[@]}"; do
  [ $i -lt ${FROM_STEP:-0} ] && continue
  [ $i -gt ${TO_STEP:-99} ] && { echo; echo "===== stopping after step ${TO_STEP} (TO_STEP) $(date)"; break; }
  echo; echo "===== step $i: ${STEPS[$i]} ($(date))"
  LOG=$(mktemp -p /mnt/share/scratch/users/$USER climada_chain_step${i}_XXXX.log)
  python ${STEPS[$i]} 2>&1 | tee $LOG | grep -vE "getfattr|^\{'|it/s\]|s/it\]"
  rc=${PIPESTATUS[0]}
  if [ $rc -eq 0 ] && { grep -q "completed with status D" $LOG || ! grep -q "completed with status" $LOG; }; then
    echo "===== step $i done ($(date))"
  else
    echo "===== step $i did NOT finish (exit $rc); stopping. Resume with FROM_STEP=$i"; exit 1
  fi
done
echo; echo "CLIMADA chain complete $(date)"
