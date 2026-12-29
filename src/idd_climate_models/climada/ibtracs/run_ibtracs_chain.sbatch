#!/bin/bash
# Run the IBTrACS CLIMADA stages in order for one variant: 1 -> 2 -> 3 (admin 0, 1) -> 4a (admin 0, 1) -> 4b (admin 0, 1).
# Each launcher waits for its jobmon workflow; the chain stops at the first stage that does not finish
# with status D. Launchers skip work already on disk, so resubmitting resumes where it stopped.
# Usage: IBTRACS_VARIANT=all_agencies sbatch run_ibtracs_chain.sbatch   (FROM_STEP=<n> to start later)
# Optional: IBTRACS_OUTPUT_ROOT=<folder> (stage folders go there), IBTRACS_TASKS_CSV=<csv of year,basin> (only those)
#SBATCH -J ibtracs_chain
#SBATCH -p long.q
#SBATCH -A proj_rapidresponse
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 6-00:00:00
#SBATCH -o /mnt/share/scratch/users/%u/ibtracs_chain_%j.log
set -uo pipefail
# Outputs go to shared team folders: make new files and folders group-writable (files 664, folders 775). Jobmon
# submits its tasks with this job's environment and Slurm sets each task's umask from SLURM_UMASK, so export it too.
umask 002
export SLURM_UMASK=0002
D=/mnt/share/homes/mfiking/github_repos/idd-climate-models/src/idd_climate_models/climada/ibtracs
PY=/mnt/share/code/mfiking/miniconda3/envs/climada_env/bin/python
export IBTRACS_VARIANT=${IBTRACS_VARIANT:-all_agencies} PYTHONUNBUFFERED=1
cd $D
STEPS=(
  "01_climada_intensity_launcher.py"
  "02_relative_risk_launcher.py"
  "03_admin_level_paf_launcher.py --admin_level 0"
  "03_admin_level_paf_launcher.py --admin_level 1"
  "04_admin_level_exposure_a_launcher.py --admin_level 0"
  "04_admin_level_exposure_a_launcher.py --admin_level 1"
  "04_admin_level_exposure_b_launcher.py --admin_level 0"
  "04_admin_level_exposure_b_launcher.py --admin_level 1"
)
echo "IBTrACS chain ($IBTRACS_VARIANT) on $(hostname) $(date); git $(git -C $D rev-parse --short HEAD)"
echo "output root: ${IBTRACS_OUTPUT_ROOT:-default team folder}; tasks: ${IBTRACS_TASKS_CSV:-all basin-years}"
for i in "${!STEPS[@]}"; do
  [ $i -lt ${FROM_STEP:-0} ] && continue
  echo; echo "===== step $i: ${STEPS[$i]} ($(date))"
  LOG=$(mktemp -p /mnt/share/scratch/users/$USER ibtracs_chain_step${i}_XXXX.log)
  $PY ${STEPS[$i]} 2>&1 | tee $LOG | grep -vE "^\{'|getfattr"
  if grep -q "completed with status D" $LOG || grep -q "No tasks to submit" $LOG; then
    echo "===== step $i done ($(date))"
  else
    echo "===== step $i did NOT finish with status D; stopping. Resume with FROM_STEP=$i"; exit 1
  fi
done
echo; echo "IBTrACS chain complete $(date)"
