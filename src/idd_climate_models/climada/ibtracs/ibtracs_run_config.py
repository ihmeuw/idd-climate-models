"""
Run settings shared by every IBTrACS CLIMADA stage (launchers and mains), chosen by the environment
variable IBTRACS_VARIANT. Launchers pass it on to each task's command, so a whole run uses one variant.

  official      (default) official agency only, 1970-2025. Since 10 Dec 2026 missing pressure/wind are
                estimated (estimate_missing=True, see below) and outputs go to
                climada/output/ibtracs_official_filled_stage*/ibtracs/official_filled/...; the earlier run
                without filling stays in climada/output/ibtracs_stage*/ibtracs/official/...
  all_agencies  every agency, official first (CLIMADA provider=None: per variable the official 3-hourly
                record, else the next agency in CLIMADA's list), missing pressure/wind estimated, winds
                rescaled to 1-minute (CLIMADA default, as in the official run); 1950-2025; population
                totals from 1950; outputs climada/output/ibtracs_all_stage*

Run a launcher for the all-agency variant with:  IBTRACS_VARIANT=all_agencies python 0X_..._launcher.py
Run every stage for the official variant with:   IBTRACS_VARIANT=official sbatch run_ibtracs_chain.sbatch

Wind field (20 Dec 2026): ER11 (Emanuel and Rotunno 2011) instead of CLIMADA's default H08, to match the CMIP6 stage 1.
ER11's max wind is the storm's rotating wind: IBTrACS max wind is ground-relative, so stage 1 subtracts CLIMADA's own
forward speed first (as CLIMADA's H10 does) and CLIMADA adds it back once. ER11 outputs get their own folders
(ibtracs_official_filled_er11_stage*/ibtracs/official_filled_er11/..., ibtracs_all_er11_stage*/...); the H08 runs keep
theirs.

Optional, for reruns kept apart from the main outputs:
  IBTRACS_OUTPUT_ROOT  folder holding the stage folders (default .../tropical-storms/climada/output/ibtracs/<VARIANT_LABEL>)

Output layout (22 Dec 2026): one folder per run, climada/output/ibtracs/<VARIANT_LABEL>/<stage folders>, e.g.
climada/output/ibtracs/official_filled_er11/ibtracs_official_filled_er11_stage1. Stage folder names are unchanged. Runs
before 22 Dec sat directly in climada/output (superseded ones were moved to climada/output/_superseded/ibtracs/).
  IBTRACS_TASKS_CSV    csv with columns year,basin; launchers only submit tasks for those basin-years
"""
import os
import sys
from pathlib import Path

import pandas as pd

IBTRACS_VARIANT = os.environ.get("IBTRACS_VARIANT", "official")
if IBTRACS_VARIANT not in ("official", "all_agencies"):
    raise ValueError(f"IBTRACS_VARIANT must be 'official' or 'all_agencies', got {IBTRACS_VARIANT!r}")
IS_ALL = IBTRACS_VARIANT == "all_agencies"

MODEL_ROOT = Path("/mnt/team/rapidresponse/pub/tropical-storms")
TASKS_CSV = os.environ.get("IBTRACS_TASKS_CSV")

# Folder level under each stage root: <stage root>/ibtracs/<VARIANT_LABEL>/historical/...
# The official variant writes under "official_filled" (and stage folders ibtracs_official_filled_stage*, see
# _PREFIX) so runs with estimate_missing=True never mix with the earlier official outputs (estimate_missing=False),
# which stay in ibtracs_stage*/ibtracs/official.
SOURCE_ID = "ibtracs"
# CLIMADA wind field model (TropCyclone.from_tracks model=...); its name ends every output folder name, so runs with
# different wind fields never mix (the H08 runs, before 20 Dec 2026, have no suffix).
WINDFIELD_MODEL = "ER11"
_WF = "" if WINDFIELD_MODEL == "H08" else f"_{WINDFIELD_MODEL.lower()}"
VARIANT_LABEL = ("official_filled" if IBTRACS_VARIANT == "official" else IBTRACS_VARIANT) + _WF
# One folder per run: <climada output>/ibtracs/<VARIANT_LABEL>/<stage folders>
_OUTPUT_ROOT_ENV = os.environ.get("IBTRACS_OUTPUT_ROOT")
OUTPUT_ROOT = Path(_OUTPUT_ROOT_ENV) if _OUTPUT_ROOT_ENV else MODEL_ROOT / "climada" / "output" / SOURCE_ID / VARIANT_LABEL
EXPERIMENT_ID = "historical"

YEARS = list(range(1950, 2026)) if IS_ALL else list(range(1970, 2026))
BASINS = ['EP', 'WP', 'SP', 'SI', 'NA', 'NI']

# TCTracks.from_ibtracs_netcdf options
PROVIDER = None if IS_ALL else "official"
# estimate_missing=True: CLIMADA keeps only track points with both wind and pressure. Without estimation a storm
# with no reported pressure is dropped and one whose pressure starts late or stops early is cut (official records
# lack pressure for most EP storms before 1990 and many NI storms in the 1980s; JMA gives no wind for WP
# tropical depressions). With it, missing pressure is filled from wind, lat and lon (CLIMADA _estimate_pressure,
# the fit also used for tc_risk tracks) and missing wind from pressure. Checked 10 Dec 2026:
# /mnt/share/scratch/users/mfiking/tc_risk_diag/ibtracs_pressure/check_missing_pressure.txt
ESTIMATE_MISSING = True

# Population totals by location and year (stages 3 and 4); the 1950 file equals the 1970 one from 1970 on
POP_TOTALS_PATH = MODEL_ROOT / ("fhs_population_2023_all_years_1950_2100.parquet" if IS_ALL
                                else "fhs_population_2023_all_years.parquet")

_PREFIX = ("ibtracs_all" if IS_ALL else "ibtracs_official_filled") + _WF   # earlier official run: "ibtracs"


def stage_root(name: str) -> Path:
    """Output folder for a stage, e.g. stage_root('stage1') ->
    .../climada/output/ibtracs/official_filled_er11/ibtracs_official_filled_er11_stage1"""
    return OUTPUT_ROOT / f"{_PREFIX}_{name}"


def filter_tasks(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the basin-years listed in IBTRACS_TASKS_CSV (all rows when it is not set)."""
    if not TASKS_CSV:
        return df
    keep = pd.read_csv(TASKS_CSV, keep_default_na=False)  # keep basin "NA" as a string
    keep = set(zip(keep["year"].astype(int), keep["basin"]))
    out = df[[(int(y), b) in keep for y, b in zip(df["year"], df["basin"])]]
    print(f"IBTRACS_TASKS_CSV {TASKS_CSV}: kept {len(out)} of {len(df)} tasks")
    return out


def task_command(main_script: Path) -> str:
    """Start of a task command: same variant, output root and python (the launcher's environment) as the launcher."""
    root = f" IBTRACS_OUTPUT_ROOT={OUTPUT_ROOT}" if _OUTPUT_ROOT_ENV else ""
    return f"env IBTRACS_VARIANT={IBTRACS_VARIANT}{root} {sys.executable} {main_script}"
