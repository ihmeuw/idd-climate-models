"""
Run settings shared by every IBTrACS CLIMADA stage (launchers and mains), chosen by the environment
variable IBTRACS_VARIANT. Launchers pass it on to each task's command, so a whole run uses one variant.

  official      (default) official agency only, 1970-2025, outputs climada/output/ibtracs_stage*
                (the existing run; behaviour unchanged)
  all_agencies  every agency, official first (CLIMADA provider=None: per variable the official 3-hourly
                record, else the next agency in CLIMADA's list), missing pressure/wind estimated, winds
                rescaled to 1-minute (CLIMADA default, as in the official run); 1950-2025; population
                totals from 1950; outputs climada/output/ibtracs_all_stage*

Run a launcher for the all-agency variant with:  IBTRACS_VARIANT=all_agencies python 0X_..._launcher.py
"""
import os
import sys
from pathlib import Path

IBTRACS_VARIANT = os.environ.get("IBTRACS_VARIANT", "official")
if IBTRACS_VARIANT not in ("official", "all_agencies"):
    raise ValueError(f"IBTRACS_VARIANT must be 'official' or 'all_agencies', got {IBTRACS_VARIANT!r}")
IS_ALL = IBTRACS_VARIANT == "all_agencies"

MODEL_ROOT = Path("/mnt/team/rapidresponse/pub/tropical-storms")
OUTPUT_ROOT = MODEL_ROOT / "climada" / "output"

# Folder level under each stage root: <stage root>/ibtracs/<VARIANT_LABEL>/historical/...
SOURCE_ID = "ibtracs"
VARIANT_LABEL = IBTRACS_VARIANT
EXPERIMENT_ID = "historical"

YEARS = list(range(1950, 2026)) if IS_ALL else list(range(1970, 2026))
BASINS = ['EP', 'WP', 'SP', 'SI', 'NA', 'NI']

# TCTracks.from_ibtracs_netcdf options
PROVIDER = None if IS_ALL else "official"
ESTIMATE_MISSING = IS_ALL

# Population totals by location and year (stages 3 and 4); the 1950 file equals the 1970 one from 1970 on
POP_TOTALS_PATH = MODEL_ROOT / ("fhs_population_2023_all_years_1950_2100.parquet" if IS_ALL
                                else "fhs_population_2023_all_years.parquet")

_PREFIX = "ibtracs_all" if IS_ALL else "ibtracs"


def stage_root(name: str) -> Path:
    """Output folder for a stage, e.g. stage_root('stage1') -> .../climada/output/ibtracs_all_stage1"""
    return OUTPUT_ROOT / f"{_PREFIX}_{name}"


def task_command(main_script: Path) -> str:
    """Start of a task command: same variant and same python (the launcher's environment) as the launcher."""
    return f"env IBTRACS_VARIANT={IBTRACS_VARIANT} {sys.executable} {main_script}"
