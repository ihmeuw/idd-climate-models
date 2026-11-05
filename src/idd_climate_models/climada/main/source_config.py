"""
Which tc_risk track set the CLIMADA stages run on, chosen by the environment variable CLIMADA_SOURCE.
Every stage (launchers, mains, the 4A resource assignment, 4B post-processing and the Stage 3 count
generators in ../prep) reads its inputs and output roots from here.

  cmip6  (default) CMIP6 tc_risk tracks; output roots stage1_v3, stage2_v3, ... (behaviour unchanged).
         The 1965-1969 historical baseline is left out of stages 2-4.
  era5   ERA5 tc_risk tracks (all-agency IBTrACS yearly counts, combined into 5-year files, 1950-2025);
         output roots carry an _era5 suffix (stage1_v3_era5, ...), so CMIP6 v3 outputs and their resume
         metadata are never read or written. Every period runs every stage (no baseline exclusion).
         Storm draws 1-100 all belong to ERA5/deg1p0 (storm_draw_table_era5.csv) and use the same
         relative-risk samples as the same storm draw in storm_draw_table.csv. Population totals from 1950.
         ERA5_CLIMADA_INPUT_ROOT overrides the input folder.

Launch a stage for ERA5 with:  CLIMADA_SOURCE=era5 python 0X_..._launcher.py
"""
import os
from pathlib import Path

import pandas as pd

CLIMADA_SOURCE = os.environ.get("CLIMADA_SOURCE", "cmip6")
if CLIMADA_SOURCE not in ("cmip6", "era5"):
    raise ValueError(f"CLIMADA_SOURCE must be 'cmip6' or 'era5', got {CLIMADA_SOURCE!r}")
IS_ERA5 = CLIMADA_SOURCE == "era5"

MODEL_ROOT = Path("/mnt/team/rapidresponse/pub/tropical-storms")
CLIMADA_ROOT = MODEL_ROOT / "climada"
OUTPUT_ROOT = CLIMADA_ROOT / "output"

if IS_ERA5:
    INPUT_ROOT = Path(os.environ.get(
        "ERA5_CLIMADA_INPUT_ROOT",
        "/mnt/share/scratch/users/mfiking/era5_tc_risk_run_ibtracs_all/climada_5yr/input/era5"))
    STORM_DRAW_TABLE_PATH = MODEL_ROOT / "storm_draw_table_era5.csv"
    POP_TOTALS_PATH = MODEL_ROOT / "fhs_population_2023_all_years_1950_2100.parquet"
    BASELINE_BATCH_YEAR = None
    _SUFFIX = "_era5"
    PYTHON = "env CLIMADA_SOURCE=era5" + (
        f" ERA5_CLIMADA_INPUT_ROOT={os.environ['ERA5_CLIMADA_INPUT_ROOT']}"
        if "ERA5_CLIMADA_INPUT_ROOT" in os.environ else "") + " python"
else:
    INPUT_ROOT = CLIMADA_ROOT / "input" / "cmip6"
    STORM_DRAW_TABLE_PATH = MODEL_ROOT / "storm_draw_table.csv"
    POP_TOTALS_PATH = MODEL_ROOT / "fhs_population_2023_all_years.parquet"
    BASELINE_BATCH_YEAR = "1965-1969"
    _SUFFIX = ""
    PYTHON = "python"

TASKS_CSV = INPUT_ROOT / "level_4_task_assignments.csv"


def out(name: str) -> Path:
    """Output root for a stage: out('stage1_v3') -> .../climada/output/stage1_v3 (cmip6) or stage1_v3_era5 (era5)."""
    return OUTPUT_ROOT / f"{name}{_SUFFIX}"


def out_file(stem: str, ext: str) -> Path:
    """Output file in the output folder: out_file('storm_draw_admin0_count_v3', '.parquet')."""
    return OUTPUT_ROOT / f"{stem}{_SUFFIX}{ext}"


def drop_baseline(df: pd.DataFrame, col: str = "batch_year") -> pd.DataFrame:
    """Remove the historical-baseline batch (cmip6 only; era5 keeps every period)."""
    if BASELINE_BATCH_YEAR is None:
        return df
    return df[df[col] != BASELINE_BATCH_YEAR]
