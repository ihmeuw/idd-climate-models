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
         ERA5_VARIANT=deg0p25 runs the 0.25 degree tc_risk tracks instead: output roots stage1_v3_era5_deg0p25, ...,
         draws 1-100 as ERA5/deg0p25 in storm_draw_table_era5_deg0p25.csv (same relative-risk samples per draw).
         ERA5_VARIANT=deg1p0_te runs the 1.0 degree tracks made with ERA5's own TempestExtremes yearly storm counts
         (instead of IBTrACS counts): output roots stage1_v3_era5_te, ..., same draw table as deg1p0.
         ERA5_VARIANT=deg0p25_te: 0.25 degree tracks with those counts, output roots stage1_v3_era5_te_deg0p25, ...
         ERA5_VARIANT=deg1p0_te_scaled: 1.0 degree tracks with the TempestExtremes counts scaled to IBTrACS per basin
         (the GCM method, 00_create_era5_te_counts.py --scale): output roots stage1_v3_era5_te_scaled, ...
         ERA5_VARIANT=deg1p0_fix: model 1 (deg1p0 tracks and draw table) rerun with the 2026-11-20 fixes
         (RR table in m/s, pressure fit on -180..180 longitude): output roots stage1_v3_era5_fix, ...
         ERA5_VARIANT=deg0p25_v4: PRODUCTION ERA5 run paired with CMIP6 v4 (0.25 degree, model 5 method on the
         corrected basin counts, with the fixes): output roots stage1_v3_era5_v4, ..., 0.25 degree draw table.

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
    # ERA5_VARIANT picks the tc_risk resolution: deg1p0 (default) or deg0p25. Each has its own tc_risk run
    # folder, output suffix and storm draw table, so the two never read or write each other's outputs.
    ERA5_VARIANT = os.environ.get("ERA5_VARIANT") or "deg1p0"
    _ERA5_VARIANTS = {  # variant: (tc_risk run folder in scratch, output suffix, storm draw table)
        "deg1p0": ("era5_tc_risk_run_ibtracs_all", "_era5", "storm_draw_table_era5.csv"),
        "deg0p25": ("era5_tc_risk_run_ibtracs_all_deg0p25", "_era5_deg0p25", "storm_draw_table_era5_deg0p25.csv"),
        # 1.0 degree tracks with ERA5's own TempestExtremes yearly counts (tc_risk variant folder is still deg1p0)
        "deg1p0_te": ("era5_tc_risk_run_te", "_era5_te", "storm_draw_table_era5.csv"),
        # 0.25 degree tracks with the same TempestExtremes yearly counts (tc_risk variant folder deg0p25)
        "deg0p25_te": ("era5_tc_risk_run_te_deg0p25", "_era5_te_deg0p25", "storm_draw_table_era5_deg0p25.csv"),
        # 1.0 degree tracks with TempestExtremes counts scaled to IBTrACS per basin, as the GCM counts are
        "deg1p0_te_scaled": ("era5_tc_risk_run_te_scaled", "_era5_te_scaled", "storm_draw_table_era5.csv"),
        # Model 1 rerun with the 2026-11-20 fixes (RR table in m/s, pressure fit on -180..180 longitude,
        # time-step exposure hours): same tc_risk tracks and draw table as deg1p0, new output roots
        "deg1p0_fix": ("era5_tc_risk_run_ibtracs_all", "_era5_fix", "storm_draw_table_era5.csv"),
        # PRODUCTION ERA5 (pairs with CMIP6 v4): 0.25 degree tracks with the model 5 method on corrected counts
        # (americas_fix TE counts scaled to IBTrACS with the corrected CMIP6 target, BayesPoisson bins), 2026-11-20
        # code fixes; environment fields hard-linked from era5_tc_risk_run_ibtracs_all_deg0p25
        "deg0p25_v4": ("era5_tc_risk_run_v4_deg0p25", "_era5_v4", "storm_draw_table_era5_deg0p25.csv"),
    }
    if ERA5_VARIANT not in _ERA5_VARIANTS:
        raise ValueError(f"ERA5_VARIANT must be one of {sorted(_ERA5_VARIANTS)}, got {ERA5_VARIANT!r}")
    _run_folder, _SUFFIX, _draw_table = _ERA5_VARIANTS[ERA5_VARIANT]
    INPUT_ROOT = Path(os.environ.get(
        "ERA5_CLIMADA_INPUT_ROOT",
        f"/mnt/share/scratch/users/mfiking/{_run_folder}/climada_5yr/input/era5"))
    STORM_DRAW_TABLE_PATH = MODEL_ROOT / _draw_table
    POP_TOTALS_PATH = MODEL_ROOT / "fhs_population_2023_all_years_1950_2100.parquet"
    BASELINE_BATCH_YEAR = None
    # deg1p0 task commands stay exactly as before (no ERA5_VARIANT), so its jobmon resumes still match.
    PYTHON = "env CLIMADA_SOURCE=era5" + (
        f" ERA5_VARIANT={ERA5_VARIANT}" if ERA5_VARIANT != "deg1p0" else "") + (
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
