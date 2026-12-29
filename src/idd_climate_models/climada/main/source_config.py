"""
Which tc_risk track set the CLIMADA stages run on, chosen by the environment variable CLIMADA_SOURCE.
Every stage (launchers, mains, the 4A resource assignment, 4B post-processing and the Stage 3 count
generators in ../prep) reads its inputs and output roots from here.

Output names: the stage scripts pass a version-free stage name (out("stage3", 0)) and this module adds the run's
tag where the version goes: stage1_v3, stage3_v3_admin0 (CMIP6 v3); stage1_era5_v4, stage3_era5_v4_admin0 (ERA5 v4).
The finished ERA5 test runs (every variant except deg0p25_v4) keep their original names, the CMIP6 v3 name plus a
suffix (stage1_v3_era5_fix, stage3_v3_admin0_era5_fix).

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
         corrected basin counts, with the fixes): output roots stage1_era5_v4, stage3_era5_v4_admin0, ...,
         0.25 degree draw table.
         ERA5_VARIANT=deg0p25_v4_yearly: the same with yearly scaled counts instead of BayesPoisson bins:
         output roots stage1_era5_v4_yearly, stage3_era5_v4_yearly_admin0, ...
         ERA5_VARIANT=deg0p25_v4_ts3: PRODUCTION ERA5 run paired with CMIP6 v4_ts3 (2026-12-20): 1985-2025, the
         v4_ts3 method (floor-then-multiply bins, TS3 = TS2 x ERA5's own M2, fractional counts;
         storm_counts/era5_v4_ts3); tc_risk run in scratch era5_v4_ts3, 5-year inputs combined with
         --fractional --axisymmetric_wind so stage 1 can run ER11; output roots stage1_era5_v4_ts3, ...
         SUPERSEDED 2026-12-21 (run stopped, outputs deleted): its ERA5 wind statistics missed upstream tc_risk
         fix a540a1e (12-hourly winds not averaged to daily).
         ERA5_VARIANT=deg0p25_v4_ts3_fix: the same run redone with that fix (2026-12-21): environment fields, ERA5's
         M2, TS3 (storm_counts/era5_v4_ts3_fix) and tc_risk all rebuilt; run root tropical-storms/era5_v4_ts3_fix (team);
         output roots stage1_era5_v4_ts3_fix, ...

  cmip6 with CMIP6_VARIANT=fixbins_10draw: 10-draw CMIP6 test run (branch feature/mfiking/cmip6_10draw_bins_test,
         2026-11-24) on the time bins with the three proposed fixes (00_create_cmip6_time_bins.py --fixed);
         inputs from tropical-storms/cmip6_10draw_bins_test/climada/input/cmip6, outputs stage1_cmip6_fixbins_10draw,
         stage3_cmip6_fixbins_10draw_admin0, ...; same storm draw table, each storm draw the mean of 10 tc_risk draws.

  cmip6 with CMIP6_VARIANT=v4: PRODUCTION CMIP6 v4 run (100 draws) on the time bins from
         00_create_cmip6_time_bins.py --counts_suffix americas_fix --fixed (storm_counts/cmip6_v4); inputs from
         tropical-storms/cmip6_v4/climada/input/cmip6, outputs stage1_cmip6_v4, stage3_cmip6_v4_admin0, ...;
         1965-1969 is still its own period, so the baseline batch is unchanged.
  cmip6 with CMIP6_VARIANT=v4_10draw: 10-draw test of the v4 run (2026-12-01), same bins; inputs from
         tropical-storms/cmip6_v4_10draw_test/climada/input/cmip6, outputs stage1_cmip6_v4_10draw, ...
  cmip6 with CMIP6_VARIANT=v4_ts3: PRODUCTION CMIP6 run of 2026-12-16 (100 draws): floor-then-multiply bins from
         1985 times the landfall scalar M2 (TS3, storm_counts/cmip6_v4_ts3), fractional storm counts; inputs from
         tropical-storms/cmip6_v4_ts3/climada/input/cmip6, outputs stage1_cmip6_v4_ts3, stage3_cmip6_v4_ts3_admin0, ...
         No baseline batch: the series starts in 1985 and the population totals cover 1970-2100, so every period
         runs every stage (1965-1969 was left out of stages 2-4 because the population file starts in 1970).

N_DRAWS is the number of tc_risk draws per basin-period the stages expect (100, or 10 for the test run).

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
    # variant: (tc_risk run folder in scratch, output tag, output suffix, storm draw table). The tag takes the
    # version's place in the stage name; the suffix goes at the end. The finished test runs keep their original
    # names: tag v3 (the CMIP6 v3 name) plus a suffix.
    _ERA5_VARIANTS = {
        "deg1p0": ("era5_tc_risk_run_ibtracs_all", "v3", "_era5", "storm_draw_table_era5.csv"),
        "deg0p25": ("era5_tc_risk_run_ibtracs_all_deg0p25", "v3", "_era5_deg0p25",
                    "storm_draw_table_era5_deg0p25.csv"),
        # 1.0 degree tracks with ERA5's own TempestExtremes yearly counts (tc_risk variant folder is still deg1p0)
        "deg1p0_te": ("era5_tc_risk_run_te", "v3", "_era5_te", "storm_draw_table_era5.csv"),
        # 0.25 degree tracks with the same TempestExtremes yearly counts (tc_risk variant folder deg0p25)
        "deg0p25_te": ("era5_tc_risk_run_te_deg0p25", "v3", "_era5_te_deg0p25", "storm_draw_table_era5_deg0p25.csv"),
        # 1.0 degree tracks with TempestExtremes counts scaled to IBTrACS per basin, as the GCM counts are
        "deg1p0_te_scaled": ("era5_tc_risk_run_te_scaled", "v3", "_era5_te_scaled", "storm_draw_table_era5.csv"),
        # Model 1 rerun with the 2026-11-20 fixes (RR table in m/s, pressure fit on -180..180 longitude,
        # time-step exposure hours): same tc_risk tracks and draw table as deg1p0, new output roots
        "deg1p0_fix": ("era5_tc_risk_run_ibtracs_all", "v3", "_era5_fix", "storm_draw_table_era5.csv"),
        # PRODUCTION ERA5 (pairs with CMIP6 v4): 0.25 degree tracks with the model 5 method on corrected counts
        # (americas_fix TE counts scaled to IBTrACS with the corrected CMIP6 target, BayesPoisson bins), 2026-11-20
        # code fixes; environment fields hard-linked from era5_tc_risk_run_ibtracs_all_deg0p25.
        # Outputs stage1_era5_v4, stage3_era5_v4_admin0, ... (renamed from stage1_v3_era5_v4, ... on 22 Nov 2026)
        "deg0p25_v4": ("era5_tc_risk_run_v4_deg0p25", "era5_v4", "", "storm_draw_table_era5_deg0p25.csv"),
        # v4 with YEARLY counts (each year its own scaled count, as model 5) instead of the three BayesPoisson bins,
        # for year-by-year comparison with IBTrACS; same tracks setup, draw table and environment fields as v4
        "deg0p25_v4_yearly": ("era5_tc_risk_run_v4_yearly_deg0p25", "era5_v4_yearly", "",
                              "storm_draw_table_era5_deg0p25.csv"),
        # PRODUCTION ERA5 (pairs with CMIP6 v4_ts3, 2026-12-20): 0.25 degree tracks, 1985-2025, the CMIP6 v4_ts3 method
        # (floor-then-multiply bins, TS3 = TS2 x ERA5's own M2, fractional counts; team storm_counts/era5_v4_ts3).
        # 5-year inputs from 07_combine_era5_yearly_to_5yr.py --fractional --axisymmetric_wind (ER11 wind field).
        # Outputs stage1_era5_v4_ts3, stage3_era5_v4_ts3_admin0, ...
        "deg0p25_v4_ts3": ("era5_v4_ts3", "era5_v4_ts3", "", "storm_draw_table_era5_deg0p25.csv"),
        # PRODUCTION ERA5 from 2026-12-21: deg0p25_v4_ts3 redone with tc_risk's daily wind averaging fix (upstream a540a1e);
        # team storm_counts/era5_v4_ts3_fix. Run root on the team drive (tropical-storms/era5_v4_ts3_fix), not scratch.
        # Outputs stage1_era5_v4_ts3_fix, ...
        "deg0p25_v4_ts3_fix": (str(MODEL_ROOT / "era5_v4_ts3_fix"), "era5_v4_ts3_fix", "",
                               "storm_draw_table_era5_deg0p25.csv"),
    }
    if ERA5_VARIANT not in _ERA5_VARIANTS:
        raise ValueError(f"ERA5_VARIANT must be one of {sorted(_ERA5_VARIANTS)}, got {ERA5_VARIANT!r}")
    _run_folder, TAG, _SUFFIX, _draw_table = _ERA5_VARIANTS[ERA5_VARIANT]
    # Run folder: a name under the user's scratch, or an absolute path (team runs)
    _run_root = Path(_run_folder) if _run_folder.startswith("/") else Path("/mnt/share/scratch/users/mfiking") / _run_folder
    INPUT_ROOT = Path(os.environ.get("ERA5_CLIMADA_INPUT_ROOT", str(_run_root / "climada_5yr" / "input" / "era5")))
    STORM_DRAW_TABLE_PATH = MODEL_ROOT / _draw_table
    POP_TOTALS_PATH = MODEL_ROOT / "fhs_population_2023_all_years_1950_2100.parquet"
    BASELINE_BATCH_YEAR = None
    # deg1p0 task commands stay exactly as before (no ERA5_VARIANT), so its jobmon resumes still match.
    PYTHON = "env CLIMADA_SOURCE=era5" + (
        f" ERA5_VARIANT={ERA5_VARIANT}" if ERA5_VARIANT != "deg1p0" else "") + (
        f" ERA5_CLIMADA_INPUT_ROOT={os.environ['ERA5_CLIMADA_INPUT_ROOT']}"
        if "ERA5_CLIMADA_INPUT_ROOT" in os.environ else "") + " python"
    N_DRAWS = 100
else:
    # CMIP6_VARIANT: v3 (default, the 2025 production run), fixbins_10draw / v4_10draw (test runs), v4 (stopped) or
    # v4_ts3 (2026-12-16 production run); see the docstring
    CMIP6_VARIANT = os.environ.get("CMIP6_VARIANT") or "v3"
    _CMIP6_VARIANTS = {
        # variant: (input root, output tag, tc_risk draws per basin-period)
        "v3": (CLIMADA_ROOT / "input" / "cmip6", "v3", 100),
        "fixbins_10draw": (MODEL_ROOT / "cmip6_10draw_bins_test" / "climada" / "input" / "cmip6",
                           "cmip6_fixbins_10draw", 10),
        "v4": (MODEL_ROOT / "cmip6_v4" / "climada" / "input" / "cmip6", "cmip6_v4", 100),
        "v4_10draw": (MODEL_ROOT / "cmip6_v4_10draw_test" / "climada" / "input" / "cmip6", "cmip6_v4_10draw", 10),
        "v4_ts3": (MODEL_ROOT / "cmip6_v4_ts3" / "climada" / "input" / "cmip6", "cmip6_v4_ts3", 100),
    }
    if CMIP6_VARIANT not in _CMIP6_VARIANTS:
        raise ValueError(f"CMIP6_VARIANT must be one of {sorted(_CMIP6_VARIANTS)}, got {CMIP6_VARIANT!r}")
    INPUT_ROOT, TAG, N_DRAWS = _CMIP6_VARIANTS[CMIP6_VARIANT]
    STORM_DRAW_TABLE_PATH = MODEL_ROOT / "storm_draw_table.csv"
    POP_TOTALS_PATH = MODEL_ROOT / "fhs_population_2023_all_years.parquet"
    # 1965-1969 has no population totals (file starts in 1970), so stages 2-4 skip it; runs from 1985 have no such batch
    BASELINE_BATCH_YEAR = None if CMIP6_VARIANT == "v4_ts3" else "1965-1969"
    _SUFFIX = ""
    # v3 task commands stay exactly as before (no CMIP6_VARIANT), so its jobmon resumes still match
    PYTHON = "python" if CMIP6_VARIANT == "v3" else f"env CMIP6_VARIANT={CMIP6_VARIANT} python"

# Production runs keep their stage folders in one folder per source and run, climada/output/<source>/<run>/ (stage
# folder names unchanged; moved there 29 Dec 2026). Older runs keep their stage folders directly under climada/output.
_RUN_OUTPUT_DIRS = {
    ("era5", "deg0p25_v4_ts3_fix"): "era5/era5_v4_ts3_fix",
    ("cmip6", "v4_ts3"): "cmip6/cmip6_v4_ts3",
}
_run_output_dir = _RUN_OUTPUT_DIRS.get((CLIMADA_SOURCE, ERA5_VARIANT if IS_ERA5 else CMIP6_VARIANT))
if _run_output_dir:
    OUTPUT_ROOT = OUTPUT_ROOT / _run_output_dir

TASKS_CSV = INPUT_ROOT / "level_4_task_assignments.csv"

# tc_risk's own track files, with the same names as the CLIMADA input files, under <run root>/tc_risk/output/cmip6.
# Stage 1 reads tc_risk's axisymmetric wind (v_trks) from them for the ER11 wind field. ERA5's CLIMADA inputs are
# 5-year files built from tc_risk's yearly runs, so there is no file-for-file match: None.
TC_RISK_OUTPUT_ROOT = None if IS_ERA5 else INPUT_ROOT.parents[2] / "tc_risk" / "output" / INPUT_ROOT.name
# ERA5 inputs that carry tc_risk's axisymmetric wind in the file itself ("axisymmetric_wind", added by
# 07_combine_era5_yearly_to_5yr.py --axisymmetric_wind), so stage 1 can run ER11 without TC_RISK_OUTPUT_ROOT.
AXISYMMETRIC_WIND_IN_INPUT = IS_ERA5 and ERA5_VARIANT in ("deg0p25_v4_ts3", "deg0p25_v4_ts3_fix")


def out(stage: str, admin_level: int | str | None = None) -> Path:
    """Output root for a stage, the run's tag in the version's place:
    out("stage1") -> stage1_v3 (cmip6), stage1_era5_v4 (era5 v4);
    out("stage3", 0) -> stage3_v3_admin0, stage3_era5_v4_admin0; finished ERA5 test runs: stage3_v3_admin0_era5_fix.
    Production runs sit in their run folder: era5/era5_v4_ts3_fix/stage1_era5_v4_ts3_fix, cmip6/cmip6_v4_ts3/stage1_cmip6_v4_ts3."""
    admin = "" if admin_level is None else f"_admin{admin_level}"
    return OUTPUT_ROOT / f"{stage}_{TAG}{admin}{_SUFFIX}"


def out_file(stem: str, ext: str) -> Path:
    """Output file in the output folder: out_file("storm_draw_admin0_count", ".parquet") ->
    storm_draw_admin0_count_v3.parquet (cmip6), storm_draw_admin0_count_era5_v4.parquet (era5 v4); in the run folder
    for production runs (cmip6/cmip6_v4_ts3/storm_draw_admin0_count_cmip6_v4_ts3.parquet)."""
    return OUTPUT_ROOT / f"{stem}_{TAG}{_SUFFIX}{ext}"


def drop_baseline(df: pd.DataFrame, col: str = "batch_year") -> pd.DataFrame:
    """Remove the historical-baseline batch (cmip6 only; era5 keeps every period)."""
    if BASELINE_BATCH_YEAR is None:
        return df
    return df[df[col] != BASELINE_BATCH_YEAR]
