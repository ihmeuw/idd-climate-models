"""
Orchestrator script for the full TC-risk pipeline.

This script creates a single Jobmon workflow with 4 levels:
  Level 1: Create folders (tc_risk input/output)
  Level 2: Process raw files directly to time-period files (one task per variable per time_period)
  Level 3: Run global TC-risk
  Level 4: Run basin TC-risk (one task per basin)

Time periods are model/variant/scenario-specific, loaded from the BayesPoisson
changepoint detection results in time_bins.csv.

ERA5 (--data_source era5): 5-year periods 1950-2025 and constant IBTrACS storm counts from
rfc.ERA5_TIME_BINS_DF_PATH, raw files checked per year instead of the CMIP6 validation, nothing is
deleted, and the Level 4 task list is written to CLIMADA_INPUT_PATH/era5 (never replaced). Run:
  python 00_orchestrator.py --data_source era5 --start_level 1 --end_level 4 --worker_python <env>/bin/python
"""

import sys
import os
import getpass
import uuid
import pandas as pd 
from pathlib import Path
from jobmon.client.tool import Tool

import idd_climate_models.constants as rfc
import idd_climate_models.orchestrator_utils as utils
from idd_climate_models.dictionary_utils import parse_results
from idd_climate_models.io_compare_utils import compare_model_validation
from idd_climate_models.resource_functions import (
    get_level2_resources, 
    get_level3_resources, 
    get_level4_resources
)
from idd_climate_models.time_period_functions import get_time_bins_path

# --- CONSTANT DEFINITIONS ---
repo_name = rfc.repo_name
package_name = rfc.package_name
RAW_DATA_PATH = rfc.RAW_DATA_PATH
PROCESSED_DATA_PATH = rfc.PROCESSED_DATA_PATH
TC_RISK_INPUT_PATH = rfc.TC_RISK_INPUT_PATH
TC_RISK_OUTPUT_PATH = rfc.TC_RISK_OUTPUT_PATH
TIME_BINS_DF_PATH = rfc.TIME_BINS_DF_PATH

hard_coded_level_4_memory = "35G"
# hard_coded_level_4_dask_memory = "30G"
hard_coded_level_4_dask_memory = hard_coded_level_4_memory
ERA5_LEVEL_4_MEMORY = "12G"  # job memory and dask total for ERA5 Level 4 (10 draws per task)
# ERA5 job resources per resolution and level. deg1p0 from the 1.0 deg runs; deg0p25 from its 2005 pilot
# (wf 649220: L2 <=12.1 GB / 3 min, L3 11.7 GB / 20 min, L4 50 draws 40-82 min at 64G) plus headroom.
ERA5_RESOURCES = {
    "deg1p0": {"l2": {"memory": "4G", "runtime": "30m"}, "l3": {"memory": "10G", "runtime": "30m"},
               "l4": {"memory": ERA5_LEVEL_4_MEMORY, "runtime": "1h"}},
    "deg0p25": {"l2": {"memory": "18G", "runtime": "45m"}, "l3": {"memory": "24G", "runtime": "90m"},
                "l4": {"memory": "48G", "runtime": "3h"}},
# Level 4 memory is also the dask total, split over tc_risk_n_procs (4) workers: each worker loads the 0.25 deg
# thermo + env_wnd fields, so 16G (3.6 GB/worker) killed every worker within seconds; 48G (10.8 GB/worker) runs.
}

BUFFER = 0.2
project = "proj_rapidresponse"
queue = 'all.q'
# Script locations: the step scripts next to this orchestrator, i.e. the repo it is run from
SCRIPT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = SCRIPT_ROOT.parents[1]  # <repo>/src, put on PYTHONPATH for the workers

# Configuration
DATA_SOURCE = "cmip6"
NUM_DRAWS = rfc.NUM_DRAWS
DRAWS_PER_BATCH = 10
MAX_PERIOD_DURATION = 5  # Maximum time period duration in years (None = use original bins)
TEST_RUN = 0  # Set to 0 for full run, >0 for test runs
STARTING_LEVEL = 4  # Level to start execution from (0, 1, 2, 3, or 4)
ENDING_LEVEL = 4    # Level to end execution at (0, 1, 2, 3, or 4)
ADD_DEPENDENCIES = True  # Set to False to run levels independently without upstream dependencies
BASINS = ['EP', 'NA', 'NI', 'SI', 'AU', 'SP', 'WP']
VERBOSE = False
DELETE_EXISTING_FOLDERS = True

DRY_RUN = False

# Command-line overrides (defaults are the values above), e.g. the ERA5 run:
#   python 00_orchestrator.py --data_source era5 --start_level 1 --end_level 4 --worker_python <env>/bin/python
import argparse
_parser = argparse.ArgumentParser(description="TC-risk pipeline orchestrator")
_parser.add_argument("--data_source", default=DATA_SOURCE, choices=["cmip6", "era5"])
_parser.add_argument("--start_level", type=int, default=STARTING_LEVEL)
_parser.add_argument("--end_level", type=int, default=ENDING_LEVEL)
_parser.add_argument("--worker_python", default="python",
                     help="Python the Slurm tasks run with (default: 'python' on the task's PATH)")
_parser.add_argument("--dry_run", action="store_true", default=DRY_RUN)
_parser.add_argument("--allow_existing_era5_outputs", action="store_true",
                     help="ERA5 from Level 1: run even if CLIMADA input track files already exist (resuming a run)")
_parser.add_argument("--output_root", default=None,
                     help="Write tc_risk and CLIMADA inputs/outputs under this folder instead of the team folder "
                          "(<root>/tc_risk, <root>/climada); raw data and storm counts are still read from the team folder")
_parser.add_argument("--era5_time_bins", default=None,
                     help="ERA5 storm count table (long format) instead of rfc.ERA5_TIME_BINS_DF_PATH, e.g. the "
                          "all-agency IBTrACS one-year table; its _time_bins_wide version must sit next to it")
_parser.add_argument("--draws_per_batch", type=int, default=DRAWS_PER_BATCH,
                     help="Draws per Level 4 task (e.g. 50 for one-year periods)")
_parser.add_argument("--start_year", type=int, default=None, help="Only run periods starting in or after this year")
_parser.add_argument("--end_year", type=int, default=None, help="Only run periods ending in or before this year")
_parser.add_argument("--era5_variants", nargs="+", default=None, choices=sorted(rfc.ERA5_VARIANT_GRIDS),
                     help="ERA5 resolutions to run (default rfc.ERA5_RUN_VARIANTS, i.e. deg1p0); the count table "
                          "must have rows for each")
_parser.add_argument("--cmip6_time_bins", default=None,
                     help="CMIP6: folder with the time bins (bayespoisson_time_bins*.csv incl. the _max_bin_5 files, as "
                          "written by 00_create_cmip6_time_bins.py) instead of tempestextremes/outputs/cmip6")
_parser.add_argument("--num_draws", type=int, default=None,
                     help=f"tc_risk draws per basin-period (default rfc.NUM_DRAWS = {rfc.NUM_DRAWS})")
_parser.add_argument("--keep_existing", action="store_true",
                     help="CMIP6: do not delete the existing tc_risk input/output and CLIMADA input folders before "
                          "Level 1 (e.g. environment files linked in from an earlier run)")
_parser.add_argument("--skip_env_done", action="store_true",
                     help="Levels 2-3 only for periods whose Level 3 files (env_wnd_*, thermo_*) are not already in the "
                          "tc_risk output folder; Level 1 and Level 4 still cover every period")
_parser.add_argument("--tc_risk_package", default=None,
                     help="Level 4: tc_risk parameter package (tc_risk_vendored/param_packages/<name>.json, e.g. v3), "
                          "passed to every task as TC_RISK_PACKAGE. Default: tc_risk as published")
_parser.add_argument("--fractional_counts", action="store_true",
                     help="Level 4: fractional storm counts. Every task gets IDD_FRACTIONAL_TRACKS=1 and the run's draw "
                          "count, and tc_risk places each bin's unrounded mean ({basin}_mean) across the draws "
                          "(tc_risk_vendored/util/compute.fractional_tracks) instead of making round(mean) in every "
                          "draw. Default: whole counts ({basin}_int)")
_parser.add_argument("--max_concurrent", type=int, default=5000,
                     help="most tasks running at once in the jobmon workflow (default 5000)")
_parser.add_argument("--l4_memory", default=None,
                     help=f"CMIP6 Level 4 job memory, also the dask total split over the {rfc.tc_risk_n_procs} workers "
                          f"(default {hard_coded_level_4_memory}). The 10-draw test used at most 6.4 GB per task "
                          "(mean 4.7), so 12G leaves 2.7 GB per worker")
_parser.add_argument("--l2_day_memory", default=None,
                     help="CMIP6 Level 2 memory for daily variables (ua, va) instead of resource_functions."
                          "get_level2_resources (80G for periods of <= 10 years); the 10-draw test used at most 24.5 GB")
_args = _parser.parse_args()
DATA_SOURCE = _args.data_source
STARTING_LEVEL = _args.start_level
ENDING_LEVEL = _args.end_level
DRY_RUN = _args.dry_run
DRAWS_PER_BATCH = _args.draws_per_batch
if _args.keep_existing:
    DELETE_EXISTING_FOLDERS = False
if _args.l4_memory:
    hard_coded_level_4_memory = hard_coded_level_4_dask_memory = _args.l4_memory
    print(f"Level 4 memory (job and dask total): {hard_coded_level_4_memory}")
if _args.l2_day_memory:
    print(f"Level 2 memory for daily variables: {_args.l2_day_memory}")
# Every task command starts with this: the chosen python, with this repo's src importable, plus any
# path settings the tasks must share with this orchestrator (read when constants is imported)
_task_env = [f"PYTHONPATH={SRC_ROOT}"]
if _args.output_root:
    rfc.set_output_root(_args.output_root)
    TC_RISK_INPUT_PATH = rfc.TC_RISK_INPUT_PATH
    TC_RISK_OUTPUT_PATH = rfc.TC_RISK_OUTPUT_PATH
    _task_env.append(f"{rfc.OUTPUT_ROOT_ENV}={Path(_args.output_root).resolve()}")
    print(f"Output root: {_args.output_root} (tc_risk -> {TC_RISK_INPUT_PATH.parent}, climada input -> {rfc.CLIMADA_INPUT_PATH})")
if _args.era5_time_bins:
    rfc.set_era5_time_bins(Path(_args.era5_time_bins).resolve())
    if not rfc.ERA5_TIME_BINS_WIDE_DF_PATH.exists():
        print(f"ERROR: wide table not found next to the long one: {rfc.ERA5_TIME_BINS_WIDE_DF_PATH}")
        sys.exit(1)
    _task_env.append(f"{rfc.ERA5_TIME_BINS_ENV}={rfc.ERA5_TIME_BINS_DF_PATH}")
    print(f"ERA5 storm counts: {rfc.ERA5_TIME_BINS_DF_PATH} (wide {rfc.ERA5_TIME_BINS_WIDE_DF_PATH.name})")
if _args.era5_variants:
    rfc.ERA5_RUN_VARIANTS = list(_args.era5_variants)
    print(f"ERA5 resolutions: {rfc.ERA5_RUN_VARIANTS}")
if _args.cmip6_time_bins:
    rfc.set_cmip6_time_bins(Path(_args.cmip6_time_bins).resolve())
    TIME_BINS_DF_PATH = rfc.TIME_BINS_DF_PATH
    _need = [rfc.TIME_BINS_DF_PATH, rfc.TIME_BINS_WIDE_DF_PATH]
    if MAX_PERIOD_DURATION:
        _need += [rfc.TIME_BINS_DF_PATH.parent / f"bayespoisson_time_bins{w}_max_bin_{MAX_PERIOD_DURATION}.csv"
                  for w in ("", "_wide")]
    _missing = [p for p in _need if not p.exists()]
    if _missing:
        print(f"ERROR: CMIP6 time bins folder lacks {[p.name for p in _missing]}")
        sys.exit(1)
    _task_env.append(f"{rfc.CMIP6_TIME_BINS_ENV}={rfc.TIME_BINS_DF_PATH.parent}")
    print(f"CMIP6 time bins: {rfc.TIME_BINS_DF_PATH.parent}")
if _args.tc_risk_package:
    _pkg_file = SRC_ROOT / "idd_climate_models" / "tc_risk_vendored" / "param_packages" / f"{_args.tc_risk_package}.json"
    if not _pkg_file.exists():
        print(f"ERROR: tc_risk parameter package not found: {_pkg_file}")
        sys.exit(1)
    _task_env.append(f"TC_RISK_PACKAGE={_args.tc_risk_package}")
    print(f"tc_risk parameter package: {_args.tc_risk_package} ({_pkg_file})")
if _args.num_draws:
    rfc.NUM_DRAWS = NUM_DRAWS = _args.num_draws
    _task_env.append(f"{rfc.NUM_DRAWS_ENV}={NUM_DRAWS}")
    print(f"Draws per basin-period: {NUM_DRAWS}")
if _args.fractional_counts:
    # the placement needs the run's number of draws, so pass it even when --num_draws is not given
    _task_env.append("IDD_FRACTIONAL_TRACKS=1")
    if not _args.num_draws:
        _task_env.append(f"{rfc.NUM_DRAWS_ENV}={NUM_DRAWS}")
    print(f"Fractional storm counts: each bin's mean placed across the {NUM_DRAWS} draws")
if DATA_SOURCE == "cmip6" and DELETE_EXISTING_FOLDERS and not _args.output_root and not DRY_RUN \
        and _args.start_level <= 1 <= _args.end_level:
    # Without --output_root, the deletion before Level 1 would remove the team's CMIP6 tc_risk and CLIMADA input folders
    print("ERROR: a CMIP6 run from Level 1 deletes the existing CMIP6 folders. Give --output_root for a new run, or "
          "--keep_existing.")
    sys.exit(1)
PYTHON_CMD = f"env {' '.join(_task_env)} {_args.worker_python}"

IS_ERA5 = DATA_SOURCE == "era5"
level4_assignments_df = None  # set by STEP 4C when Level 1 runs
if IS_ERA5:
    # Never delete for ERA5: the team tc_risk/climada folders are only ever added to
    DELETE_EXISTING_FOLDERS = False

# Validation configuration
INPUT_DATA_TYPE = "data"
INPUT_IO_TYPE = "raw"


# ============================================================================
# STAGE 1: LOAD TIME BINS (Model/Variant/Scenario-specific)
# ============================================================================

print("=" * 80)
print("STEP 1: Loading time bins from BayesPoisson changepoint detection")
print("=" * 80)

if IS_ERA5:
    # ERA5: 5-year periods 1950-2025 with a constant IBTrACS count per basin (00_create_era5_storm_counts.py),
    # limited to the resolutions in the run
    time_bins_path = rfc.ERA5_TIME_BINS_DF_PATH
    time_bins_df = pd.read_csv(time_bins_path, keep_default_na=False)  # basin 'NA' (North Atlantic) stays a string
    time_bins_df = time_bins_df[time_bins_df['variant'].isin(rfc.ERA5_RUN_VARIANTS)]
    print(f"ERA5 time bins from {time_bins_path} (variants {rfc.ERA5_RUN_VARIANTS})")
else:
    # Get appropriate time bins file (chunked if MAX_PERIOD_DURATION is set)
    time_bins_path = get_time_bins_path(MAX_PERIOD_DURATION)
    time_bins_df = pd.read_csv(time_bins_path)

    # Filter to BayesPoisson method only (already filtered if using chunked file)
    if MAX_PERIOD_DURATION is None:
        time_bins_df = time_bins_df[time_bins_df['method'] == 'BayesPoisson']

# Get unique (model, variant, scenario, time_period) combinations
time_bins_df['time_period'] = time_bins_df['start_year'].astype(str) + '-' + time_bins_df['end_year'].astype(str)

# All periods before any year filter: the ERA5 Level 4 task list always covers every period, so runs over
# different year ranges share one list (task ids stay the same) and a later run can add the other years
all_period_tasks = (time_bins_df[['model', 'variant', 'scenario', 'time_period', 'start_year', 'end_year']]
                    .drop_duplicates().to_dict('records'))
# Basin-periods with a storm count of 0 (e.g. all-agency IBTrACS, SP early 1950s): no Level 4 tasks, so
# tc_risk is never asked for zero storms; those basin-years simply contribute no storms
zero_count_basins = set()
if IS_ERA5 and 'int_storms' in time_bins_df.columns:
    _zero = time_bins_df[(time_bins_df['int_storms'] == 0) & (time_bins_df['basin'] != 'GL')]
    zero_count_basins = set(zip(_zero['model'], _zero['variant'], _zero['scenario'], _zero['time_period'], _zero['basin']))
    if zero_count_basins:
        print(f"{len(zero_count_basins)} basin-periods have 0 storms and get no Level 4 tasks: "
              f"{sorted(f'{b} {tp}' for _, _, _, tp, b in zero_count_basins)}")
if _args.start_year is not None:
    time_bins_df = time_bins_df[time_bins_df['start_year'] >= _args.start_year]
if _args.end_year is not None:
    time_bins_df = time_bins_df[time_bins_df['end_year'] <= _args.end_year]
if _args.start_year is not None or _args.end_year is not None:
    print(f"Year filter {_args.start_year}-{_args.end_year}: periods "
          f"{', '.join(sorted(time_bins_df['time_period'].unique()))}")

if IS_ERA5 and STARTING_LEVEL <= 1 and not _args.allow_existing_era5_outputs:
    # Level 4 skips draws whose CLIMADA input track file already exists, so the periods in a fresh run must start empty
    _existing = [f for tp in time_bins_df['time_period'].unique()
                 for f in (rfc.CLIMADA_INPUT_PATH / DATA_SOURCE).glob(f"*/*/*/{tp}/*/tracks_*.nc")]
    if _existing:
        print(f"ERROR: {len(_existing)} ERA5 track files already exist for these periods under "
              f"{rfc.CLIMADA_INPUT_PATH / DATA_SOURCE}, e.g. {_existing[0]}")
        print("Level 4 would count them as finished draws. Remove them by hand, or pass "
              "--allow_existing_era5_outputs to resume a run.")
        sys.exit(1)

unique_time_bins = time_bins_df[['model', 'variant', 'scenario', 'time_period', 'start_year', 'end_year']].drop_duplicates()

print(f"Loaded {len(unique_time_bins)} unique (model, variant, scenario, time_period) combinations")

# Create a lookup: (model, variant, scenario) -> list of time_periods
time_bins_lookup = {}
for _, row in unique_time_bins.iterrows():
    key = (row['model'], row['variant'], row['scenario'])
    if key not in time_bins_lookup:
        time_bins_lookup[key] = []
    time_bins_lookup[key].append({
        'time_period': row['time_period'],
        'start_year': row['start_year'],
        'end_year': row['end_year']
    })

print(f"Found {len(time_bins_lookup)} unique (model, variant, scenario) combinations with time bins")

# ============================================================================
# STAGE 1.5: FILTER TO RERUN COMBINATIONS (if enabled)
# ============================================================================

# Initialize rerun_set to avoid NameError (used in Stage 5)
rerun_set = set()

# ============================================================================
# STAGE 2: VALIDATE RAW DATA (Only needed if Level 1 or 2 will run)
# ============================================================================

if STARTING_LEVEL <= 2 and IS_ERA5:
    print("\n" + "=" * 80)
    print("STEP 2: Checking ERA5 raw files (one file per variable per year)")
    print("=" * 80)
    # The CMIP6 validation does not know the ERA5 layout; check every yearly file the run needs instead
    input_complete_model_variants = []
    variable_detail_map = {}
    for variant in rfc.ERA5_RUN_VARIANTS:
        grid = rfc.ERA5_VARIANT_GRIDS[variant]
        years = range(int(time_bins_df['start_year'].min()), int(time_bins_df['end_year'].max()) + 1)
        missing = []
        for variable in rfc.VARIABLES[DATA_SOURCE]:
            era5_var, era5_freq = rfc.ERA5_RAW_VARIABLES[variable]
            raw_dir = RAW_DATA_PATH / 'era5' / 'model' / 'variant' / 'historical' / era5_var / f"degree_{grid}" / era5_freq
            missing += [f"{era5_var} {y}" for y in years if not (raw_dir / f"era5_{era5_var}_{era5_freq}_{y}.nc").exists()]
            variable_detail_map[(rfc.ERA5_MODEL, variant, 'historical', variable)] = {
                'grid': grid, 'frequency': rfc.ERA5_FREQUENCIES[variable], 'raw_files': []}
        if missing:
            print(f"  {variant}: {len(missing)} raw files missing, e.g. {missing[:5]} -> variant skipped")
        else:
            print(f"  {variant}: all {len(rfc.VARIABLES[DATA_SOURCE])} variables x {len(years)} years present")
            input_complete_model_variants.append((rfc.ERA5_MODEL, variant))

elif STARTING_LEVEL <= 2:
    print("\n" + "=" * 80)
    print("STEP 2: Validating raw data completeness")
    print("=" * 80)

    validation_info = compare_model_validation(
        input_data_type=INPUT_DATA_TYPE,
        input_io_type=INPUT_IO_TYPE,
        output_data_type="tc_risk",
        output_io_type="input",
        data_source=DATA_SOURCE,
        verbose=VERBOSE,
        rerun_all=True,
    )

    input_complete_model_variants = validation_info["input_complete_model_variants"]
    print(f"\nFound {len(input_complete_model_variants)} complete model/variant combinations in raw data")

    # Get the full variable details for each model/variant
    full_path_list = parse_results(validation_info["input_validation_dict"], 'all')

    # Build variable detail map: {(model, variant, scenario, variable): {'grid': 'gn', 'frequency': 'day', 'files': [...]}}
    variable_detail_map = {}
    for item in full_path_list:
        key = (item['model'], item['variant'], item['scenario'], item['variable'])

        # Get raw files for this variable
        raw_dir = RAW_DATA_PATH / DATA_SOURCE / item['model'] / item['variant'] / item['scenario'] / item['variable'] / item['grid'] / item['frequency']
        raw_files = sorted(raw_dir.glob("*.nc")) if raw_dir.exists() else []

        variable_detail_map[key] = {
            'grid': item['grid'],
            'frequency': item['frequency'],
            'raw_files': raw_files
        }
else:
    # Skip validation but still need variable_detail_map for Level 2 if it runs
    input_complete_model_variants = []
    variable_detail_map = {}

# ============================================================================
# STAGE 3: CROSS-REFERENCE AND BUILD TASK LIST
# ============================================================================

print("\n" + "=" * 80)
print("STEP 3: Cross-referencing validation with time bins")
print("=" * 80)

# Find model/variants that are both complete in raw data AND have time bins
tasks_to_run = []

if STARTING_LEVEL <= 2:
    for model_variant_tuple in input_complete_model_variants:
        model_name, variant_name = model_variant_tuple

        for scenario in rfc.SCENARIOS:
            key = (model_name, variant_name, scenario)

            if key not in time_bins_lookup:
                if VERBOSE:
                    print(f"  Skipping {model_name}/{variant_name}/{scenario}: no time bins defined")
                continue

            time_periods = time_bins_lookup[key]

            for tp_info in time_periods:
                tasks_to_run.append({
                    'model': model_name,
                    'variant': variant_name,
                    'scenario': scenario,
                    'time_period': tp_info['time_period'],
                    'start_year': tp_info['start_year'],
                    'end_year': tp_info['end_year'],
                })
else:
    # For levels 3+ only, build task list from the FILTERED time_bins_df
    unique_tasks = time_bins_df[['model', 'variant', 'scenario', 'time_period', 'start_year', 'end_year']].drop_duplicates()
    
    for _, row in unique_tasks.iterrows():
        tasks_to_run.append({
            'model': row['model'],
            'variant': row['variant'],
            'scenario': row['scenario'],
            'time_period': row['time_period'],
            'start_year': row['start_year'],
            'end_year': row['end_year'],
        })

print(f"\nTotal tasks: {len(tasks_to_run)} (model/variant/scenario/time_period combinations)")

if not tasks_to_run:
    print("\nNo tasks to run. Exiting.")
    sys.exit(0)

# Apply test run limit if specified
if TEST_RUN > 0:
    print(f"\nTEST MODE: Limiting to {TEST_RUN} tasks")
    tasks_to_run = tasks_to_run[:TEST_RUN]

# Validate level configuration
if STARTING_LEVEL < 0 or ENDING_LEVEL > 4 or STARTING_LEVEL > ENDING_LEVEL:
    print(f"\nERROR: Invalid level configuration. STARTING_LEVEL={STARTING_LEVEL}, ENDING_LEVEL={ENDING_LEVEL}")
    print("Valid range: 0-4 and STARTING_LEVEL <= ENDING_LEVEL")
    sys.exit(1)

print(f"\nRunning Levels {STARTING_LEVEL} through {ENDING_LEVEL}")
print(f"Add dependencies between levels: {ADD_DEPENDENCIES}")

# ============================================================================
# STAGE 4: FILTER TASKS BASED ON STARTING LEVEL
# ============================================================================

# Initialize variables that may be used later (avoid NameError)
level3_finished = []
level3_not_finished = []
level3_tasks_to_create = []
level4_tasks_to_check = []

if STARTING_LEVEL >= 3:
    print("\n" + "=" * 80)
    print("STEP 4: Filtering tasks based on current Level 3 and Level 4 status")
    print("=" * 80)
    
    # Identify which tasks have finished L3 and which haven't
    tc_risk_base = TC_RISK_OUTPUT_PATH / DATA_SOURCE
    for task in tasks_to_run:
        if utils.check_level3_output_finished(
            task['model'], task['variant'], task['scenario'], 
            task['time_period'], tc_risk_base
        ):
            level3_finished.append(task)
        else:
            level3_not_finished.append(task)
    
    print(f"\nLevel 3 status across all tasks:")
    print(f"  Finished:     {len(level3_finished)}")
    print(f"  Not finished: {len(level3_not_finished)}")
    
    # ========== LOGIC FOR STARTING_LEVEL = 3 ==========
    if STARTING_LEVEL == 3:
        print(f"\n✓ STARTING_LEVEL = 3")
        print(f"  - Will RUN Level 3 for the {len(level3_not_finished)} unfinished tasks")
        print(f"  - Will RUN Level 4 for both:")
        print(f"    (a) L4 basins under the {len(level3_not_finished)} L3 tasks being run (with L3 dependency)")
        print(f"    (b) L4 basins that haven't passed L4 test under finished L3 tasks")
        
        # Tasks for which we'll create Level 3 (unfinished only)
        level3_tasks_to_create = level3_not_finished
        
        # Tasks for which we'll check and potentially create Level 4
        # = all tasks (both finished and unfinished L3)
        level4_tasks_to_check = tasks_to_run
        
        print(f"\nLevel 3 tasks to create: {len(level3_tasks_to_create)}")
        if level3_tasks_to_create and VERBOSE:
            print(f"  First 10:")
            for task in level3_tasks_to_create[:10]:
                print(f"    {task['model']}/{task['variant']}/{task['scenario']}/{task['time_period']}")
    
    # ========== LOGIC FOR STARTING_LEVEL = 4 ==========
    elif STARTING_LEVEL == 4:
        print(f"\n✓ STARTING_LEVEL = 4")
        print(f"  - Will SKIP Level 3 entirely")
        print(f"  - Will RUN Level 4 ONLY for basins where:")
        print(f"    (a) The time-period passed L3 test ({len(level3_finished)} tasks)")
        print(f"    (b) The basin failed L4 test (NUM_DRAWS+1 files)")
        
        # Tasks for which we'll check Level 4
        # = only finished L3 tasks
        level4_tasks_to_check = level3_finished
        
        print(f"\nLevel 4 will be checked for: {len(level4_tasks_to_check)} tasks with finished L3")

# ============================================================================
# STAGE 4B: DETERMINE WHICH BASINS NEED DRAW STATUS FILES (LEVEL 0 ONLY)
# ============================================================================
level0_basin_tasks = []

if STARTING_LEVEL <= 0 and ENDING_LEVEL >= 0:
    print("\n" + "=" * 80)
    print("STEP 4B: Determining basins for Level 0 (draw status files)")
    print("=" * 80)
    
    # For Level 0, we need to create draw status files for ALL basins
    # across all model/variant/scenario/time_period combinations
    for task in tasks_to_run:
        model, variant, scenario, time_period = task['model'], task['variant'], task['scenario'], task['time_period']
        
        basins_to_process = BASINS
        
        for basin in basins_to_process:
            level0_basin_tasks.append({
                'model': model,
                'variant': variant,
                'scenario': scenario,
                'time_period': time_period,
                'basin': basin
            })
    
    print(f"\nLevel 0 basin tasks (draw status files): {len(level0_basin_tasks)}")
    if VERBOSE and level0_basin_tasks:
        print(f"First 10:")
        for i, task in enumerate(level0_basin_tasks[:10]):
            print(f"  {task['model']}/{task['variant']}/{task['scenario']}/{task['time_period']}/{task['basin']}")

# ============================================================================
# STAGE 4C: CREATE LEVEL 4 TASK ASSIGNMENTS WHEN RUNNING LEVEL 1
# ============================================================================

if STARTING_LEVEL <= 1 and ENDING_LEVEL >= 1:
    print("\n" + "=" * 80)
    print("STEP 4C: Creating Level 4 task assignments (full run for all combinations)")
    print("=" * 80)
    
    # When running Level 1 (creating folders), we create task assignments for ALL draws
    # for ALL basins for ALL combinations in tasks_to_run
    
    # ERA5: the list covers every period (not just this run's years) so all ERA5 runs share one list
    assignment_combos = all_period_tasks if IS_ERA5 else tasks_to_run
    print(f"\nCreating task assignments for {len(assignment_combos)} combinations")
    print(f"  Basins: {', '.join(BASINS)}")
    print(f"  Draws per combination: {NUM_DRAWS}")
    print(f"  Draws per batch: {DRAWS_PER_BATCH}")
    
    # Calculate batches
    num_batches_per_basin = (NUM_DRAWS + DRAWS_PER_BATCH - 1) // DRAWS_PER_BATCH
    
    assignments = []
    task_id = 1
    
    for task in assignment_combos:
        model = task['model']
        variant = task['variant']
        scenario = task['scenario']
        time_period = task['time_period']
        
        for basin in BASINS:
            if (model, variant, scenario, time_period, basin) in zero_count_basins:
                continue  # 0 storms in this basin-period: nothing to simulate
            for batch_idx in range(num_batches_per_basin):
                batch_start = batch_idx * DRAWS_PER_BATCH
                batch_end = min(batch_start + DRAWS_PER_BATCH, NUM_DRAWS)
                
                # Add all draws in this batch
                for draw in range(batch_start, batch_end):
                    assignments.append({
                        'task_id': task_id,
                        'model': model,
                        'variant': variant,
                        'scenario': scenario,
                        'time_period': time_period,
                        'basin': basin,
                        'draw': draw
                    })
                
                task_id += 1
    
    # Save to file
    assignments_df = pd.DataFrame(assignments)
    if IS_ERA5:
        # ERA5: write where Level 4 reads it (CLIMADA_INPUT_PATH), and never replace an existing list
        output_file = rfc.CLIMADA_INPUT_PATH / DATA_SOURCE / "level_4_task_assignments.csv"
        if output_file.exists():
            existing = pd.read_csv(output_file, keep_default_na=False)
            if not existing.equals(assignments_df):
                print(f"\nERROR: {output_file} exists with different assignments; left as is. "
                      f"Remove it by hand to regenerate.")
                sys.exit(1)
            print(f"\nTask assignments already exist and match: {output_file}")
    elif _args.output_root:
        # CMIP6 in a new output root: write where Level 4 (05_run_basin_tc_risk.py) and CLIMADA read it
        output_file = rfc.CLIMADA_INPUT_PATH / DATA_SOURCE / "level_4_task_assignments.csv"
        if output_file.exists() and not DRY_RUN:
            existing = pd.read_csv(output_file, keep_default_na=False)
            if not existing.equals(assignments_df):
                print(f"\nERROR: {output_file} exists with different assignments; left as is.")
                sys.exit(1)
            print(f"\nTask assignments already exist and match: {output_file}")
    else:
        output_file = TC_RISK_INPUT_PATH / DATA_SOURCE / "level_4_task_assignments.csv"
    level4_assignments_df = assignments_df  # Level 4 uses these directly (also in a dry run)
    _no_write_on_dry_run = IS_ERA5 or bool(_args.output_root)
    if DRY_RUN and _no_write_on_dry_run:
        print(f"\nDRY RUN: would write {output_file}")
    elif not output_file.exists() or not IS_ERA5:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        assignments_df.to_csv(output_file, index=False)

    total_tasks = assignments_df['task_id'].nunique()
    print(f"\n✅ Task assignments{' (not written: dry run)' if DRY_RUN and _no_write_on_dry_run else ' file'}:")
    print(f"   File: {output_file}")
    print(f"   Total tasks: {total_tasks}")
    print(f"   Total rows: {len(assignments_df)}")
    print(f"   Format: {len(assignment_combos)} combinations × {len(BASINS)} basins × {num_batches_per_basin} batches = {total_tasks} tasks")

# ============================================================================
# JOBMON SETUP & TEMPLATES
# ============================================================================

print("\n" + "=" * 80)
print("STEP 6: Setting up Jobmon workflow")
print("=" * 80)

user = getpass.getuser()

wf_uuid = uuid.uuid4()
tool_name = f"{package_name}_tc_risk_pipeline"
tool = Tool(name=tool_name)

workflow = tool.create_workflow(
    name=f"{tool_name}_workflow_{wf_uuid}",
    max_concurrently_running=_args.max_concurrent,
)

# Set Default Compute Resources
workflow.set_default_compute_resources_from_dict(
    cluster_name="slurm",
    dictionary={
        "memory": "2G", "cores": 1, "runtime": "10m",
        "queue": queue, "project": project,
    }
)

# --- Template 0-A: Create Draw Status File (Level 0) ---
draw_status_template = tool.get_task_template(
    template_name="create_draw_status_file",
    default_cluster_name="slurm",
    default_compute_resources={
        "memory": "2G", "cores": 1, "runtime": "1h",
        "queue": queue, "project": project,
    },
    command_template=(
        "{python_cmd} {script_root}/00_create_draw_status_file.py "
        "--data_source {{data_source}} "
        "--model {{model}} "
        "--variant {{variant}} "
        "--scenario {{scenario}} "
        "--time_period {{time_period}} "
        "--basin {{basin}} "
    ).format(script_root=SCRIPT_ROOT, python_cmd=PYTHON_CMD),
    node_args=["data_source", "model", "variant", "scenario", "time_period", "basin"],
)

# --- Template 0-B: Create Task Assignments (Level 0) ---
task_assignment_template = tool.get_task_template(
    template_name="create_level_4_task_assignments",
    default_cluster_name="slurm",
    default_compute_resources={
        "memory": "2G", "cores": 1, "runtime": "5m",
        "queue": queue, "project": project,
    },
    command_template=(
        "{python_cmd} {script_root}/00_create_level_4_task_assignments.py "
        "--data_source {{data_source}} "
        "--draws_per_batch {{draws_per_batch}} "
        "--max_period_duration {{max_period_duration}} "
    ).format(script_root=SCRIPT_ROOT, python_cmd=PYTHON_CMD),
    node_args=["data_source", "draws_per_batch", "max_period_duration"],
)

# --- Template 1: Folder Creation (Level 1) ---
# Note: Deletion is now handled at orchestrator level (top-level data_source dirs)
# so we don't pass --delete_destination_folder to individual tasks

folder_template = tool.get_task_template(
    template_name="create_folders",
    default_cluster_name="slurm",
    default_compute_resources={
        "memory": "1G", "cores": 1, "runtime": "5m",
        "queue": queue, "project": project,
    },
    command_template=(
        "{python_cmd} {script_root}/01_create_folders.py "
        "--data_source {{data_source}} "
        "--model {{model}} "
        "--variant {{variant}} "
        "--scenario {{scenario}} "
        "--time_period {{time_period}} "
    ).format(script_root=SCRIPT_ROOT, python_cmd=PYTHON_CMD),
    node_args=["data_source", "model", "variant", "scenario", "time_period"],
)

# --- Template 2: Process Raw to Time-Period (Level 2) ---
process_variable_template = tool.get_task_template(
    template_name="process_variable",
    default_cluster_name="slurm",
    default_compute_resources={
        "memory": "16G", "cores": 4, "runtime": "1h",
        "queue": queue, "project": project,
    },
    command_template=(
        "{python_cmd} {script_root}/02_process_variable.py "
        "--data_source {{data_source}} "
        "--model {{model}} "
        "--variant {{variant}} "
        "--scenario {{scenario}} "
        "--time_period {{time_period}} "
        "--variable {{variable}} "
        "--grid {{grid}} "
        "--frequency {{frequency}} "
    ).format(script_root=SCRIPT_ROOT, python_cmd=PYTHON_CMD),
    node_args=["data_source", "model", "variant", "scenario", "time_period", "variable", "grid", "frequency"],
)

# --- Template 3: Global TC-Risk Run ---
global_run_template = tool.get_task_template(
    template_name="run_global_tc_risk",
    default_cluster_name="slurm",
    default_compute_resources={
        "memory": "40G", "cores": rfc.tc_risk_n_procs + 4, "runtime": "1h",
        "queue": queue, "project": project,
    },
    command_template=(
        "{python_cmd} {script_root}/04_run_global_tc_risk.py "
        "--data_source {{data_source}} "
        "--model {{model}} "
        "--variant {{variant}} "
        "--scenario {{scenario}} "
        "--time_period {{time_period}} "
    ).format(script_root=SCRIPT_ROOT, python_cmd=PYTHON_CMD),
    node_args=["data_source", "model", "variant", "scenario", "time_period"],
)

# --- Template 4: Basin TC-Risk Run (task-based only) ---
basin_run_template = tool.get_task_template(
    template_name="run_basin_tc_risk",
    default_cluster_name="slurm",
    default_compute_resources={
        "memory": "25G", 
        "cores": rfc.tc_risk_n_procs + 4, 
        "runtime": "4h",
        "queue": queue, 
        "project": project,
    },
    command_template=(
        "{python_cmd} {script_root}/05_run_basin_tc_risk.py "
        "--data_source {{data_source}} "
        "--task_id {{task_id}} "
        "--total_memory {{total_memory}} "
    ).format(script_root=SCRIPT_ROOT, python_cmd=PYTHON_CMD),
    node_args=["data_source", "task_id", "total_memory"],
)

# ============================================================================
# TASK CREATION AND NESTED DEPENDENCIES
# ============================================================================

print("\n" + "=" * 80)
print("STEP 7: Creating Jobmon tasks with dependencies")
print("=" * 80)

all_tasks = []
dependencies = []

# ========== LEVEL 0 ==========
level0_draw_status_tasks = []
level0_task_assignment_task = None

if STARTING_LEVEL <= 0 and ENDING_LEVEL >= 0:
    print(f"Creating Level 0 tasks: {len(level0_basin_tasks)} draw status files")
    
    # Level 0-A: Create draw status file for each basin
    for task_info in level0_basin_tasks:
        draw_status_task = draw_status_template.create_task(
            data_source=DATA_SOURCE,
            model=task_info['model'],
            variant=task_info['variant'],
            scenario=task_info['scenario'],
            time_period=task_info['time_period'],
            basin=task_info['basin'],
        )
        all_tasks.append(draw_status_task)
        level0_draw_status_tasks.append(draw_status_task)
    
    # Level 0-B: Create task assignments (depends on all draw status files)
    level0_task_assignment_task = task_assignment_template.create_task(
        data_source=DATA_SOURCE,
        draws_per_batch=str(DRAWS_PER_BATCH),
        max_period_duration=str(MAX_PERIOD_DURATION) if MAX_PERIOD_DURATION else "None",
    )
    all_tasks.append(level0_task_assignment_task)
    
    # Dependencies: task assignment depends on all draw status files
    if ADD_DEPENDENCIES:
        for draw_status_task in level0_draw_status_tasks:
            dependencies.append((level0_task_assignment_task, draw_status_task))
    
    print(f"  Created {len(level0_draw_status_tasks)} draw status tasks")
    print(f"  Created 1 task assignment task")

# ========== DELETE TOP-LEVEL DIRECTORIES (BEFORE LEVEL 1) ==========
if DELETE_EXISTING_FOLDERS and STARTING_LEVEL <= 1 and ENDING_LEVEL >= 1:
    print("\n" + "=" * 80)
    print("DELETING existing data_source directories before Level 1")
    print("=" * 80)
    
    import subprocess
    import time
    
    # Define the three top-level directories to delete
    dirs_to_delete = [
        TC_RISK_INPUT_PATH / DATA_SOURCE,
        TC_RISK_OUTPUT_PATH / DATA_SOURCE,
        rfc.CLIMADA_INPUT_PATH / DATA_SOURCE,
    ]
    
    renamed_count = 0
    for dir_path in dirs_to_delete:
        if dir_path.exists():
            # Fast delete: rename with timestamp, then delete in background
            suffix = f'_DELETE_{int(time.time() * 1000000)}'
            renamed_path = dir_path.parent / (dir_path.name + suffix)
            
            print(f"\n  Renaming for async deletion: {dir_path}")
            print(f"    → {renamed_path.name}")
            dir_path.rename(renamed_path)
            renamed_count += 1
            
            # Launch background deletion with low I/O priority
            subprocess.Popen(
                ['ionice', '-c', '3', 'rm', '-rf', str(renamed_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        else:
            print(f"\n  Directory doesn't exist (skip): {dir_path}")
    
    print(f"\n✅ Renamed {renamed_count} directories for background deletion")
    if renamed_count > 0:
        print(f"   (Level 1 folder creation will now create fresh directories)")
    else:
        print(f"   (No directories needed deletion)")

# ========== PERIODS WHOSE ENVIRONMENT FILES ARE ALREADY IN PLACE (--skip_env_done) ==========
env_done = set()
if _args.skip_env_done:
    env_done = {(t['model'], t['variant'], t['scenario'], t['time_period']) for t in tasks_to_run
                if utils.check_level3_output_finished(t['model'], t['variant'], t['scenario'], t['time_period'],
                                                      TC_RISK_OUTPUT_PATH / DATA_SOURCE)}
    print(f"\n--skip_env_done: {len(env_done)} of {len(tasks_to_run)} periods already have env_wnd/thermo files; "
          f"Levels 2-3 run for the other {len(tasks_to_run) - len(env_done)}")

# ========== LEVELS 1 & 2 ==========
level2_tasks_dict = {}
folder_tasks_dict = {}
if STARTING_LEVEL <= 2:
    for task_info in tasks_to_run:
        model_name = task_info['model']
        variant_name = task_info['variant']
        scenario_name = task_info['scenario']
        time_period_str = task_info['time_period']

        # Define model/variant/scenario/time_period key
        mvst_key = (model_name, variant_name, scenario_name, time_period_str)

        # --- LEVEL 1: FOLDER CREATION ---
        if STARTING_LEVEL <= 1 and ENDING_LEVEL >= 1:
            folder_task = folder_template.create_task(
                data_source=DATA_SOURCE,
                model=model_name,
                variant=variant_name,
                scenario=scenario_name,
                time_period=time_period_str,
            )
            all_tasks.append(folder_task)
            folder_tasks_dict[mvst_key] = folder_task
        else:
            folder_task = None

        # --- LEVEL 2: PROCESS RAW FILES TO TIME-PERIOD FILES ---
        process_tasks_for_this_mvst_combo = []

        if STARTING_LEVEL <= 2 and ENDING_LEVEL >= 2 and mvst_key not in env_done:
            for variable in rfc.VARIABLES[DATA_SOURCE]:
                detail_lookup_key = (model_name, variant_name, scenario_name, variable)
                details = variable_detail_map.get(detail_lookup_key)

                if details is None:
                    if VERBOSE:
                        print(f"  Warning: No details found for {detail_lookup_key}, skipping")
                    continue

                grid = details['grid']
                frequency = details['frequency']

                if IS_ERA5:
                    # Native ERA5 staging only copies yearly files (test: <=1 min, <0.7 GB per variable)
                    resources = {"cores": 1, **ERA5_RESOURCES[variant_name]["l2"]}
                else:
                    resources = get_level2_resources(time_period_str, variable, frequency)
                    if _args.l2_day_memory and 'day' in frequency.lower():
                        resources = {**resources, "memory": _args.l2_day_memory}

                process_task = process_variable_template.create_task(
                    compute_resources={
                        "memory": resources["memory"],
                        "cores": resources["cores"],
                        "runtime": resources["runtime"],
                        "queue": queue,
                        "project": project,
                    },
                    data_source=DATA_SOURCE,
                    model=model_name,
                    variant=variant_name,
                    scenario=scenario_name,
                    time_period=time_period_str,
                    variable=variable,
                    grid=grid,
                    frequency=frequency,
                )
                all_tasks.append(process_task)
                process_tasks_for_this_mvst_combo.append(process_task)

                # Dependency: process_task depends on folder_task
                if ADD_DEPENDENCIES and folder_task is not None and STARTING_LEVEL <= 1:
                    dependencies.append((process_task, folder_task))

            # Store process tasks for this combo
            if process_tasks_for_this_mvst_combo:
                level2_tasks_dict[mvst_key] = process_tasks_for_this_mvst_combo

# ========== LEVEL 3 ==========
level3_tasks_dict = {}  # Map (model, variant, scenario, time_period) -> task for dependencies

if STARTING_LEVEL <= 3 and ENDING_LEVEL >= 3:
    if STARTING_LEVEL == 3:
        tasks_for_level3 = level3_tasks_to_create
    else:
        tasks_for_level3 = tasks_to_run
    tasks_for_level3 = [t for t in tasks_for_level3
                        if (t['model'], t['variant'], t['scenario'], t['time_period']) not in env_done]

    for task_info in tasks_for_level3:
        model_name = task_info['model']
        variant_name = task_info['variant']
        scenario_name = task_info['scenario']
        time_period_str = task_info['time_period']
        mvst_key = (model_name, variant_name, scenario_name, time_period_str)

        if IS_ERA5:
            # Test at 1.0 deg, 5-year period: 3 min, 1.6 GB
            resources = {"cores": rfc.tc_risk_n_procs + 1, **ERA5_RESOURCES[variant_name]["l3"]}
        else:
            resources = get_level3_resources(time_period_str)

        global_task = global_run_template.create_task(
            compute_resources={
                "memory": resources["memory"],
                "cores": resources["cores"],
                "runtime": resources["runtime"],
                "queue": queue,
                "project": project,
            },
            data_source=DATA_SOURCE,
            model=model_name,
            variant=variant_name,
            scenario=scenario_name,
            time_period=time_period_str,
        )
        all_tasks.append(global_task)
        level3_tasks_dict[mvst_key] = global_task

        # Dependency: global_task depends on process_tasks (if Level 2 ran)
        if ADD_DEPENDENCIES and STARTING_LEVEL <= 2:
            # Find the process tasks for this combo
            if mvst_key in level2_tasks_dict:
                for process_task in level2_tasks_dict[mvst_key]:
                    dependencies.append((global_task, process_task))

# ========== LEVEL 4 (TASK-BASED) ==========
if STARTING_LEVEL <= 4 and ENDING_LEVEL >= 4:
    # Check if level_4_task_assignments.csv exists
    level_4_task_assignments_path = rfc.CLIMADA_INPUT_PATH / DATA_SOURCE / "level_4_task_assignments.csv"

    if (IS_ERA5 or _args.output_root) and level4_assignments_df is not None:
        pass  # made by STEP 4C in this run
    elif not level_4_task_assignments_path.exists():
        print(f"\n⚠️  ERROR: level_4_task_assignments.csv not found at {level_4_task_assignments_path}")
        print("\nLevel 4 now requires task assignments. You have two options:")
        print("  1. Run orchestrator with STARTING_LEVEL=0 first to create draw status files and task assignments")
        print("  2. Manually create level_4_task_assignments.csv with columns: task_id, basin, draw")
        print("\nFor a simple 'run all draws' setup, you can create uniform task assignments:")
        print("  - Task 1: all basins, draws 0-24")
        print("  - Task 2: all basins, draws 25-49")
        print("  - etc.")
        sys.exit(1)
    
    print(f"\nUsing task assignments from {level_4_task_assignments_path}")
    
    # Read task assignments CSV to determine resources per task
    if (IS_ERA5 or _args.output_root) and level4_assignments_df is not None:
        df_assignments = level4_assignments_df
    else:
        df_assignments = pd.read_csv(level_4_task_assignments_path, keep_default_na=False)
    total_tasks = df_assignments['task_id'].nunique()
    print(f"Total task IDs in assignments: {total_tasks}")
    
    # Only the periods in this run (the ERA5 list covers every period)
    run_periods = {(t['model'], t['variant'], t['scenario'], t['time_period']) for t in tasks_to_run}
    n_level4_created = 0

    # Create one Jobmon task per task_id with appropriate resources
    for task_id in range(1, total_tasks + 1):
        # Get the rows for this task
        task_rows = df_assignments[df_assignments['task_id'] == task_id]
        
        if task_rows.empty:
            print(f"Warning: No assignments found for task_id {task_id}, skipping")
            continue
        
        # Extract combination details (should be same for all rows in this task)
        model = task_rows['model'].iloc[0]
        variant = task_rows['variant'].iloc[0]
        scenario = task_rows['scenario'].iloc[0]
        time_period = task_rows['time_period'].iloc[0]
        basin = task_rows['basin'].iloc[0]
        num_draws = len(task_rows)  # Number of draws in this task
        if IS_ERA5 and (model, variant, scenario, time_period) not in run_periods:
            continue
        n_level4_created += 1
        
        # Calculate resources based on actual combination
        # resources = get_level4_resources(
        #     model=model,
        #     variant=variant,
        #     scenario=scenario,
        #     time_period=time_period,
        #     basin=basin,
        #     draws_per_batch=num_draws,
        #     verbose=False
        # )

        resources = {
            'memory': hard_coded_level_4_memory,  # Override with hard-coded memory
            'cores': rfc.tc_risk_n_procs + 1,
            'runtime': '2h',
        }
        if IS_ERA5:
            # Test at 1.0 deg: ~50 s per draw, <2 GB for 2 draws (pilot: 4.3 GB for 20 draws)
            resources.update(ERA5_RESOURCES[variant]['l4'])

        basin_task = basin_run_template.create_task(
            compute_resources={
                "memory": resources['memory'], 
                "cores": resources["cores"],
                "runtime": resources["runtime"],
                "queue": queue,
                "project": project,
            },
            data_source=DATA_SOURCE,
            task_id=str(task_id),
            total_memory=ERA5_RESOURCES[variant]['l4']['memory'] if IS_ERA5 else hard_coded_level_4_dask_memory,
        )
        all_tasks.append(basin_task)
        
        # Dependencies: basin task depends on its specific Level 3 task
        if ADD_DEPENDENCIES:
            if level0_task_assignment_task is not None:
                # Depend on task assignment creation (transitively depends on all draw status files)
                dependencies.append((basin_task, level0_task_assignment_task))
            
            elif STARTING_LEVEL <= 3:
                # Depend ONLY on the specific Level 3 task for this combination
                mvst_key = (model, variant, scenario, time_period)
                if mvst_key in level3_tasks_dict:
                    dependencies.append((basin_task, level3_tasks_dict[mvst_key]))
                elif mvst_key in folder_tasks_dict:
                    # No Level 3 here (--skip_env_done): wait for this period's folders
                    dependencies.append((basin_task, folder_tasks_dict[mvst_key]))
    
    print(f"Created {n_level4_created} task-based Level 4 tasks (of {total_tasks} in the task list)")

print(f"\nTotal tasks created: {len(all_tasks)}")
print(f"Total dependencies: {len(dependencies)}")
print(f"Levels executed: {STARTING_LEVEL} through {ENDING_LEVEL}")

# --- ADD TASKS AND BIND DEPENDENCIES ---
workflow.add_tasks(all_tasks)

if dependencies:
    print(f"Adding {len(dependencies)} dependencies using add_upstream...")
    for child_task, parent_task in dependencies:
        child_task.add_upstream(parent_task)
    print("Dependencies successfully added.")
else:
    print("No dependencies to add (independent execution).")


# ============================================================================
# DRY RUN: PRINT TASKS WITHOUT SUBMITTING
# ============================================================================
if DRY_RUN:
    print("\n" + "=" * 80)
    print("DRY RUN: Tasks that would be executed")
    print("=" * 80)
    
    print(f"\nTotal Jobmon tasks to create: {len(all_tasks)}")
    print(f"Total dependencies: {len(dependencies)}")
    print(f"Levels: {STARTING_LEVEL} through {ENDING_LEVEL}")
    
    # Show Level 4 task assignment summary if executing Level 4
    if ENDING_LEVEL >= 4:
        level_4_task_assignments_path = rfc.CLIMADA_INPUT_PATH / DATA_SOURCE / "level_4_task_assignments.csv"
        if level_4_task_assignments_path.exists():
            df_assignments = pd.read_csv(level_4_task_assignments_path, keep_default_na=False)
            total_task_ids = df_assignments['task_id'].nunique()
            total_draws = len(df_assignments)
            basins = df_assignments['basin'].unique()
            
            print(f"\nLevel 4 task assignments:")
            print(f"  Task IDs: {total_task_ids}")
            print(f"  Total draws: {total_draws}")
            print(f"  Basins: {', '.join(sorted(basins))}")
            
            # Show first few task assignments
            print(f"\n  First 5 task assignments:")
            for task_id in sorted(df_assignments['task_id'].unique())[:5]:
                task_df = df_assignments[df_assignments['task_id'] == task_id]
                basins_list = task_df['basin'].unique()
                draws_list = sorted(task_df['draw'].unique())
                print(f"    Task {task_id}: {len(draws_list)} draws across {len(basins_list)} basins (draws {draws_list[0]}-{draws_list[-1]})")

    print("\n" + "=" * 80)
    print("To actually run the workflow, comment out or remove the sys.exit() below")
    print("=" * 80)

    # Comment out the line below to proceed with submission
    sys.exit(0)

# ============================================================================
# SUBMISSION
# ============================================================================
else:
    print("\n" + "=" * 80)
    print("STEP 8: Binding and running workflow")
    print("=" * 80)

    try:
        workflow.bind()
        print("Workflow successfully bound.")
        print(f"Running workflow with ID {workflow.workflow_id}.")
        print("For full information see the Jobmon GUI:")
        print(f"https://jobmon-gui.ihme.washington.edu/#/workflow/{workflow.workflow_id}")
    except Exception as e:
        print(f"Workflow binding failed: {e}")
        sys.exit(1)

    try:
        status = workflow.run(seconds_until_timeout=172800)
        print(f"Workflow {workflow.workflow_id} completed with status {status}.")
    except Exception as e:
        print(f"Workflow submission failed: {e}")
        sys.exit(1)