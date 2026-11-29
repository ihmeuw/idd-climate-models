from pathlib import Path

MODEL_ROOT = "/mnt/team/rapidresponse/pub/tropical-storms"

REPO_ROOT = Path("/mnt/share/homes/bcreiner/repos")

TC_RISK_REPO_ROOT_DIR = REPO_ROOT / "tropical_cyclone_risk"

SCRIPT_ROOT = Path(MODEL_ROOT) / "src" / "idd_climate_models"

DATA_PATH = Path(MODEL_ROOT) / "data"
RAW_DATA_PATH = DATA_PATH / "raw"
PROCESSED_DATA_PATH = DATA_PATH / "processed"
TC_RISK_PATH = Path(MODEL_ROOT) / 'tc_risk'
TC_RISK_INPUT_PATH = TC_RISK_PATH / 'input'
TC_RISK_OUTPUT_PATH = TC_RISK_PATH / 'output'
CLIMADA_PATH = Path(MODEL_ROOT) / "climada"
CLIMADA_INPUT_PATH = CLIMADA_PATH / "input"
CLIMADA_OUTPUT_PATH = CLIMADA_PATH / "output"
TIME_BINS_DF_PATH = Path(MODEL_ROOT) / 'tempestextremes/outputs/cmip6/bayespoisson_time_bins.csv'
TIME_BINS_WIDE_DF_PATH = Path(MODEL_ROOT) / 'tempestextremes/outputs/cmip6/bayespoisson_time_bins_wide.csv'
# ERA5 storm counts: constant per basin from official IBTrACS (made by 00_create_era5_storm_counts.py)
STORM_COUNTS_PATH = Path(MODEL_ROOT) / 'storm_counts'
ERA5_TIME_BINS_DF_PATH = STORM_COUNTS_PATH / 'era5' / 'era5_time_bins_max_bin_5.csv'
ERA5_TIME_BINS_WIDE_DF_PATH = STORM_COUNTS_PATH / 'era5' / 'era5_time_bins_wide_max_bin_5.csv'
# How tc_risk reads ERA5: 'native' = tc_risk's own ERA5 mode (dataset_type 'ERA5', ERA5 names and grid);
# 'converted' = ERA5 converted to CMIP6 conventions in 02_process_variable.py and run in GCM mode.
ERA5_INPUT_MODE = 'native'

repo_name = "idd-climate-models"
package_name = "idd_climate_models"

# ============================================================================
# FOLDER STRUCTURE DEFINITIONS
# ============================================================================
FOLDER_STRUCTURE = {
    'data': {
        'raw': {
            'base': RAW_DATA_PATH,
            'structure': ['model', 'variant', 'scenario', 'variable', 'grid', 'frequency']
        },
        'processed': {
            'base': PROCESSED_DATA_PATH,
            'structure': ['model', 'variant', 'scenario', 'variable', 'grid', 'frequency']
        }
    },
    'tc_risk': {
        'input': {
            'base': TC_RISK_INPUT_PATH,
            'structure': ['model', 'variant', 'scenario', 'time_period']
        },
        'output': {
            'base': TC_RISK_OUTPUT_PATH,
            'structure': ['model', 'variant', 'scenario', 'time_period', 'basin']
        }
    },
    'climada': {
        'input': {
            'base': CLIMADA_INPUT_PATH,
            'structure': ['model', 'variant', 'scenario', 'time_period', 'basin']
        },
        'output': {
            'base': CLIMADA_OUTPUT_PATH,
            'structure': ['model', 'variant', 'scenario', 'time_period']
        }
    }
}


# Where validation_functions writes its logs (validation_log.json, missing_variables.csv): None = next to the data
# under MODEL_ROOT (the original behaviour); set_output_root moves them to <root>/validation_logs
VALIDATION_LOG_ROOT = None


def set_output_root(root):
    """Write tc_risk inputs/outputs and CLIMADA inputs/outputs under `root` instead of MODEL_ROOT
    (root/tc_risk/{input,output}, root/climada/{input,output}). Raw data, storm counts and other
    reference files are still read from MODEL_ROOT, but validation logs go to root/validation_logs.
    Updates FOLDER_STRUCTURE in place, so every module that holds it sees the new paths."""
    global TC_RISK_PATH, TC_RISK_INPUT_PATH, TC_RISK_OUTPUT_PATH
    global CLIMADA_PATH, CLIMADA_INPUT_PATH, CLIMADA_OUTPUT_PATH, VALIDATION_LOG_ROOT
    root = Path(root)
    VALIDATION_LOG_ROOT = root / 'validation_logs'
    TC_RISK_PATH = root / 'tc_risk'
    TC_RISK_INPUT_PATH = TC_RISK_PATH / 'input'
    TC_RISK_OUTPUT_PATH = TC_RISK_PATH / 'output'
    CLIMADA_PATH = root / 'climada'
    CLIMADA_INPUT_PATH = CLIMADA_PATH / 'input'
    CLIMADA_OUTPUT_PATH = CLIMADA_PATH / 'output'
    FOLDER_STRUCTURE['tc_risk']['input']['base'] = TC_RISK_INPUT_PATH
    FOLDER_STRUCTURE['tc_risk']['output']['base'] = TC_RISK_OUTPUT_PATH
    FOLDER_STRUCTURE['climada']['input']['base'] = CLIMADA_INPUT_PATH
    FOLDER_STRUCTURE['climada']['output']['base'] = CLIMADA_OUTPUT_PATH


def set_era5_time_bins(long_path):
    """Use another ERA5 storm count table (long format); its wide version is the same name with
    '_time_bins' -> '_time_bins_wide' (e.g. the all-agency IBTrACS one-year table)."""
    global ERA5_TIME_BINS_DF_PATH, ERA5_TIME_BINS_WIDE_DF_PATH
    ERA5_TIME_BINS_DF_PATH = Path(long_path)
    ERA5_TIME_BINS_WIDE_DF_PATH = Path(long_path).with_name(Path(long_path).name.replace('_time_bins', '_time_bins_wide'))


def set_cmip6_time_bins(folder):
    """Use the CMIP6 time bins in another folder (as written by 00_create_cmip6_time_bins.py: bayespoisson_time_bins.csv,
    _wide.csv and the _max_bin_5 files next to them) instead of tempestextremes/outputs/cmip6."""
    global TIME_BINS_DF_PATH, TIME_BINS_WIDE_DF_PATH
    TIME_BINS_DF_PATH = Path(folder) / 'bayespoisson_time_bins.csv'
    TIME_BINS_WIDE_DF_PATH = Path(folder) / 'bayespoisson_time_bins_wide.csv'


# ============================================================================
# CONSTANTS
# ============================================================================
NUM_DRAWS = 100

# The orchestrator passes its --output_root, --era5_time_bins, --cmip6_time_bins and --num_draws to every task through
# these environment variables
OUTPUT_ROOT_ENV = 'IDD_CLIMATE_OUTPUT_ROOT'
ERA5_TIME_BINS_ENV = 'IDD_ERA5_TIME_BINS'
CMIP6_TIME_BINS_ENV = 'IDD_CMIP6_TIME_BINS'
NUM_DRAWS_ENV = 'IDD_NUM_DRAWS'
import os as _os
import shutil as _shutil

# CDO for Level 2 (02_process_variable.py, climate_file_functions.regrid_with_cdo): IDD_CDO if set, else `cdo` on PATH,
# else the CDO in bcreiner's idd-tcrisk env (used read-only; the env v3's Level 2 ran in). Our worker envs have no CDO.
CDO_ENV = 'IDD_CDO'
_CDO_FALLBACK = '/ihme/homes/bcreiner/miniconda/envs/idd-tcrisk/bin/cdo'
CDO = _os.environ.get(CDO_ENV) or _shutil.which('cdo') or _CDO_FALLBACK

if _os.environ.get(OUTPUT_ROOT_ENV):
    set_output_root(_os.environ[OUTPUT_ROOT_ENV])
if _os.environ.get(ERA5_TIME_BINS_ENV):
    set_era5_time_bins(_os.environ[ERA5_TIME_BINS_ENV])
if _os.environ.get(CMIP6_TIME_BINS_ENV):
    set_cmip6_time_bins(_os.environ[CMIP6_TIME_BINS_ENV])
if _os.environ.get(NUM_DRAWS_ENV):
    NUM_DRAWS = int(_os.environ[NUM_DRAWS_ENV])


SCENARIOS = ["historical", "ssp126", "ssp245", "ssp585"]
VARIABLES = {
    "cmip6": ["ua", "va", "tos", "psl", "hus", "ta"],
    # ERA5 uses the same task names (02_process_variable.ERA5_VARIABLES maps them to sst, sp, t, q, u, v)
    "era5": ["ua", "va", "tos", "psl", "hus", "ta"],
}
# ERA5 run settings (raw: RAW_DATA_PATH/era5/model/variant/historical/<era5 var>/degree_<grid>/<freq>/)
ERA5_MODEL = "ERA5"
ERA5_VARIANT_GRIDS = {"deg1p0": "1.0", "deg0p25": "0.25"}   # variant -> raw grid folder (degree_<grid>)
ERA5_RUN_VARIANTS = ["deg1p0"]                              # resolutions in the run (pilot chose 1.0 deg)
ERA5_FREQUENCIES = {"tos": "Omon", "psl": "Amon", "ta": "Amon", "hus": "Amon", "ua": "day", "va": "day"}
# Task variable -> (ERA5 variable, ERA5 raw frequency folder)
ERA5_RAW_VARIABLES = {
    "tos": ("sst", "monthly"),
    "psl": ("sp", "monthly"),   # surface pressure; tc_risk's ERA5 'mslp' key is sp
    "ta": ("t", "monthly"),
    "hus": ("q", "monthly"),
    "ua": ("u", "daily"),       # 00 and 12 UTC
    "va": ("v", "daily"),
}
START_YEAR = {
    "historical": 1970,
    "ssp126": 2015,
    "ssp245": 2015,
    "ssp585": 2015
}
END_YEAR = {
    "historical": 2014,
    "ssp126": 2100,
    "ssp245": 2100,
    "ssp585": 2100
}


tc_risk_file_type = 'netcdf'
tc_risk_n_procs = 4
tc_time_steps_per_day = 4
tc_risk_total_track_time_days = 30
tc_risk_tracks_per_basin = {'EP': 17,
                'NA': 15,
                'NI': 6,
                'SI': 11,
                'AU': 11,
                'SP': 7,
                'WP': 26,
                'GL': 1}

threshold_dict = {
    'any': {
        'wind_speed': 0,
        'name': 'Any wind speed (≥0 m/s)'
    },
    'tropical_storm': {
        'wind_speed': 17,
        'name': 'Tropical Storm or worse (≥17 m/s)'
    },
    'hurricane_minor': {
        'wind_speed': 33,
        'name': 'Hurricane or worse (≥33 m/s)'
    },
    'hurricane_major': {
        'wind_speed': 58,
        'name': 'Major Hurricane (≥58 m/s)'
    }
}

storm_intensity_dict = {
    "tropical_depression": {"low": 0, "high": 18, "color": '#E0E0E0'},      # Light gray (≤17 m/s)
    "tropical_storm":      {"low": 18, "high": 33, "color": '#4ECDC4'},     # Teal (18-32 m/s)
    "category_1":          {"low": 33, "high": 43, "color": '#FFE66D'},     # Light yellow (33-42 m/s)
    "category_2":          {"low": 43, "high": 50, "color": '#FF9F1C'},     # Orange (43-49 m/s)
    "category_3":          {"low": 50, "high": 58, "color": '#FF6B35'},     # Dark orange (50-58 m/s)
    "category_4":          {"low": 58, "high": 70, "color": '#E53935'},     # Bright red (58-70 m/s)
    "category_5":          {"low": 70, "high": float("inf"), "color": '#4A0000'},  # Very dark red (≥70 m/s)
}
def classify_storm(wind_speed_ms: float) -> str | None:
    for category, info in storm_intensity_dict.items():
        if info['low'] < wind_speed_ms <= info['high']:
            return category
    return None

basin_dict = {
    'EP': {
        'name': 'Eastern Pacific',
        'most_detailed': True,
        'basin_bounds': ["180E", "0N", "290E", "60N"],
    },
    'NA': {
        'name': 'North Atlantic',
        'most_detailed': True,
        'basin_bounds': ["260E", "0N", "360E", "60N"],
    },
    'NI': {
        'name': 'North Indian',
        'most_detailed': True,
        'basin_bounds': ["30E", "0N", "100E", "50N"],
    },
    'SI': {
        'name': 'South Indian',
        'most_detailed': True,
        'basin_bounds': ["20E", "45S", "100E", "0S"],
    },
    'AU': {
        'name': 'Australia',
        'most_detailed': True,
        'basin_bounds': ["100E", "45S", "180E", "0S"],
    },
    'SP': {
        'name': 'South Pacific',
        'most_detailed': True,
        'basin_bounds': ["180E", "45S", "250E", "0S"],
    },
    'WP': {
        'name': 'Western Pacific',
        'most_detailed': True,
        'basin_bounds': ["100E", "0N", "180E", "60N"],
    },
    'GL': {
        'name': 'Global',
        'most_detailed': False,
        'basin_bounds': ["0E", "90S", "360E", "90N"]
    }
}

ssp_scenario_map = {
    "ssp126": {
        "name": "RCP2.6",
        "rcp_scenario": 2.6,
        "color": "#046C9A",
        "dhs_scenario": 66,
        "dhs_vbd_scenario": 75
    },
    "ssp245": {
        "name": "RCP4.5",
        "rcp_scenario": 4.5,
        "color": "#E58601",
        "dhs_scenario": 0,
        "dhs_vbd_scenario": 0
    },
    "ssp585": {
        "name": "RCP8.5",
        "rcp_scenario": 8.5,
        "color": "#A42820",
        "dhs_scenario": 54,
        "dhs_vbd_scenario": 76
    },
    "historical": { 
        "name": "Historical", 
        "color": "#000000"
    }
}

# ============================================================================
# VALIDATION RULES CONFIGURATION
# ============================================================================

# Define which variables need which frequency types
VARIABLE_FREQUENCY_REQUIREMENTS = {
    'tos': 'mon',   # sea-surface temperature (monthly)
    'psl': 'mon',   # mean sea-level pressure (monthly)
    'ta': 'mon',    # temperature (monthly)
    'hus': 'mon',   # specific humidity (monthly)
    'ua': 'day',    # zonal wind (daily)
    'va': 'day'     # meridional wind (daily)
}

VARIABLES_TO_VALIDATE = list(VARIABLE_FREQUENCY_REQUIREMENTS.keys())

# Dynamically build date_ranges for DATA_RULES
def build_data_date_ranges():
    ranges = {}
    for scenario in SCENARIOS:
        start = START_YEAR[scenario]
        end = END_YEAR[scenario]
        ranges[scenario] = {
            'monthly': (start * 100 + 1, end * 100 + 12),      # YYYYMM format
            'daily': (start * 10000 + 101, end * 10000 + 1231) # YYYYMMDD format
        }
    return ranges

# Dynamically build date_ranges for TC_RISK_RULES
def build_tc_risk_date_ranges():
    return {scenario: (START_YEAR[scenario], END_YEAR[scenario]) for scenario in SCENARIOS}

GRID_PRIORITY_ORDER = ['gn', 'gr', 'gr1', 'gr2']



BASE_RULES = {
    'model': {'child_name': 'variant', 'required_children': None, 'exact_count': None},
    'variant': {'child_name': 'scenario', 'required_children': SCENARIOS, 'exact_count': None},
}

DATA_RULES = {
    **BASE_RULES,
    'scenario': {
        'child_name': 'variable', 
        'required_children': VARIABLES_TO_VALIDATE,
        'exact_count': None
    },
    'variable': {
        'child_name': 'grid', 
        'required_children': None, 
        'exact_count': None,  # Allow multiple grids
        'select_priority_grid': True,  # Automatically select highest priority grid
        'validator': lambda name: name in GRID_PRIORITY_ORDER  # Still validate grid names
    },
    'grid': {
        'child_name': 'frequency', 
        'required_children': None, 
        'exact_count': None,  # Allow multiple frequencies
        'validator': lambda name, context: validate_frequency_for_variable(name, context.get('variable')),
        'filter_by_validator': True,  # NEW: Only validate frequencies that pass the validator
    },
    'frequency': {
        'child_name': None,
        'date_ranges': build_data_date_ranges(),
        'handler': 'frequency_file_validator'
    }
}

def validate_frequency_for_variable(frequency_name, variable_name):
    """
    Check if the frequency matches what's required for the variable.
    
    Args:
        frequency_name: The frequency folder name (e.g., 'day', 'Amon')
        variable_name: The variable name (e.g., 'ua', 'tos')
        
    Returns:
        bool: True if frequency is valid for this variable
    """
    required = VARIABLE_FREQUENCY_REQUIREMENTS.get(variable_name)
    if required is None:
        return False
    return required in frequency_name.lower()

def build_tc_risk_rules(io_data_type):
    base = {
        **BASE_RULES,
        'scenario': {'child_name': 'time_period', 'required_children': None, 'exact_count': None},
        'basin': {'child_name': None, 'required_children': None, 'exact_count': None, 'handler': 'basin_level_validator'}
    }
    if io_data_type == "output":
        time_period_rule = {
            'child_name': 'basin',
            'date_ranges': build_tc_risk_date_ranges(),
            'required_children': list(basin_dict.keys())
        }
    else:
        time_period_rule = {
            'child_name': None,
            'date_ranges': build_tc_risk_date_ranges(),
            'required_children': None,
            'handler': 'time_period_file_validator'
        }
    base['time_period'] = time_period_rule
    return base

# TC_RISK_RULES = {
#     **BASE_RULES,
#     'scenario': {'child_name': 'time_period', 'required_children': None, 'exact_count': None},
#     'time_period': {
#         'child_name': None,
#         'date_ranges': build_tc_risk_date_ranges(),
#         'exact_count': None,
#         'handler': 'time_period_file_validator'
#     },
#     'basin': {'child_name': None, 'required_children': list(basin_dict.keys()), 'exact_count': None}
# }

# VALIDATION_RULES = {
#     'data': DATA_RULES,
#     'tc_risk': TC_RISK_RULES
# }

def select_priority_grid(available_grids):
    """
    Select the highest priority grid from available grids.
    Returns the grid name if found, None otherwise.
    """
    for priority_grid in GRID_PRIORITY_ORDER:
        if priority_grid in available_grids:
            return priority_grid
    return None

def get_time_periods(scenario_name, bin_size_years):
    TC_RISK_RULES = build_tc_risk_rules('output')
    date_ranges = TC_RISK_RULES['time_period']['date_ranges']
    if scenario_name not in date_ranges:
        print(f"Warning: No date range found for scenario '{scenario_name}'")
        return []
    start_year, end_year = date_ranges[scenario_name]
    return [(y, min(y + bin_size_years - 1, end_year)) for y in range(start_year, end_year + 1, bin_size_years)]