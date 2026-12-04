"""
Configuration utilities for TC-risk vendored code.

NO NAMELIST IMPORTS! All configuration via JSON/dict.
"""
import json
from pathlib import Path


def load_default_config():
    """Load default configuration from JSON file."""
    config_path = Path(__file__).parent / 'default_config.json'
    with open(config_path, 'r') as f:
        return json.load(f)


def apply_param_package(config, name):
    """Overlay a named parameter package (param_packages/<name>.json) on a config dict, in place.
    Dict-valued settings that exist in the config (atm_bl_depth) are merged per basin; other keys are set. Packages:
      v3  (adopted 4 Dec 2026) the paper's fitted values plus four per-basin settings the paper did not fit: land effect
          on PI (land_pi_by_basin), drift (beta_drift_by_basin), random-wind scale (rw_scale_by_basin) and boundary-layer
          depth (atm_bl_depth). Without a package, tc_risk runs as published."""
    path = Path(__file__).parent / 'param_packages' / f'{name}.json'
    with open(path, 'r') as f:
        pkg = json.load(f)
    for key, val in pkg.items():
        if key == 'description':
            continue
        if isinstance(val, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **val}
        else:
            config[key] = val
    return config


def create_tc_risk_config(
    model: str,
    variant: str,
    scenario: str,
    time_period: str,
    basin: str,
    base_directory: str,
    output_directory: str,
    n_procs: int = 10,
    dataset_type: str = "CMIP6",
    param_package: str = None
):
    """
    Create a TC-risk configuration dictionary for a specific job.
    
    Args:
        model: Climate model name (e.g., 'CMCC-ESM2')
        variant: Variant label (e.g., 'r1i1p1f1')
        scenario: Scenario name (e.g., 'historical', 'ssp245')
        time_period: Time period string (e.g., '1986-2014')
        basin: Basin code (e.g., 'GL', 'NA')
        base_directory: Path to input climate data
        output_directory: Path to output directory
        n_procs: Number of processes for parallelization
        dataset_type: 'CMIP6' or 'ERA5'
        param_package: name of a parameter package to apply (e.g. 'v3'); None = tc_risk as published
    
    Returns:
        dict: Complete configuration dictionary ready to pass to vendored functions
    """
    # Load defaults
    config = load_default_config()
    
    # Parse time period
    start_year, end_year = map(int, time_period.split('-'))
    
    # Create experiment prefix
    exp_prefix = f"{model}_{scenario}_{variant}"
    
    # Update configuration
    config.update({
        'base_directory': base_directory,
        'output_directory': output_directory,
        'exp_prefix': exp_prefix,
        'exp_name': basin,
        'start_year': start_year,
        'start_month': 1,
        'end_year': end_year,
        'end_month': 12,
        'n_procs': n_procs,
        'dataset_type': dataset_type,
        'basin': basin,
        'model': model,
        'variant': variant,
        'scenario': scenario,
        'time_period': time_period,
    })
    if param_package:
        apply_param_package(config, param_package)
    
    return config


def save_config(config_dict, output_path):
    """Save configuration dictionary to JSON file (for debugging/logging)."""
    with open(output_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
