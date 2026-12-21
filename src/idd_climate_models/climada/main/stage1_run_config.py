"""
Stage 1 run options shared by 01_climada_intensity_main.py and its launcher,
plus the stage 1 completeness check used by downstream launchers.

The run config records the processing choices that change stage 1 results. It
is written with every draw's outputs and compared on resume, so one output root
never mixes results computed under different choices.

Kept free of heavy imports so launchers can use it without CLIMADA.
"""

import argparse
from pathlib import Path

import source_config as src  # CLIMADA_SOURCE: cmip6 (default) or era5

DEFAULT_SAVE_ROOT = src.out("stage1")

# m/s -> knots, same factor add_tc_params uses before estimating pressure.
MS_TO_KN = 1.943844

# CLIMADA wind field model (TropCyclone.from_tracks model=...). ER11 (Emanuel and Rotunno 2011) from 2026-12-20: the
# wind profile comes from max wind and radius of max wind (CLIMADA's IBTrACS fit to central pressure, as tc_risk tracks
# carry no radius). Stage 1 results written before then used CLIMADA's default, H08 (Holland 2008, pressure-driven).
# ER11's max wind is tc_risk's axisymmetric wind (v_trks), not its max wind (vmax_trks): vmax_trks already includes
# the storm's forward motion (tc_wind.axi_to_max_wind) and CLIMADA adds forward motion to the ER11 profile again.
WINDFIELD_MODEL = "ER11"
WINDFIELD_DESCRIPTIONS = {
    "H08": "H08 (climada TropCyclone.from_tracks)",
    "ER11": "ER11 (climada TropCyclone.from_tracks) on tc_risk's axisymmetric wind v_trks",
}


def build_run_config(
    reestimate_central_pressure: bool, convert_wind_to_knots: bool, windfield_model: str = WINDFIELD_MODEL
) -> dict:
    return {
        "windfield_model": WINDFIELD_DESCRIPTIONS[windfield_model],
        "central_pressure_source": (
            "climada_fit: climada.hazard.tc_tracks._estimate_pressure"
            "(lat, lon in -180..180, v_max in kn)"
            if reestimate_central_pressure
            else "input_file (ensemble estimate)"
        ),
        "max_sustained_wind_to_climada": (
            "kn (converted from m/s)"
            if convert_wind_to_knots
            else "m/s labelled kn (as stored in input file)"
        ),
    }


# Results written before run configs were recorded used the default choices and the H08 wind field. Configs recorded
# before 2026-12-20 have no windfield_model entry (H08), so they never match a new ER11 run and are not resumed.
LEGACY_RUN_CONFIG = build_run_config(False, False, windfield_model="H08")


def check_run_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """
    ER11 builds each wind profile from the track's max wind, which the input
    files hold in m/s under a "kn" label (tc_risk_functions.py). Without
    --convert_wind_to_knots CLIMADA would read 50 m/s as 50 kn (26 m/s) and every
    storm would come out at about half its wind. (H08 recomputes max wind from
    pressure, so the label did not matter before.)
    """
    if WINDFIELD_MODEL == "ER11" and not args.convert_wind_to_knots:
        parser.error(
            "the ER11 wind field uses the tracks' max wind, stored in m/s under a 'kn' label: "
            "pass --convert_wind_to_knots"
        )
    if WINDFIELD_MODEL == "ER11" and src.TC_RISK_OUTPUT_ROOT is None and not src.AXISYMMETRIC_WIND_IN_INPUT:
        parser.error(
            "the ER11 wind field uses tc_risk's axisymmetric wind from tc_risk's own track files, and this source's "
            "CLIMADA inputs (ERA5: 5-year files from yearly tc_risk runs) do not match them file for file; "
            "ERA5_VARIANT=deg0p25_v4_ts3_fix carries the wind in its inputs"
        )


def log_dir_for(save_root: Path) -> Path:
    """Logs and markers live beside the outputs: stage1_v3 -> stage1_v3_log."""
    return save_root.parent / f"{save_root.name}_log"


def completed_stage1_draws(save_root: Path = DEFAULT_SAVE_ROOT) -> set[tuple]:
    """
    (source_id, variant_label, experiment_id, batch_year, basin, draw) for
    every stage 1 draw with a completion marker under <save_root>_log.
    """
    marker_root = log_dir_for(save_root) / "draw_completion_markers"
    completed: set[tuple] = set()
    if not marker_root.exists():
        return completed
    for marker in marker_root.rglob("draw_*.json"):
        parts = marker.relative_to(marker_root).parts
        # expected: (source_id, variant_label, experiment_id, batch_year, basin, "draw_NNNN.json")
        if len(parts) != 6:
            continue
        try:
            draw = int(parts[5].removeprefix("draw_").removesuffix(".json"))
        except ValueError:
            continue
        completed.add((*parts[:5], draw))
    return completed


def require_stage1_complete(required: set[tuple], save_root: Path = DEFAULT_SAVE_ROOT) -> None:
    """
    Exit non-zero unless every required (source_id, variant_label,
    experiment_id, batch_year, basin, draw) has a stage 1 completion marker.

    Downstream stages read a missing stage 1 store as "no landfalling storms",
    so running them before stage 1 finishes writes zero or partial results
    that are then treated as complete and never recomputed.
    """
    if not required:
        return
    print(f"Checking stage 1 completion markers under {log_dir_for(save_root)} ...")
    missing = sorted(required - completed_stage1_draws(save_root))
    if missing:
        print(
            f"❌ Stage 1 is incomplete: {len(missing):,} of {len(required):,} required draws "
            f"have no completion marker, e.g. {missing[:3]}.\n"
            f"   Finish stage 1 first (its launcher should report 0 batches to submit)."
        )
        raise SystemExit(1)
    print(f"✅ Stage 1 complete for all {len(required):,} required draws.")


def add_run_option_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output_path", type=Path, default=DEFAULT_SAVE_ROOT,
        help="Root for stage 1 results; logs go to <output_path>_log",
    )
    parser.add_argument(
        "--reestimate_central_pressure", action="store_true",
        help="Replace central_pressure with CLIMADA's statistical fit (non-ensemble)",
    )
    parser.add_argument(
        "--convert_wind_to_knots", action="store_true",
        help="Convert max_sustained_wind (stored in m/s, labelled kn) to knots before CLIMADA",
    )
    parser.add_argument(
        "--overwrite_okay", action="store_true",
        help="Replace existing results written with a different run config",
    )
