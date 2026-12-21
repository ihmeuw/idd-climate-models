"""
Combine one-year ERA5 CLIMADA input track files into 5-year files (the period layout CLIMADA reads).

The ERA5 run with yearly counts (all-agency IBTrACS) uses one-year periods so each year gets its own storm
count. CLIMADA's inputs and task lists are organised by 5-year periods (1950-1954 ... 2020-2024, 2025), so
for every period x basin x draw this stacks the draw's one-year files along n_trk:

  <run_root>/climada/input/era5/ERA5/<variant>/historical/<YYYY-YYYY>/<basin>/tracks_<basin>_..._<YYYY>01_<YYYY>12[_eN].nc
  -> <out_root>/era5/ERA5/<variant>/historical/<Y0-Y1>/<basin>/tracks_<basin>_..._<Y0>01_<Y1>12[_eN].nc

  - storms keep their own year (tc_years) and month; n_trk is renumbered 0..N-1
  - years with no file are basin-years with 0 storms in the count table (no tracks to add); a period with
    no storms at all in a basin gets no file
  - a draw is combined only when every one-year file it needs exists, and the storms per year must equal
    the count table (otherwise the draw is reported and skipped)
  - written as .tmp then renamed; existing outputs are kept, so the script can be rerun to fill gaps
  - --fractional (runs with fractional storm counts, IDD_FRACTIONAL_TRACKS=1): each draw's expected storms per year
    come from the table's {basin}_mean through tc_risk's own placement rule (compute.fractional_tracks; one-year
    periods, so year index 0), instead of the same {basin}_int for every draw
  - --axisymmetric_wind (needed for CLIMADA's ER11 wind field): each storm also carries tc_risk's axisymmetric wind
    v_trks (m/s, no forward motion) as "axisymmetric_wind", read from tc_risk's own track file of the same name under
    <run_root>/tc_risk/output/era5. The one-year input file keeps tc_risk's storm index (n_trk), and its max wind must
    equal tc_risk's vmax_trks for those storms, else the files do not match. Stage 1 then feeds ER11 that wind.
Also writes <out_root>/era5/level_4_task_assignments.csv (5-year periods, 10 draws per task) for CLIMADA.

Run: python 07_combine_era5_yearly_to_5yr.py --run_root <ERA5 run output root> [--workers 8]
     [--counts <wide one-year table>] [--fractional] [--axisymmetric_wind]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from idd_climate_models.tc_risk_vendored.util.compute import fractional_tracks  # noqa: E402

MODEL, SCENARIO = "ERA5", "historical"
BASINS = ["AU", "EP", "NA", "NI", "SI", "SP", "WP"]
FIRST_YEAR, LAST_YEAR, PERIOD_YEARS = 1950, 2025, 5
NUM_DRAWS, DRAWS_PER_TASK = 100, 10
COUNTS = Path("/mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5/era5_ibtracs_all_agency_time_bins_wide_1yr.csv")


def periods():
    return [(y, min(y + PERIOD_YEARS - 1, LAST_YEAR)) for y in range(FIRST_YEAR, LAST_YEAR + 1, PERIOD_YEARS)]


def suffix(draw):
    return "" if draw == 0 else f"_e{draw - 1}"


def track_name(basin, variant, y0, y1, draw):
    return f"tracks_{basin}_{MODEL}_{SCENARIO}_{variant}_{y0}01_{y1}12{suffix(draw)}.nc"


def expected_storms(wide, basin, y0, y1, draw, fractional):
    """Storms per year one draw must hold: the table's {basin}_int, or with fractional counts tc_risk's placement of
    {basin}_mean across the NUM_DRAWS draws (one-year tc_risk periods, so year index 0)."""
    if not fractional:
        return {y: int(wide.loc[y, f"{basin}_int"]) for y in range(y0, y1 + 1)}
    return {y: fractional_tracks(float(wide.loc[y, f"{basin}_mean"]), draw, 0, NUM_DRAWS) for y in range(y0, y1 + 1)}


def add_axisymmetric_wind(ds, raw_file):
    """Add tc_risk's axisymmetric wind v_trks for the storms of a one-year CLIMADA input file (see the docstring)."""
    if not raw_file.exists():
        raise FileNotFoundError(f"tc_risk track file not found: {raw_file}")
    with xr.open_dataset(raw_file) as raw:
        idx = ds["n_trk"].values.astype(int)
        if raw.sizes["time"] != ds.sizes["time"] or (idx.size and idx.max() >= raw.sizes["n_trk"]):
            raise ValueError(f"{raw_file} does not match the CLIMADA input file (storms or time steps)")
        vmax = raw["vmax_trks"].values[idx]
        v_axi = raw["v_trks"].values[idx]
    if not np.allclose(vmax, ds["max_sustained_wind"].values, equal_nan=True):
        raise ValueError(f"max wind in {raw_file} differs from the CLIMADA input file: not the same storms")
    out = ds.assign(axisymmetric_wind=(ds["max_sustained_wind"].dims, v_axi))
    out["axisymmetric_wind"].attrs = {"units": "m/s", "description": "tc_risk v_trks: axisymmetric wind, without the "
                                      "storm's forward motion (max_sustained_wind = vmax_trks includes it)"}
    return out


def combine_one(job):
    """Combine one period x basin x draw. Returns (status, message)."""
    in_base, out_base, variant, basin, y0, y1, draw, expected, raw_base = job
    out_dir = out_base / f"{y0}-{y1}" / basin
    out = out_dir / track_name(basin, variant, y0, y1, draw)
    if out.exists():
        return "kept", str(out)
    if sum(expected.values()) == 0:
        return "no_storms", f"{basin} {y0}-{y1} draw {draw}: 0 storms in every year, no file"
    years = [y for y in range(y0, y1 + 1) if expected[y] > 0]
    files = [in_base / f"{y}-{y}" / basin / track_name(basin, variant, y, y, draw) for y in years]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        return "missing", f"{basin} {y0}-{y1} draw {draw}: missing {missing}"
    parts = []
    for f in files:
        with xr.open_dataset(f) as ds:
            ds = ds.load()
        if raw_base is not None:
            try:
                ds = add_axisymmetric_wind(ds, raw_base / f.relative_to(in_base))
            except (FileNotFoundError, ValueError) as e:
                return "wind_mismatch", f"{basin} {y0}-{y1} draw {draw}: {e}"
        parts.append(ds)
    combined = xr.concat(parts, dim="n_trk", data_vars="minimal", coords="minimal", compat="override", join="override")
    combined = combined.assign_coords(n_trk=np.arange(combined.sizes["n_trk"]))
    combined.attrs = parts[0].attrs
    got = pd.Series(combined["tc_years"].values).value_counts().to_dict()
    bad = {y: (got.get(y, 0), expected[y]) for y in range(y0, y1 + 1) if got.get(y, 0) != expected[y]}
    if bad:
        return "count_mismatch", f"{basin} {y0}-{y1} draw {draw}: storms/year (file, table) {bad}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    combined.to_netcdf(tmp)
    os.chmod(tmp, 0o775)
    os.replace(tmp, out)
    return "written", str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", required=True, help="output root of the one-year ERA5 run")
    ap.add_argument("--out_root", default=None, help="default: <run_root>/climada_5yr/input")
    ap.add_argument("--variant", default="deg1p0")
    ap.add_argument("--counts", default=str(COUNTS), help="wide one-year count table")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--first_year", type=int, default=FIRST_YEAR,
                    help="only 5-year periods starting in or after this year (must start a period, e.g. 1970)")
    ap.add_argument("--last_year", type=int, default=LAST_YEAR)
    ap.add_argument("--fractional", action="store_true",
                    help="fractional storm counts: expected storms per draw from {basin}_mean (see the docstring)")
    ap.add_argument("--axisymmetric_wind", action="store_true",
                    help="add tc_risk's axisymmetric wind v_trks to every storm (for CLIMADA's ER11 wind field)")
    args = ap.parse_args()
    run_periods = [(y0, y1) for y0, y1 in periods() if y0 >= args.first_year and y1 <= args.last_year]
    if not run_periods or run_periods[0][0] != args.first_year:
        raise SystemExit(f"--first_year {args.first_year} does not start a 5-year period {periods()[:3]}...")
    run_root = Path(args.run_root)
    out_root = Path(args.out_root) if args.out_root else run_root / "climada_5yr" / "input"
    in_base = run_root / "climada" / "input" / "era5" / MODEL / args.variant / SCENARIO
    out_base = out_root / "era5" / MODEL / args.variant / SCENARIO
    raw_base = (run_root / "tc_risk" / "output" / "era5" / MODEL / args.variant / SCENARIO
                if args.axisymmetric_wind else None)

    wide = pd.read_csv(args.counts, keep_default_na=False)
    wide = wide[wide["variant"] == args.variant].set_index("start_year")
    jobs, assignments, task_id = [], [], 1
    for y0, y1 in run_periods:
        for basin in BASINS:
            per_draw = [expected_storms(wide, basin, y0, y1, d, args.fractional) for d in range(NUM_DRAWS)]
            if all(sum(e.values()) == 0 for e in per_draw):
                print(f"{basin} {y0}-{y1}: 0 storms in every year, no file")
                continue
            for draw in range(NUM_DRAWS):
                jobs.append((in_base, out_base, args.variant, basin, y0, y1, draw, per_draw[draw], raw_base))
            for start in range(0, NUM_DRAWS, DRAWS_PER_TASK):
                for draw in range(start, min(start + DRAWS_PER_TASK, NUM_DRAWS)):
                    assignments.append({"task_id": task_id, "model": MODEL, "variant": args.variant,
                                        "scenario": SCENARIO, "time_period": f"{y0}-{y1}", "basin": basin, "draw": draw})
                task_id += 1
    print(f"{len(jobs)} period x basin x draw files to combine with {args.workers} workers")

    status = {}
    problems = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (st, msg) in enumerate(pool.map(combine_one, jobs, chunksize=20), 1):
            status[st] = status.get(st, 0) + 1
            if st in ("missing", "count_mismatch", "wind_mismatch"):
                problems.append(msg)
            if i % 1000 == 0:
                print(f"  {i}/{len(jobs)} {status}", flush=True)
    print(f"Done: {status}")
    for p in problems[:30]:
        print("  PROBLEM", p)
    if len(problems) > 30:
        print(f"  ... {len(problems) - 30} more problems")

    task_file = out_root / "era5" / "level_4_task_assignments.csv"
    task_df = pd.DataFrame(assignments)
    if task_file.exists() and not pd.read_csv(task_file, keep_default_na=False).equals(task_df):
        print(f"WARNING: {task_file} exists with different content; left as is")
    elif not task_file.exists():
        task_file.parent.mkdir(parents=True, exist_ok=True)
        task_df.to_csv(task_file, index=False)
        print(f"Wrote {task_file} ({task_df['task_id'].nunique()} tasks)")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
