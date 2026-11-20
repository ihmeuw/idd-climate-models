"""
Yearly storm counts for the ERA5 tc_risk runs driven by ERA5's own TempestExtremes counts, one-year periods.

Same idea as the GCM pipeline (TempestExtremes counts from the climate data drive tc_risk), but yearly instead of
BayesPoisson bins, because ERA5 follows the real years: tc_risk makes each year's count of storms per basin.

Two kinds of table:
  unscaled (default)  the TempestExtremes counts as they are, so the run tests what ERA5 alone says about storm
                      activity. Note the GCM pipeline does NOT do this: its counts are scaled to IBTrACS (below).
  --scale             the GCM method (bcreiner's notebooks/detect_time_bins.ipynb, cells 1-2): floor each basin-year
                      at --clip (GL at --gl_clip), then multiply every year by one factor per basin (GL included),
                      factor = sum(IBTrACS counts over the reference years) / sum(floored TE counts over those years).
                      The GCMs use 1965-2014, floor 1, GL floor 7, IBTrACS pooled from the GCM files (--ibtracs gcm_files).
                      All four are set explicitly here (no defaults: scientific choices). In scaled tables GL is the
                      file's own GL series scaled by its own factor (as for the GCMs), not the sum of the basins;
                      tc_risk never reads GL. int_storms = mean_storms rounded (half to even, as Python round).
                      The unrounded scaled series is also written (<name>_yearly_<tag>.csv, the counterpart of the
                      GCM combined_complete_data.csv) for 00_create_era5_te_bins.py.

Source: a TempestExtremes basin_counts CSV (columns basin, year, storm_count, ibtracs_count). Rows exist only for
basin-years with storms; a missing basin-year counts as 0 (e.g. SP 1984 in the June 2026 file). GL is the sum of the
seven basins (GL rows in the source are ignored).
  - The 1970-2025 tables for models 3-4 were made from the June 2026 run, since moved by its owner to
    .../degree_0.25/basin_counts_old/; model 5 used the Nov 2026 1950-2025 rerun (basin_counts.csv, 70W / 180 boxes).
  - DEFAULT_COUNTS_FILE is the 20 Nov 2026 rerun with tc_risk's basin edges (basin_counts_americas_fix.csv):
    EP/NA split along the Central American divide, AU/SP at 170E, SP east edge at 260E.
  - A counts file whose name carries a suffix after "basin_counts" (e.g. _americas_fix) adds that suffix to the
    output tag, so tables from different counts files never share a name.
IBTrACS series for --scale (--ibtracs):
  gcm_files   ibtracs_count pooled (max) over every CMIP6 historical basin_counts file, missing basin-years 0: exactly
              the series the GCM factors were fitted to (notebook cell 1). Covers 1965-2014 only. The CMIP6 files
              read carry the same suffix as the TE counts file (americas_fix -> *_basin_counts_americas_fix.csv),
              so both use the same basin rule; the script stops if any CMIP6 historical folder lacks that file.
  te_file     the ibtracs_count column of the ERA5 basin_counts file (same matching; a basin-year with no TE storms
              has no row, so its IBTrACS count is lost)
  all_agency  storm_counts/era5/ibtracs_all_agency_counts_by_year_1950_2025.csv (the counts models 1-2 were fed)

Writes (create-only; an existing file is never replaced) to --out_dir (default OUT_DIR):
  <name>_time_bins_1yr_<tag>.csv        long format, one-year periods (orchestrator --era5_time_bins)
  <name>_time_bins_wide_1yr_<tag>.csv   wide format (get_tracks_per_year, 07 combine --counts)
  --scale also: <name>_multipliers_<tag>.csv (one row per basin: reference sums and factor)
                <name>_yearly_<tag>.csv (year, basin, raw_storm_count, unscaled_storms, ibtracs_count, scaled_basin)
  name = era5_te or era5_te_scaled; tag = <first>_<last>[_ref<r0>_<r1>_<ibtracs>_clip<c>_gl<g>][_<counts suffix>][_deg0p25]

Run (any env with pandas):
  python 00_create_era5_te_counts.py [--first_year 1970 --last_year 2025] [--variant deg0p25] [--counts_file F]
  GCM method, strict:
  python 00_create_era5_te_counts.py --first_year 1950 --scale --ref_years 1965 2014 --ibtracs gcm_files --clip 1 --gl_clip 7
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TE_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/tempestextremes/outputs/era5/era5/r1i1p1f1/"
              "historical/degree_0.25")
DEFAULT_COUNTS_FILE = TE_DIR / "basin_counts" / "era5_r1i1p1f1_historical_basin_counts_americas_fix.csv"
GCM_COUNTS_DIR_GLOB = ("/mnt/team/rapidresponse/pub/tropical-storms/tempestextremes/outputs/cmip6/"
                       "*/*/historical/basin_counts")
ALL_AGENCY_IBTRACS = Path("/mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5/"
                          "ibtracs_all_agency_counts_by_year_1950_2025.csv")
OUT_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5")
BASINS = ["AU", "EP", "NA", "NI", "SI", "SP", "WP"]
BIN_IDX_BASE = 1950   # bin_idx = year - 1950, as in the all-agency IBTrACS table
MODEL, SCENARIO = "ERA5", "historical"


def write_new(df, path, **kwargs):
    if path.exists():
        raise FileExistsError(f"{path} already exists; left as is")
    df.to_csv(path, **kwargs)
    print(f"Wrote {path} ({len(df)} rows)")


def basin_year_table(long_df, value, years, basins=BASINS):
    """years x basins table of one column of a long basin_counts file; missing basin-years are 0."""
    t = long_df.pivot(index="year", columns="basin", values=value).reindex(index=years, columns=basins)
    return t.fillna(0)


def gcm_ibtracs(years, basins, counts_suffix=""):
    """IBTrACS counts as the GCM notebook builds them (cell 1): ibtracs_count from every CMIP6 historical
    basin_counts file, max per (year, basin), missing basin-years 0.

    counts_suffix picks the CMIP6 files counted with the same basin rule as the TE counts file: "" -> the
    original files (*_historical_basin_counts.csv, old 70W / 180 boxes), "americas_fix" ->
    *_historical_basin_counts_americas_fix.csv. Every CMIP6 historical folder must have that file, so a
    partial CMIP6 rerun is never pooled."""
    import glob
    dirs = sorted(glob.glob(GCM_COUNTS_DIR_GLOB))
    name_end = f"_historical_basin_counts{'_' + counts_suffix if counts_suffix else ''}.csv"
    files = sorted(f for d in dirs for f in glob.glob(f"{d}/*{name_end}"))
    if not dirs:
        raise SystemExit(f"no folders match {GCM_COUNTS_DIR_GLOB}")
    missing = [d for d in dirs if not glob.glob(f"{d}/*{name_end}")]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(dirs)} CMIP6 historical basin_counts folders have no *{name_end} "
                         f"yet (e.g. {missing[0]}); wait until every model's counts are rerun")
    ib = pd.concat([pd.read_csv(f, keep_default_na=False)[["year", "basin", "ibtracs_count"]] for f in files])
    ib = ib.groupby(["year", "basin"])["ibtracs_count"].max().reset_index()
    print(f"IBTrACS pooled from {len(files)} CMIP6 historical files, years {ib.year.min()}-{ib.year.max()}")
    return basin_year_table(ib, "ibtracs_count", years, basins), (ib.year.min(), ib.year.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first_year", type=int, default=1970)
    ap.add_argument("--last_year", type=int, default=2025)
    ap.add_argument("--variant", default="deg1p0", choices=["deg1p0", "deg0p25"], help="tc_risk resolution the table is for")
    ap.add_argument("--counts_file", type=Path, default=DEFAULT_COUNTS_FILE, help="TempestExtremes basin_counts CSV")
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    ap.add_argument("--scale", action="store_true", help="scale to IBTrACS per basin (GCM method)")
    ap.add_argument("--ref_years", type=int, nargs=2, metavar=("FIRST", "LAST"), help="--scale: reference years")
    ap.add_argument("--ibtracs", choices=["gcm_files", "te_file", "all_agency"], help="--scale: IBTrACS series")
    ap.add_argument("--clip", type=float, help="--scale: floor on each basin-year TE count before scaling (GCMs: 1)")
    ap.add_argument("--gl_clip", type=float, help="--scale: floor on the GL series (GCMs: 7)")
    args = ap.parse_args()
    scale_opts = (args.ref_years, args.ibtracs, args.clip, args.gl_clip)
    if args.scale and any(o is None for o in scale_opts):
        ap.error("--scale needs --ref_years, --ibtracs, --clip and --gl_clip (scientific choices, no defaults)")
    if not args.scale and any(o is not None for o in scale_opts):
        ap.error("--ref_years/--ibtracs/--clip/--gl_clip only apply with --scale")
    years = list(range(args.first_year, args.last_year + 1))

    te = pd.read_csv(args.counts_file, keep_default_na=False)  # keep 'NA' (North Atlantic) as a string
    te_gl = te[te["basin"] == "GL"]
    te = te[te["basin"].isin(BASINS)]
    have = sorted(te["year"].unique())
    print(f"Source {args.counts_file}: years {have[0]}-{have[-1]}")
    if not set(years) <= set(have):
        raise SystemExit(f"TempestExtremes counts cover {have[0]}-{have[-1]}; missing {sorted(set(years) - set(have))}")
    missing = [(b, y) for b in BASINS for y in years if te[(te.basin == b) & (te.year == y)].empty]
    if missing:
        print(f"Basin-years missing from the TempestExtremes file, set to 0: {missing}")
    raw = basin_year_table(te, "storm_count", years).astype(int)
    # suffix after "basin_counts" in the file name, e.g. "americas_fix"; empty for the original files
    counts_suffix = args.counts_file.stem.split("basin_counts", 1)[-1].strip("_")

    tag = f"{args.first_year}_{args.last_year}"
    if args.scale:
        r0, r1 = args.ref_years
        ref = list(range(r0, r1 + 1))
        if not set(ref) <= set(years):
            raise SystemExit(f"reference years {r0}-{r1} must lie inside {args.first_year}-{args.last_year}")
        b8 = BASINS + ["GL"]
        raw8 = raw.copy()
        raw8["GL"] = basin_year_table(te_gl, "storm_count", years, ["GL"])["GL"].astype(int)
        floored = raw8.clip(lower=args.clip)
        floored["GL"] = raw8["GL"].clip(lower=args.gl_clip)
        if args.ibtracs == "gcm_files":
            # CMIP6 files with the same suffix as the TE counts file, so both use the same basin rule
            obs, (i0, i1) = gcm_ibtracs(years, b8, counts_suffix)
            if r0 < i0 or r1 > i1:
                raise SystemExit(f"gcm_files IBTrACS covers {i0}-{i1}; reference years {r0}-{r1} fall outside")
        elif args.ibtracs == "te_file":
            # ibtracs_count sits only on rows with TE storms; a basin-year with no TE row loses its IBTrACS count
            obs = basin_year_table(pd.concat([te, te_gl]), "ibtracs_count", years, b8)
            lost = [(b, y) for (b, y) in missing if y in ref]
            if lost:
                print(f"WARNING: IBTrACS count unknown (no TE row) for {lost}; taken as 0 in the factor")
        else:
            ib = pd.read_csv(ALL_AGENCY_IBTRACS, keep_default_na=False).set_index("year")
            obs = ib.reindex(index=years, columns=b8)
            if obs.loc[ref].isna().any().any():
                raise SystemExit(f"{ALL_AGENCY_IBTRACS} lacks some reference years")
        mult = pd.DataFrame({"ibtracs_ref_sum": obs.loc[ref].sum(), "te_ref_sum": floored.loc[ref].sum()})
        mult["factor"] = mult.ibtracs_ref_sum / mult.te_ref_sum
        mean = floored * mult["factor"]
        choice = f"ref{r0}_{r1}_{args.ibtracs}_clip{args.clip:g}_gl{args.gl_clip:g}"
        name, method = "era5_te_scaled", f"TempestExtremesERA5YearlyScaled_{choice}"
        tag += f"_{choice}"
        yearly = pd.concat([pd.DataFrame({"year": years, "basin": b, "raw_storm_count": raw8[b].values,
                                          "unscaled_storms": floored[b].values,
                                          "ibtracs_count": obs[b].values, "scaled_basin": mean[b].values})
                            for b in b8], ignore_index=True)
        ints = pd.DataFrame(np.rint(mean.values).astype(int), index=mean.index, columns=mean.columns)
    else:
        mean = raw.astype(float)
        name, method = "era5_te", "TempestExtremesERA5Yearly"
        ints = pd.DataFrame(np.rint(mean.values).astype(int), index=mean.index, columns=mean.columns)
        mean, ints = mean.copy(), ints.copy()
        mean["GL"], ints["GL"] = mean[BASINS].sum(axis=1), ints[BASINS].sum(axis=1)
    if counts_suffix:
        tag += f"_{counts_suffix}"
    if args.variant != "deg1p0":
        tag += f"_{args.variant}"

    basins_gl = sorted(BASINS + ["GL"])
    long_rows = []
    for year in years:
        for basin in basins_gl:
            long_rows.append({"model": MODEL, "variant": args.variant, "scenario": SCENARIO, "method": method,
                              "bin_idx": year - BIN_IDX_BASE, "start_year": year, "end_year": year, "bin_size": 1,
                              "basin": basin, "mean_storms": round(float(mean.loc[year, basin]), 3),
                              "int_storms": int(ints.loc[year, basin]), "mae": 0.0})
    long_df = pd.DataFrame(long_rows)
    keys = ["model", "variant", "scenario", "method", "bin_idx", "start_year", "end_year", "bin_size"]
    wide_df = long_df.pivot_table(index=keys, columns="basin", values=["mean_storms", "int_storms"], aggfunc="first")
    wide_df.columns = [f"{b}_{'mean' if s == 'mean_storms' else 'int'}" for s, b in wide_df.columns]
    wide_df = wide_df[[f"{b}_{s}" for b in basins_gl for s in ("mean", "int")]].reset_index()
    for b in basins_gl:
        wide_df[f"{b}_int"] = wide_df[f"{b}_int"].astype(int)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_new(long_df, args.out_dir / f"{name}_time_bins_1yr_{tag}.csv", index=False)
    write_new(wide_df, args.out_dir / f"{name}_time_bins_wide_1yr_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    if args.scale:
        write_new(mult.rename_axis("basin").reset_index(), args.out_dir / f"{name}_multipliers_{tag}.csv", index=False)
        write_new(yearly, args.out_dir / f"{name}_yearly_{tag}.csv", index=False)
        print("\nFactor per basin (IBTrACS / TE over the reference years):")
        print(mult.round(3).to_string())
    print("\nMean storms per year by decade (int_storms):")
    print(ints.groupby((ints.index // 10) * 10).mean().round(1).to_string())
    print("\nYears with 0 storms:", {b: ints.index[ints[b] == 0].tolist() for b in BASINS if (ints[b] == 0).any()})


if __name__ == "__main__":
    main()
