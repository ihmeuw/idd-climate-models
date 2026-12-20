"""
CMIP6 storm counts for tc_risk: TempestExtremes counts scaled to IBTrACS per model and basin, BayesPoisson time bins,
then periods of at most 5 years. One script for what v3 took bcreiner's notebooks/detect_time_bins.ipynb (cells 1-2
scaling, cell 16 binning, cell 20 export) plus time_period_functions.get_time_bins_path (the max_bin_5 split), so the
v4 counts (basin_counts_americas_fix.csv) are scaled and binned exactly as v3 was. --validate rebuilds the v3 files from
the original counts and compares them with the files on disk.

Method (the v3 method; each step checked by --validate):
  - every CMIP6 model/variant/scenario folder must have <model>_<variant>_<scenario>_basin_counts[_<suffix>].csv
  - raw counts: storm_count per basin-year for the seven basins and the file's own GL row (not the sum of the basins);
    historical laid on 1965-2014, SSPs on 2015-2100; a basin-year with no row is 0 (historical files that start in
    1970 get 0 for 1965-1969, as in v3)
  - floor: each basin-year at --clip, GL at --gl_clip
  - IBTrACS: ibtracs_count pooled (max) over every historical file, missing basin-years 0; SSP rows carry 0
  - factor per (model, variant, basin) = sum IBTrACS / sum floored historical counts over --ref_years; the same factor
    scales that model-variant's SSPs
  - scaled_basin = floored x factor (scaled_global, kept for the v3 layout, is the same number)
  - BayesPoisson bins per model/variant/scenario on scaled_basin, breaks shared by all basins and GL
    (BayesPoissonBinner in 00_create_era5_te_bins.py, --min_size/--max_size years)
  - max_bin_5: each bin split into periods of at most --max_bin years (time_period_functions.split_period); every
    period keeps its bin's counts, bin_idx and bin_size

Writes (create-only) to --out_dir, with v3's file names so the pipeline only needs its folder changed:
  combined_complete_data.csv                  scaled yearly series (v3 layout)
  bayespoisson_time_bins.csv / _wide.csv      bins, long (bin x basin) and wide (one row per bin)
  bayespoisson_time_bins_max_bin_5.csv        periods, long
  bayespoisson_time_bins_wide_max_bin_5.csv   periods, wide, ONE row per period (v3's file repeats each row 8 times)
  multipliers.csv                             model, variant, basin, ibtracs_ref_sum, te_ref_sum, factor
  periods_vs_v3.csv (not with --validate)     every v4 period against v3's: same years in v3 (tc_risk environment
                                              fields reusable), int counts per basin changed; plus v3 periods v4 drops

Method fixes (off by default). From the review "Three issues in the CMIP6 time bins" (2026-11-22) and the seed tests
with bcreiner (2026-11-30, /mnt/share/scratch/users/mfiking/cmip6_v4_bins/seed_tests):
  --missing_years missing  a year with no rows in a count file (1965-1969 in the seven historical files that start in
                           1970; 2018 in EC-Earth3 ssp585) is missing, not 0 floored to 1. Factors sum IBTrACS and
                           GCM counts over the reference years the run has data for; the series and its bins use only
                           years with data, then each bin is stretched over the gap years next to it (the first bin back
                           to 1965), so the periods still cover 1965-2014 and 2015-2100
  --floor bin              no floor on yearly counts: factor = IBTrACS sum / raw sum (multiply first), and the floor
                           (--clip, GL --gl_clip) applies to each bin's final count. NOT used for production (team
                           decision 2026-12-16): in runs with mostly zero-storm years a large factor turns a few storms
                           into jumps between bins (e.g. CMCC-ESM2 NA 5 -> 41 -> 13 storms/yr), trends that are noise.
                           Production floors each year first (--floor year, the default)
  --breaks_on raw          BayesPoisson finds the breaks on the unscaled counts; each bin's mean is then the mean of the
                           scaled series (unscaled x factor) over the bin
  --breaks_by basin        a separate BayesPoisson fit for each of the seven basins; GL is not fitted, so it moves no
                           breaks. A run's periods are cut at every basin's breaks (tc_risk's environment fields are per
                           period, shared by all basins) and each basin's count in a period is its own bin's mean. The
                           long files keep one row per period and basin, plus that basin's own bin (basin_bin_idx,
                           basin_bin_start, basin_bin_end); GL's count is the scaled GL mean over the period
  --ref_years 1980 2014    multiplier window: IBTrACS is complete from 1980, and later starts leave the sparse models
                           too few NA storms for a stable multiplier
  --hist_start 1985        historical series starts here instead of 1965 (storms meeting, 2026-12-15): count-file years
                           before it are dropped, so the files that start in 1970 have no missing years left to treat.
                           The multiplier window then defaults to hist_start-2014; an explicit --ref_years must not
                           start earlier. No 1965-1969 baseline period is written.
  --fixed                  the v4 method recommended on 2026-12-01, multiply then floor: all four fixes above and
                           --ref_years 1980 2014 (an explicit --ref_years wins). Superseded by the production method
                           below. The 10-draw tc_risk test of 2026-11-29 used the first three fixes with shared breaks
                           and 1965-2014: --missing_years missing --floor bin --breaks_on raw
  With any fix on, the historical 1965-1969 batch (CLIMADA's baseline, dropped by source_config.drop_baseline) is kept
  as its own period, as in v3; the rest of each bin is split into periods of at most --max_bin years.

Production method (2026-12-16), floor then multiply from 1985 (TS2): each basin-year floored at 1, then x M1 = IBTrACS /
floored TE over 1985-2014; breaks found per basin on the floored, unscaled counts:
  --counts_suffix americas_fix --hist_start 1985 --missing_years missing --breaks_on raw --breaks_by basin
TS3 = TS2 x M2 (landfall scalar from the first tc_risk run on TS2, all landfalls, no floor after) is made outside this
script: make_ts3_bins.py in tropical-storms/cmip6_v4_ftm_ref/scripts. Outputs: storm_counts/cmip6_v4_ts2 (TS2),
storm_counts/cmip6_v4_ts3 (TS3, what tc_risk ran on), run root tropical-storms/cmip6_v4_ts3.

Run (climada_env):
  python 00_create_cmip6_time_bins.py --validate --out_dir <empty scratch folder>
  python 00_create_cmip6_time_bins.py --counts_suffix americas_fix --hist_start 1985 --missing_years missing --breaks_on raw --breaks_by basin --out_dir <new folder>
      (production TS2, floor then multiply)
  (multiply then floor, not used: --counts_suffix americas_fix --hist_start 1985 --fixed; v3 method: no method options)
"""
import argparse
import glob
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # src/, for idd_climate_models
from idd_climate_models.time_period_functions import split_period  # noqa: E402

_spec = importlib.util.spec_from_file_location("era5_te_bins", HERE / "00_create_era5_te_bins.py")
_bins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bins)

TE_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/tempestextremes/outputs/cmip6")  # counts + v3 files
BASINS = ["AU", "EP", "NA", "NI", "SI", "SP", "WP"]
B8 = sorted(BASINS + ["GL"])
HIST_YEARS, SSP_YEARS = (1965, 2014), (2015, 2100)
KEYS = ["model", "variant", "scenario"]
V3 = {  # the v3 files --validate compares against, and periods_vs_v3 reads
    "combined": TE_DIR / "combined_complete_data.csv",
    "long": TE_DIR / "bayespoisson_time_bins.csv",
    "wide": TE_DIR / "bayespoisson_time_bins_wide.csv",
    "long5": TE_DIR / "bayespoisson_time_bins_max_bin_5.csv",
    "wide5": TE_DIR / "bayespoisson_time_bins_wide_max_bin_5.csv",
}


def rd(p):
    return pd.read_csv(p, keep_default_na=False)  # keep 'NA' (North Atlantic) as a string


def write_new(df, path):
    if path.exists():
        raise FileExistsError(f"{path} already exists; left as is")
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} rows)")


def find_count_files(suffix):
    """{(model, variant, scenario): file}; every basin_counts folder must have the file with this suffix."""
    dirs = sorted(glob.glob(str(TE_DIR / "*" / "*" / "*" / "basin_counts")))
    end = f"_basin_counts{'_' + suffix if suffix else ''}.csv"
    files, missing = {}, []
    for d in dirs:
        model, variant, scenario = Path(d).parts[-4:-1]
        f = Path(d) / f"{model}_{variant}_{scenario}{end}"
        (files.__setitem__((model, variant, scenario), f) if f.exists() else missing.append(str(f)))
    if not dirs:
        raise SystemExit(f"no basin_counts folders under {TE_DIR}")
    if missing:
        raise SystemExit(f"{len(missing)} of {len(dirs)} folders lack *{end}, e.g. {missing[0]}")
    print(f"{len(files)} count files (*{end}): {sorted({k[0] for k in files})}")
    return files


def year_table(df, value, years):
    t = df.pivot(index="year", columns="basin", values=value).reindex(index=years, columns=B8)
    return t.fillna(0).astype(int)


def scale(files, ref_years, clip, gl_clip, missing_as_missing=False, floor_years=True, hist_start=HIST_YEARS[0]):
    """Scaled yearly series in the v3 combined_complete_data layout, plus the factor table.
    missing_as_missing: years with no rows in a count file are left out (v3: 0, then floored).
    floor_years: floor each basin-year before scaling (v3); off = scale the raw counts.
    hist_start: first historical year; earlier count-file years are dropped (default 1965, as in v3)."""
    raw, ib_parts = {}, []
    for (m, v, s), f in files.items():
        t = rd(f)
        if set(t.model) != {m} or set(t.variant) != {v} or set(t.experiment) != {s}:
            raise SystemExit(f"{f}: model/variant/experiment columns don't match its folder")
        y0, y1 = HIST_YEARS if s == "historical" else SSP_YEARS
        if t.year.min() < y0 or t.year.max() > y1:
            raise SystemExit(f"{f}: years {t.year.min()}-{t.year.max()} fall outside {y0}-{y1}")
        if s == "historical" and hist_start > y0:
            t, y0 = t[t.year >= hist_start], hist_start
        yt = year_table(t, "storm_count", list(range(y0, y1 + 1)))
        if missing_as_missing:
            gaps = sorted(set(yt.index) - set(t.year))
            yt = yt.drop(index=gaps)
            if gaps:
                print(f"  {m} {v} {s}: {len(gaps)} years without data treated as missing: "
                      f"{gaps if len(gaps) <= 6 else f'{gaps[0]}-{gaps[-1]}'}")
        raw[(m, v, s)] = yt
        if s == "historical":
            ib_parts.append(t[["year", "basin", "ibtracs_count"]])
    hist_years = list(range(hist_start, HIST_YEARS[1] + 1))
    ib = pd.concat(ib_parts).groupby(["year", "basin"]).ibtracs_count.max().reset_index()
    ib = year_table(ib, "ibtracs_count", hist_years)
    ref_all = list(range(ref_years[0], ref_years[1] + 1))

    floored = {}
    for k, t in raw.items():
        if floor_years:
            fl = t.clip(lower=clip)
            fl["GL"] = t["GL"].clip(lower=gl_clip)
        else:
            fl = t.copy()
        floored[k] = fl
    mult = []
    for (m, v, s), fl in floored.items():
        if s != "historical":
            continue
        ref = [y for y in ref_all if y in fl.index]  # the reference years this run has data for (v3: all of them)
        for b in B8:
            mult.append({"model": m, "variant": v, "basin": b, "ref_years": f"{ref[0]}-{ref[-1]}" if ref else "",
                         "ibtracs_ref_sum": int(ib.loc[ref, b].sum()), "te_ref_sum": int(fl.loc[ref, b].sum())})
    mult = pd.DataFrame(mult)
    if (mult.te_ref_sum == 0).any():
        raise SystemExit(f"zero GCM storms over the reference years, no factor:\n{mult[mult.te_ref_sum == 0]}")
    mult["factor"] = mult.ibtracs_ref_sum / mult.te_ref_sum
    if not missing_as_missing:
        mult = mult.drop(columns="ref_years")  # v3 layout
    fac = mult.set_index(["model", "variant", "basin"]).factor

    rows = []
    for (m, v, s), fl in floored.items():
        if (m, v, "historical") not in raw:
            raise SystemExit(f"{m} {v} has {s} but no historical counts to fit its factor")
        for b in B8:
            sc = fl[b].values * fac[(m, v, b)]
            rows.append(pd.DataFrame({
                "year": fl.index, "storm_count": raw[(m, v, s)][b].values, "raw_storm_count": raw[(m, v, s)][b].values,
                "unscaled_storms": fl[b].values,
                "ibtracs_count": ib[b].reindex(fl.index).fillna(0).astype(int).values if s == "historical" else 0,
                "scaled_basin": sc, "scaled_global": sc, "model": m, "variant": v, "scenario": s, "basin": b}))
    combined = pd.concat(rows, ignore_index=True).sort_values(KEYS + ["basin", "year"], kind="stable")
    return combined.reset_index(drop=True), mult


def make_bins(combined, min_size, max_size):
    rows = []
    for (m, v, s), g in combined.groupby(KEYS, sort=True):
        rows += _bins.bin_rows(g, {"model": m, "variant": v, "scenario": s}, min_size, max_size)
    long_df = pd.DataFrame(rows)
    return long_df, _bins.to_wide(long_df, KEYS)


def fit_bins(piv, min_size, max_size, y0, y1):
    """BayesPoisson bins on piv (years with data x series) as (start, end, data_start, data_end): data_start-data_end
    are the data years the fit put in the bin, start-end the bin stretched over the gap years next to it so the bins
    tile y0-y1 (the first back to y0, each to the year before the next starts)."""
    det = _bins.BayesPoissonBinner(piv, min_size=min_size, max_size=max_size)
    bins = det._compute_fit_metrics(det.run_bayes_poisson())["bins"]
    starts = [y0] + [int(b["start_year"]) for b in bins[1:]]
    ends = [st - 1 for st in starts[1:]] + [y1]
    return [(a, z, int(b["start_year"]), int(b["end_year"])) for a, z, b in zip(starts, ends, bins)]


def make_bins_fixed(combined, min_size, max_size, breaks_on, floor_bins, clip, gl_clip, breaks_by="shared",
                    hist_start=HIST_YEARS[0]):
    """Bins with the method fixes. Breaks from BayesPoisson on unscaled_storms (breaks_on='raw') or scaled_basin
    ('scaled'), over the years with data; each bin's mean and MAE from the scaled series over its data years; bins
    then stretched over neighbouring gap years so they tile the scenario's full year range; floor_bins floors each
    bin's mean and int count at clip (GL gl_clip). Same long rows as bin_rows.
    breaks_by='basin': a separate fit for each of the seven basins (GL not fitted). tc_risk's environment fields are per
    period and shared by all basins, so a run's bins (bin_idx) are its segments between every basin's breaks, and each
    basin's row in a segment carries that basin's own bin (mean, int, MAE; basin_bin_idx/_start/_end). GL has no breaks
    of its own: its row is the mean of the scaled GL series over the segment's data years."""
    col = "unscaled_storms" if breaks_on == "raw" else "scaled_basin"
    rows = []
    for (m, v, s), g in combined.groupby(KEYS, sort=True):
        y0, y1 = (hist_start, HIST_YEARS[1]) if s == "historical" else SSP_YEARS
        piv = g.pivot(index="year", columns="basin", values=col).sort_index().astype(float)
        sc = g.pivot(index="year", columns="basin", values="scaled_basin").sort_index().astype(float)
        if breaks_by == "shared":
            segs = fit_bins(piv, min_size, max_size, y0, y1)
            own = {basin: segs for basin in sc.columns}
        else:
            own = {b: fit_bins(piv[[b]], min_size, max_size, y0, y1) for b in BASINS}
            cuts = sorted({a for b in BASINS for a, *_ in own[b]})
            ends = [c - 1 for c in cuts[1:]] + [y1]
            segs = []
            for a, z in zip(cuts, ends):  # every segment holds data years: each cut is a fitted bin's first data year
                yrs = sc.index[(sc.index >= a) & (sc.index <= z)]
                segs.append((a, z, int(yrs[0]), int(yrs[-1])))
            own["GL"] = segs
        for i, (a, z, _, _) in enumerate(segs):
            for basin in sc.columns:
                j = next(k for k, (ba, bz, _, _) in enumerate(own[basin]) if ba <= a <= bz)  # basin's bin holding a
                ba, bz, da, dz = own[basin][j]
                seg = sc.loc[da:dz, basin]
                mean = float(seg.mean())
                mae = float((seg - mean).abs().mean())
                if floor_bins:
                    mean = max(mean, gl_clip if basin == "GL" else clip)
                row = {"model": m, "variant": v, "scenario": s, "method": _bins.METHOD, "bin_idx": i,
                       "start_year": a, "end_year": z, "bin_size": z - a + 1, "basin": basin,
                       "mean_storms": round(mean, 3), "int_storms": int(round(mean)), "mae": round(mae, 3)}
                if breaks_by == "basin":
                    row.update(basin_bin_idx=j, basin_bin_start=ba, basin_bin_end=bz)
                rows.append(row)
    long_df = pd.DataFrame(rows)
    return long_df, _bins.to_wide(long_df, KEYS)


def split_rows(df, max_bin, keep_baseline=False):
    """get_time_bins_path's split: each row longer than max_bin becomes rows of <= max_bin years, other fields kept.
    keep_baseline: a historical row starting in 1965 always gives a 1965-1969 period (CLIMADA's baseline batch)."""
    out = []
    for r in df.to_dict("records"):
        a0, b0 = int(r["start_year"]), int(r["end_year"])
        if keep_baseline and r["scenario"] == "historical" and a0 == HIST_YEARS[0] and b0 > a0 + 4:
            spans = [(a0, a0 + 4)] + ([(a0 + 5, b0)] if b0 - a0 - 4 <= max_bin else split_period(a0 + 5, b0, max_bin))
        else:
            spans = [(a0, b0)] if b0 - a0 + 1 <= max_bin else split_period(a0, b0, max_bin)
        out += [{**r, "start_year": a, "end_year": b} for a, b in spans]
    return pd.DataFrame(out, columns=df.columns)


def compare(name, ours, ref, keys, approx=()):
    m = ours.merge(ref, on=keys, how="outer", suffixes=("", "_v3"), indicator=True)
    bad = int((m._merge != "both").sum())
    both = m[m._merge == "both"]
    diffs = {}
    for c in [c for c in ours.columns if c not in keys and f"{c}_v3" in m]:
        if c in approx:
            d = (both[c] - both[f"{c}_v3"]).abs() > 1e-6
        else:
            d = both[c].astype(str) != both[f"{c}_v3"].astype(str)
        diffs[c] = int(d.sum())
    ok = bad == 0 and not any(diffs.values()) and len(ours) == len(ref)
    print(f"  {'OK ' if ok else 'DIFF'} {name}: {len(ours)} rows rebuilt, {len(ref)} in v3, {bad} unmatched; "
          f"differing cells by column: {({k: v for k, v in diffs.items() if v} or 'none')}")
    return ok


def periods_vs_v3(wide5):
    v3 = rd(V3["wide5"]).drop_duplicates(KEYS + ["start_year", "end_year"])
    k = KEYS + ["start_year", "end_year"]
    ints = [f"{b}_int" for b in B8]
    m = wide5[k + ints].merge(v3[k + ints], on=k, how="outer", suffixes=("", "_v3"), indicator=True)
    m["status"] = m._merge.map({"both": "same years in v3", "left_only": "new in v4", "right_only": "v3 only (dropped)"})
    m["status"] = m.status.astype(str)

    def changed(r):
        if r._merge != "both":
            return ""
        return "; ".join(f"{b} {int(r[f'{b}_int_v3'])}->{int(r[f'{b}_int'])}" for b in B8
                         if r[f"{b}_int"] != r[f"{b}_int_v3"])
    m["counts_changed"] = m.apply(changed, axis=1)
    m = m.drop(columns="_merge").sort_values(k)
    for c in ints + [f"{b}_v3" for b in ints]:
        m[c] = m[c].astype("Int64")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--counts_suffix", default="", help='suffix after "basin_counts" (v4: americas_fix; "" = v3 files)')
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--validate", action="store_true", help="rebuild v3 from the original counts and compare")
    ap.add_argument("--ref_years", type=int, nargs=2, default=None,
                    help="multiplier window (default 1965 2014 as in v3; 1980 2014 with --fixed)")
    ap.add_argument("--clip", type=int, default=1)
    ap.add_argument("--gl_clip", type=int, default=7)
    ap.add_argument("--min_size", type=int, default=_bins.MIN_SIZE)
    ap.add_argument("--max_size", type=int, default=_bins.MAX_SIZE)
    ap.add_argument("--max_bin", type=int, default=5)
    ap.add_argument("--hist_start", type=int, default=HIST_YEARS[0],
                    help="first historical year (default 1965 as in v3; 1985 drops 1965-1984 from the series)")
    ap.add_argument("--missing_years", choices=["zero", "missing"], default="zero",
                    help="years with no rows in a count file: 0 storms (v3) or missing")
    ap.add_argument("--floor", choices=["year", "bin"], default="year",
                    help="apply --clip/--gl_clip to each basin-year before scaling (v3) or to each bin's final count")
    ap.add_argument("--breaks_on", choices=["scaled", "raw"], default="scaled",
                    help="series BayesPoisson finds the breaks on: scaled (v3) or unscaled counts")
    ap.add_argument("--breaks_by", choices=["shared", "basin"], default="shared",
                    help="one BayesPoisson fit on all basins and GL together (v3) or a fit for each basin, GL left out")
    ap.add_argument("--fixed", action="store_true", help="the recommended v4 method: --missing_years missing --floor bin "
                                                         "--breaks_on raw --breaks_by basin, --ref_years 1980 2014 "
                                                         "unless given")
    args = ap.parse_args()
    if args.fixed:
        args.missing_years, args.floor, args.breaks_on, args.breaks_by = "missing", "bin", "raw", "basin"
    if args.ref_years is None:
        args.ref_years = [max(1980 if args.fixed else 1965, args.hist_start), 2014]
    if not HIST_YEARS[0] <= args.hist_start < HIST_YEARS[1]:
        ap.error(f"--hist_start must be in {HIST_YEARS[0]}-{HIST_YEARS[1] - 1}")
    if args.ref_years[0] < args.hist_start:
        ap.error(f"--ref_years starts {args.ref_years[0]}, before --hist_start {args.hist_start}")
    v3_method = (args.missing_years, args.floor, args.breaks_on, args.breaks_by) == ("zero", "year", "scaled", "shared")
    if args.validate and args.counts_suffix:
        ap.error("--validate rebuilds v3, which used the original counts: leave --counts_suffix empty")
    if args.validate and (not v3_method or args.ref_years != [1965, 2014] or args.hist_start != HIST_YEARS[0]):
        ap.error("--validate rebuilds v3: leave the method fixes off, --ref_years at 1965 2014, --hist_start 1965")
    print(f"Settings: counts suffix '{args.counts_suffix}', historical from {args.hist_start}, "
          f"reference {args.ref_years[0]}-{args.ref_years[1]}, floor "
          f"{args.clip} (GL {args.gl_clip}), bins {args.min_size}-{args.max_size} years, periods <= {args.max_bin} years")
    print(f"Method: missing years {args.missing_years}, floor per {args.floor}, breaks on {args.breaks_on} counts, "
          f"breaks {'per basin (GL left out)' if args.breaks_by == 'basin' else 'shared'}"
          f"{' (v3 method)' if v3_method else ''}")

    combined, mult = scale(find_count_files(args.counts_suffix), args.ref_years, args.clip, args.gl_clip,
                           missing_as_missing=args.missing_years == "missing", floor_years=args.floor == "year",
                           hist_start=args.hist_start)
    if v3_method:
        long_df, wide_df = make_bins(combined, args.min_size, args.max_size)
    else:
        long_df, wide_df = make_bins_fixed(combined, args.min_size, args.max_size, args.breaks_on,
                                           args.floor == "bin", args.clip, args.gl_clip, args.breaks_by,
                                           hist_start=args.hist_start)
    long5 = split_rows(long_df, args.max_bin, keep_baseline=not v3_method)
    wide5 = split_rows(wide_df, args.max_bin, keep_baseline=not v3_method)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_new(combined, args.out_dir / "combined_complete_data.csv")
    write_new(long_df, args.out_dir / "bayespoisson_time_bins.csv")
    write_new(wide_df, args.out_dir / "bayespoisson_time_bins_wide.csv")
    write_new(long5, args.out_dir / f"bayespoisson_time_bins_max_bin_{args.max_bin}.csv")
    write_new(wide5, args.out_dir / f"bayespoisson_time_bins_wide_max_bin_{args.max_bin}.csv")
    write_new(mult, args.out_dir / "multipliers.csv")

    bin_keys = KEYS + ["bin_idx", "basin"]
    if args.validate:
        print("\nValidation against the v3 files:")
        # v3's long period file lost the North Atlantic label: it was written after pandas read "NA" as missing,
        # so its NA rows have an empty basin. Compared here as NA; this script writes "NA".
        v3_long5 = rd(V3["long5"])
        lost = v3_long5.basin == ""
        print(f"  note: v3 {V3['long5'].name} has {int(lost.sum())} rows with an empty basin (the lost 'NA' label); "
              f"compared as NA")
        v3_long5.loc[lost, "basin"] = "NA"
        ok = [compare("combined_complete_data", combined, rd(V3["combined"]), KEYS + ["basin", "year"],
                      approx=("scaled_basin", "scaled_global")),
              compare("bins (long)", long_df, rd(V3["long"]), bin_keys, approx=("mean_storms", "mae")),
              compare("bins (wide)", wide_df, rd(V3["wide"]), KEYS + ["bin_idx"],
                      approx=tuple(f"{b}_mean" for b in B8)),
              compare("periods (long)", long5, v3_long5, bin_keys + ["start_year"], approx=("mean_storms", "mae")),
              compare("periods (wide, v3 duplicates dropped)", wide5,
                      rd(V3["wide5"]).drop_duplicates(KEYS + ["start_year", "end_year"]), KEYS + ["start_year"],
                      approx=tuple(f"{b}_mean" for b in B8))]
        print("\nALL MATCH" if all(ok) else "\nSOME FILES DIFFER (see above)")
        sys.exit(0 if all(ok) else 1)

    rep = periods_vs_v3(wide5)
    write_new(rep, args.out_dir / "periods_vs_v3.csv")
    pd.set_option("display.width", 200)
    print("\nPeriods against v3 (tc_risk environment fields are per period; same years = reusable):")
    s = rep.assign(counts_changed=rep.counts_changed != "").groupby(["scenario", "status"]).agg(
        periods=("start_year", "size"), counts_changed=("counts_changed", "sum"))
    print(s.to_string())
    if args.breaks_by == "basin":
        nb = (long_df[long_df.basin != "GL"].groupby(KEYS + ["basin"]).basin_bin_idx.max() + 1).unstack("basin")
        print(f"\nBins per basin per run (mean over {len(nb)} runs; GL has none of its own):")
        print(nb.mean().round(2).to_string())
    print(f"\nFactors (IBTrACS / {'floored ' if args.floor == 'year' else ''}TE, reference years), by model-variant:")
    print(mult.pivot_table(index=["model", "variant"], columns="basin", values="factor").round(3).to_string())


if __name__ == "__main__":
    main()
