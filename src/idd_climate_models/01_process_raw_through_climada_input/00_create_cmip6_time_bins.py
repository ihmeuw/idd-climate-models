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
  - BayesPoisson bins per model/variant/scenario on scaled_basin, breaks shared by all basins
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

Run (climada_env):
  python 00_create_cmip6_time_bins.py --validate --out_dir <empty scratch folder>
  python 00_create_cmip6_time_bins.py --counts_suffix americas_fix --out_dir /mnt/team/rapidresponse/pub/tropical-storms/storm_counts/cmip6_v4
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


def scale(files, ref_years, clip, gl_clip):
    """Scaled yearly series in the v3 combined_complete_data layout, plus the factor table."""
    raw, ib_parts = {}, []
    for (m, v, s), f in files.items():
        t = rd(f)
        if set(t.model) != {m} or set(t.variant) != {v} or set(t.experiment) != {s}:
            raise SystemExit(f"{f}: model/variant/experiment columns don't match its folder")
        y0, y1 = HIST_YEARS if s == "historical" else SSP_YEARS
        if t.year.min() < y0 or t.year.max() > y1:
            raise SystemExit(f"{f}: years {t.year.min()}-{t.year.max()} fall outside {y0}-{y1}")
        raw[(m, v, s)] = year_table(t, "storm_count", list(range(y0, y1 + 1)))
        if s == "historical":
            ib_parts.append(t[["year", "basin", "ibtracs_count"]])
    hist_years = list(range(HIST_YEARS[0], HIST_YEARS[1] + 1))
    ib = pd.concat(ib_parts).groupby(["year", "basin"]).ibtracs_count.max().reset_index()
    ib = year_table(ib, "ibtracs_count", hist_years)
    ref = list(range(ref_years[0], ref_years[1] + 1))

    floored = {}
    for k, t in raw.items():
        fl = t.clip(lower=clip)
        fl["GL"] = t["GL"].clip(lower=gl_clip)
        floored[k] = fl
    mult = []
    for (m, v, s), fl in floored.items():
        if s != "historical":
            continue
        for b in B8:
            mult.append({"model": m, "variant": v, "basin": b, "ibtracs_ref_sum": int(ib.loc[ref, b].sum()),
                         "te_ref_sum": int(fl.loc[ref, b].sum())})
    mult = pd.DataFrame(mult)
    mult["factor"] = mult.ibtracs_ref_sum / mult.te_ref_sum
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


def split_rows(df, max_bin):
    """get_time_bins_path's split: each row longer than max_bin becomes rows of <= max_bin years, other fields kept."""
    out = []
    for r in df.to_dict("records"):
        spans = ([(r["start_year"], r["end_year"])] if r["end_year"] - r["start_year"] + 1 <= max_bin
                 else split_period(int(r["start_year"]), int(r["end_year"]), max_bin))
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
    ap.add_argument("--ref_years", type=int, nargs=2, default=[1965, 2014])
    ap.add_argument("--clip", type=int, default=1)
    ap.add_argument("--gl_clip", type=int, default=7)
    ap.add_argument("--min_size", type=int, default=_bins.MIN_SIZE)
    ap.add_argument("--max_size", type=int, default=_bins.MAX_SIZE)
    ap.add_argument("--max_bin", type=int, default=5)
    args = ap.parse_args()
    if args.validate and args.counts_suffix:
        ap.error("--validate rebuilds v3, which used the original counts: leave --counts_suffix empty")
    print(f"Settings: counts suffix '{args.counts_suffix}', reference {args.ref_years[0]}-{args.ref_years[1]}, floor "
          f"{args.clip} (GL {args.gl_clip}), bins {args.min_size}-{args.max_size} years, periods <= {args.max_bin} years")

    combined, mult = scale(find_count_files(args.counts_suffix), args.ref_years, args.clip, args.gl_clip)
    long_df, wide_df = make_bins(combined, args.min_size, args.max_size)
    long5, wide5 = split_rows(long_df, args.max_bin), split_rows(wide_df, args.max_bin)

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
    print("\nFactors (IBTrACS / floored TE, reference years), by model-variant:")
    print(mult.pivot_table(index=["model", "variant"], columns="basin", values="factor").round(3).to_string())


if __name__ == "__main__":
    main()
