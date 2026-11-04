"""
Does ERA5's storm-friendliness, as seen by tc_risk, track the real yearly storm counts?

tc_risk makes the same number of storms every year (constant count per basin), so ERA5's year-to-year
signal is how many seeds it needed: rate = storms / seeds, pooled over all draws. This script
  1. builds the yearly rate per basin from every tracks file (seeds_per_month, tc_years, tc_month);
     southern basins (AU, SI, SP) use the IBTrACS season year (July to June, named by the June year);
  2. correlates it with official IBTrACS yearly counts over FIT_YEARS (Pearson, Spearman, and Pearson
     after removing each series' linear trend, so a shared trend alone cannot make a match);
  3. fits one scaling factor per basin over FIT_YEARS (estimated count = factor x rate, factor = total
     observed / total rate) and checks it on CHECK_YEARS, which the fit does not use.

Outputs (in OUT_DIR): era5_seed_rate_by_year.csv (rate, estimated count, IBTrACS count per basin-year)
and era5_seed_rate_vs_ibtracs_summary.csv (one row per basin).

Run: python 06_era5_seed_rate_vs_ibtracs.py [--run_root <output root of the ERA5 run>]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

import idd_climate_models.constants as rfc

BASINS = ["AU", "EP", "NA", "NI", "SI", "SP", "WP"]
SOUTHERN = {"AU", "SI", "SP"}          # IBTrACS season year Y = July Y-1 to June Y
FIT_YEARS = (1980, 2023)               # satellite era with complete official counts
CHECK_YEARS = (1970, 1979)             # out-of-sample check (pre-satellite; IBTrACS less complete)
TRUTH = rfc.STORM_COUNTS_PATH / "era5" / "ibtracs_official_counts_by_year_1950_2024.csv"


def season_year(year, month, basin):
    """IBTrACS season year: calendar year in the north; July-December count toward the next year in the south."""
    return year + (month >= 7) if basin in SOUTHERN else year


def yearly_rate(run_root, basin):
    """Storms and seeds per season year for one basin, summed over every draw and period."""
    base = Path(run_root) / "tc_risk" / "output" / "era5" / rfc.ERA5_MODEL / "deg1p0" / "historical"
    storms, seeds = {}, {}
    files = sorted(base.glob(f"*/{basin}/tracks_{basin}_*.nc"))
    for f in files:
        with xr.open_dataset(f) as ds:
            yrs = ds["tc_years"].values.astype(int)
            mons = ds["tc_month"].values.astype(int)
            for y, m in zip(yrs, mons):
                k = season_year(y, m, basin)
                storms[k] = storms.get(k, 0) + 1
            b_idx = list(ds["basin"].values).index(basin)
            sp = ds["seeds_per_month"].isel(basin=b_idx).values  # (year, month)
            for i, y in enumerate(ds["year"].values.astype(int)):
                for m in range(1, 13):
                    k = season_year(y, m, basin)
                    seeds[k] = seeds.get(k, 0) + sp[i, m - 1]
    df = pd.DataFrame({"storms": pd.Series(storms), "seeds": pd.Series(seeds)}).sort_index()
    df.index.name = "year"
    # Southern seasons at the ends of the run are half-covered (e.g. July-Dec 2025 -> season 2026): drop them
    if basin in SOUTHERN:
        years_run = sorted({int(p.name[:4]) for p in base.iterdir()} | {int(p.name[5:9]) for p in base.iterdir()})
        df = df.loc[(df.index > min(years_run)) & (df.index <= max(years_run))]
    df["rate"] = df["storms"] / df["seeds"]
    return df, len(files)


def detrended_r(x, y):
    t = np.arange(len(x))
    rx = x - np.polyval(np.polyfit(t, x, 1), t)
    ry = y - np.polyval(np.polyfit(t, y, 1), t)
    return np.corrcoef(rx, ry)[0, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", default="/mnt/share/scratch/users/mfiking/era5_tc_risk_run")
    parser.add_argument("--out_dir", default=None, help="default: <run_root>/analysis")
    args = parser.parse_args()
    out_dir = Path(args.out_dir or Path(args.run_root) / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    truth = pd.read_csv(TRUTH, index_col="year")
    by_year, summary = [], []
    for basin in BASINS:
        # Reading every tracks file is slow; keep each basin's yearly storms/seeds for reruns
        cache = out_dir / f"storms_seeds_{basin}.csv"
        if cache.exists():
            df = pd.read_csv(cache, index_col="year")
            n_files = int(cache.with_suffix(".files").read_text())
        else:
            df, n_files = yearly_rate(args.run_root, basin)
            df.to_csv(cache)
            cache.with_suffix(".files").write_text(str(n_files))
        df["ibtracs"] = truth[basin].reindex(df.index)
        fit = df.loc[FIT_YEARS[0]:FIT_YEARS[1]].dropna()
        factor = fit["ibtracs"].sum() / fit["rate"].sum()
        df["estimated"] = factor * df["rate"]
        fit = df.loc[FIT_YEARS[0]:FIT_YEARS[1]].dropna()
        chk = df.loc[CHECK_YEARS[0]:CHECK_YEARS[1]].dropna()
        by_year.append(df.assign(basin=basin).reset_index())
        summary.append({
            "basin": basin, "files": n_files,
            "years": f"{int(df.index.min())}-{int(df.index.max())}",
            "fit_n": len(fit),
            "pearson_r": np.corrcoef(fit["rate"], fit["ibtracs"])[0, 1],
            "pearson_p": stats.pearsonr(fit["rate"], fit["ibtracs"])[1],
            "spearman_r": stats.spearmanr(fit["rate"], fit["ibtracs"])[0],
            "detrended_r": detrended_r(fit["rate"].values, fit["ibtracs"].values),
            "factor": factor,
            "fit_mean_obs": fit["ibtracs"].mean(), "fit_mean_est": fit["estimated"].mean(),
            "fit_mae": (fit["estimated"] - fit["ibtracs"]).abs().mean(),
            "check_r": np.corrcoef(chk["rate"], chk["ibtracs"])[0, 1] if len(chk) > 2 else np.nan,
            "check_mean_obs": chk["ibtracs"].mean(), "check_mean_est": chk["estimated"].mean(),
        })
        print(f"{basin}: {n_files} files, r={summary[-1]['pearson_r']:.2f}")

    by_year = pd.concat(by_year)[["basin", "year", "storms", "seeds", "rate", "estimated", "ibtracs"]]
    summary = pd.DataFrame(summary)
    by_year.to_csv(out_dir / "era5_seed_rate_by_year.csv", index=False)
    summary.to_csv(out_dir / "era5_seed_rate_vs_ibtracs_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\nFit {FIT_YEARS[0]}-{FIT_YEARS[1]}, check {CHECK_YEARS[0]}-{CHECK_YEARS[1]}:")
    print(summary.round(3).to_string(index=False))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
