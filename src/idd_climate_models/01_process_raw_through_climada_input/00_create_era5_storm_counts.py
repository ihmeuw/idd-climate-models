"""
Storm count input (tracks_per_year) for the ERA5 tc_risk run, plus the IBTrACS yearly counts to test it against.

tc_risk makes exactly tracks_per_year storms in every year, so yearly IBTrACS counts as input would make the
ERA5-vs-IBTrACS comparison circular. Instead every ERA5 year gets the same count per basin: the mean yearly
count of official IBTrACS storms over REF_YEARS. ERA5's own year-to-year signal comes out of the run as
seeds_per_month (how many seeds tc_risk needed to make those storms).

IBTrACS storm counting (same rules as the counts quoted to bcreiner):
  - official storms only: lifetime max wmo_wind >= 34 kt (wmo_wind is the official agency's native averaging)
  - season year (IBTrACS 'season')
  - basin = tc_risk genesis basin of the first track point (tc_risk_vendored/land/<basin>.nc masks)

Writes (create-only; an existing file is left as is) to OUT_DIR:
  era5_time_bins_max_bin_5.csv       long format, same columns as tempestextremes/outputs/cmip6/bayespoisson_time_bins_max_bin_5.csv
  era5_time_bins_wide_max_bin_5.csv  wide format, same columns as bayespoisson_time_bins_wide_max_bin_5.csv (read by get_tracks_per_year)
  ibtracs_official_counts_by_year_1950_2024.csv  yearly official counts per basin over TRUTH_YEARS (the "truth" for the comparison)

Run: /mnt/share/code/mfiking/miniconda3/envs/climada_env/bin/python 00_create_era5_storm_counts.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

IBTRACS_PATH = Path("/ihme/homes/mfiking/climada/data/IBTrACS.ALL.v04r01.nc")
LAND_DIR = Path(__file__).resolve().parents[1] / "tc_risk_vendored" / "land"
OUT_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5")  # tc_risk/ is not group-writable

BASINS = ["AU", "EP", "NA", "NI", "SI", "SP", "WP"]
REF_YEARS = (1990, 2019)       # years averaged for the constant count
# Seasons kept in the yearly truth table. The IBTrACS file (created 2026-03-31) has 2025 storms still
# provisional (official WP wind not yet filled in, so WP 2025 counts 0) and the 2026 season ongoing.
TRUTH_YEARS = (1950, 2024)
WIND_THRESHOLD_KT = 34         # tropical storm strength

MODEL = "ERA5"
VARIANTS = ["deg1p0", "deg0p25"]   # one per ERA5 resolution (raw folders degree_1.0 and degree_0.25)
SCENARIO = "historical"
FIRST_YEAR, LAST_YEAR = 1950, 2025
MAX_PERIOD_YEARS = 5
METHOD = f"IBTrACSOfficialMean{REF_YEARS[0]}_{REF_YEARS[1]}"


def official_counts_by_year() -> pd.DataFrame:
    """Yearly count of official storms reaching WIND_THRESHOLD_KT, per tc_risk genesis basin."""
    ds = xr.open_dataset(IBTRACS_PATH)
    lifetime_max = np.nan_to_num(ds["wmo_wind"].values.astype(float), nan=-1).max(axis=1)
    storms = pd.DataFrame({
        "year": ds["season"].values.astype(int),
        "lat": ds["lat"].values[:, 0],
        "lon": ds["lon"].values[:, 0] % 360,
        "wind": lifetime_max,
    })
    storms["basin"] = None
    for basin in BASINS:
        mask = xr.open_dataset(LAND_DIR / f"{basin}.nc")
        var = list(mask.data_vars)[0]
        inside = mask[var].sel(lat=xr.DataArray(storms["lat"].values),
                               lon=xr.DataArray(storms["lon"].values), method="nearest").values > 0
        storms.loc[inside & storms["basin"].isna(), "basin"] = basin
    storms = storms.dropna(subset=["basin"])
    years = range(int(storms["year"].min()), int(storms["year"].max()) + 1)
    counts = (storms[storms["wind"] >= WIND_THRESHOLD_KT]
              .groupby(["year", "basin"]).size().unstack()
              .reindex(index=years, columns=BASINS).fillna(0).astype(int))
    counts.index.name = "year"
    return counts


def periods() -> list[tuple[int, int]]:
    return [(y, min(y + MAX_PERIOD_YEARS - 1, LAST_YEAR)) for y in range(FIRST_YEAR, LAST_YEAR + 1, MAX_PERIOD_YEARS)]


def write_new(df: pd.DataFrame, path: Path, **kwargs) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already exists; left as is")
    df.to_csv(path, **kwargs)
    print(f"Wrote {path} ({len(df)} rows)")


def main() -> None:
    counts = official_counts_by_year()
    ref = counts.loc[REF_YEARS[0]:REF_YEARS[1]]
    assert len(ref) == REF_YEARS[1] - REF_YEARS[0] + 1, "IBTrACS file does not cover the reference years"
    mean = ref.mean()
    mae = (ref - mean).abs().mean()   # mean absolute deviation of the yearly counts around the constant
    mean["GL"] = mean[BASINS].sum()
    mae["GL"] = (ref.sum(axis=1) - mean["GL"]).abs().mean()
    basins_gl = sorted(BASINS + ["GL"])

    bin_size = LAST_YEAR - FIRST_YEAR + 1   # one constant bin covering all years
    long_rows = []
    for variant in VARIANTS:
        for start, end in periods():
            for basin in basins_gl:
                long_rows.append({
                    "model": MODEL, "variant": variant, "scenario": SCENARIO, "method": METHOD,
                    "bin_idx": 0, "start_year": start, "end_year": end, "bin_size": bin_size,
                    "basin": basin, "mean_storms": round(float(mean[basin]), 3),
                    "int_storms": int(round(float(mean[basin]))), "mae": round(float(mae[basin]), 3),
                })
    long_df = pd.DataFrame(long_rows)

    keys = ["model", "variant", "scenario", "method", "bin_idx", "start_year", "end_year", "bin_size"]
    wide_df = long_df.pivot_table(index=keys, columns="basin", values=["mean_storms", "int_storms"], aggfunc="first")
    wide_df.columns = [f"{basin}_{'mean' if stat == 'mean_storms' else 'int'}" for stat, basin in wide_df.columns]
    wide_df = wide_df[[f"{b}_{s}" for b in basins_gl for s in ("mean", "int")]].reset_index()
    for b in basins_gl:
        wide_df[f"{b}_int"] = wide_df[f"{b}_int"].astype(int)
    wide_df = wide_df.sort_values(["variant", "start_year"], ascending=[False, True])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_new(long_df, OUT_DIR / f"era5_time_bins_max_bin_{MAX_PERIOD_YEARS}.csv", index=False)
    write_new(wide_df, OUT_DIR / f"era5_time_bins_wide_max_bin_{MAX_PERIOD_YEARS}.csv", index=False)
    truth = counts.loc[TRUTH_YEARS[0]:TRUTH_YEARS[1]]
    write_new(truth, OUT_DIR / f"ibtracs_official_counts_by_year_{TRUTH_YEARS[0]}_{TRUTH_YEARS[1]}.csv")

    print(f"\nConstant tracks_per_year ({REF_YEARS[0]}-{REF_YEARS[1]} official IBTrACS mean):")
    print(pd.DataFrame({"mean": mean.round(2), "int": mean.round().astype(int), "mae": mae.round(2)}).loc[basins_gl].T.to_string())
    print(f"IBTrACS seasons in file: {counts.index.min()}-{counts.index.max()}; truth table kept {TRUTH_YEARS[0]}-{TRUTH_YEARS[1]}")


if __name__ == "__main__":
    main()
