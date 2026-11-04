"""
Yearly storm counts for the ERA5 tc_risk run with all-agency IBTrACS counts and one-year periods.

Each year gets its own count per basin, so tc_risk makes that year's observed number of storms and ERA5
supplies the tracks and intensities. Official-first, all agencies, each on its own wind scale:
  - a storm's wind is the official agency's (IBTrACS wmo_wind) wherever the official agency recorded a
    wind for it; otherwise the highest wind any other agency recorded (native averaging, not rescaled)
  - the storm counts if that lifetime max wind is >= 34 kt
  - basin = tc_risk genesis basin of the first track point (tc_risk_vendored/land/<basin>.nc masks)
  - year = calendar year of the first track point (tc_risk counts storms by calendar year, also in the
    southern basins, where IBTrACS seasons run July-June)
Not CLIMADA's loader: its 10-min -> 1-min conversion for JMA lowers weak storms below 34 kt (WP 2022:
18 storms vs 25 official). Where the official agency is complete (most basins from about 1980) the
counts equal official counts; before that, other agencies fill the gaps. Storms tracked only by JTWC
are counted on its 1-minute scale. Zero counts are kept (e.g. SP in the early 1950s).

Writes (create-only; an existing file is left as is) to OUT_DIR:
  ibtracs_all_agency_counts_by_year_<first>_<last>.csv   year x basin counts
  era5_ibtracs_all_agency_time_bins_1yr.csv              long format, one-year periods (orchestrator)
  era5_ibtracs_all_agency_time_bins_wide_1yr.csv         wide format (get_tracks_per_year)

Run: python 00_create_era5_ibtracs_all_agency_counts.py   (any env with xarray/pandas)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

IBTRACS_PATH = Path("/ihme/homes/mfiking/climada/data/IBTrACS.ALL.v04r01.nc")  # created 2026-03-31
LAND_DIR = Path(__file__).resolve().parents[1] / "tc_risk_vendored" / "land"
OUT_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5")
BASINS = ["AU", "EP", "NA", "NI", "SI", "SP", "WP"]
FIRST_YEAR, LAST_YEAR = 1950, 2025
WIND_THRESHOLD_KT = 34
MODEL, SCENARIO, VARIANTS = "ERA5", "historical", ["deg1p0"]
METHOD = "IBTrACSOfficialFirstAllAgencyYearly"
NAME = "era5_ibtracs_all_agency"


def all_agency_counts() -> pd.DataFrame:
    ds = xr.open_dataset(IBTRACS_PATH)
    # Seasons FIRST_YEAR..LAST_YEAR+1 so southern storms forming July-December LAST_YEAR are included
    ds = ds.isel(storm=np.where((ds["season"].values >= FIRST_YEAR) & (ds["season"].values <= LAST_YEAR + 1))[0])

    def lifetime_max(values):
        return np.nan_to_num(values.astype(float), nan=-1).max(axis=1)

    official = lifetime_max(ds["wmo_wind"].values)
    others = np.full(ds.sizes["storm"], -1.0)
    for v in ds.data_vars:
        if v.endswith("_wind") and v != "wmo_wind" and ds[v].ndim == 2:
            others = np.fmax(others, lifetime_max(ds[v].values))
    wind = np.where(official >= 0, official, others)
    storms = pd.DataFrame({
        "year": pd.to_datetime(ds["time"].values[:, 0]).year,
        "lat": ds["lat"].values[:, 0], "lon": ds["lon"].values[:, 0] % 360,
        "vmax_kt": wind, "source": np.where(official >= 0, "official", "other"),
    })
    storms["basin"] = None
    for basin in BASINS:
        mask = xr.open_dataset(LAND_DIR / f"{basin}.nc")
        var = list(mask.data_vars)[0]
        inside = mask[var].sel(lat=xr.DataArray(storms["lat"].values),
                               lon=xr.DataArray(storms["lon"].values), method="nearest").values > 0
        storms.loc[inside & storms["basin"].isna(), "basin"] = basin
    storms = storms.dropna(subset=["basin"])
    storms = storms[(storms["year"] >= FIRST_YEAR) & (storms["year"] <= LAST_YEAR)]
    counted = storms[storms["vmax_kt"] >= WIND_THRESHOLD_KT]
    counts = (counted.groupby(["year", "basin"]).size().unstack()
              .reindex(index=range(FIRST_YEAR, LAST_YEAR + 1), columns=BASINS).fillna(0).astype(int))
    counts.index.name = "year"
    other_share = (counted.assign(other=counted["source"] == "other")
                   .groupby([(counted["year"] // 10) * 10, "basin"])["other"].mean().unstack() * 100)
    return counts, other_share


def write_new(df, path, **kwargs):
    if path.exists():
        raise FileExistsError(f"{path} already exists; left as is")
    df.to_csv(path, **kwargs)
    print(f"Wrote {path} ({len(df)} rows)")


def main():
    counts, other_share = all_agency_counts()
    counts["GL"] = counts[BASINS].sum(axis=1)
    basins_gl = sorted(BASINS + ["GL"])
    long_rows = []
    for variant in VARIANTS:
        for year in counts.index:
            for basin in basins_gl:
                n = int(counts.loc[year, basin])
                long_rows.append({"model": MODEL, "variant": variant, "scenario": SCENARIO, "method": METHOD,
                                  "bin_idx": year - FIRST_YEAR, "start_year": year, "end_year": year, "bin_size": 1,
                                  "basin": basin, "mean_storms": float(n), "int_storms": n, "mae": 0.0})
    long_df = pd.DataFrame(long_rows)
    keys = ["model", "variant", "scenario", "method", "bin_idx", "start_year", "end_year", "bin_size"]
    wide_df = long_df.pivot_table(index=keys, columns="basin", values=["mean_storms", "int_storms"], aggfunc="first")
    wide_df.columns = [f"{b}_{'mean' if s == 'mean_storms' else 'int'}" for s, b in wide_df.columns]
    wide_df = wide_df[[f"{b}_{s}" for b in basins_gl for s in ("mean", "int")]].reset_index()
    for b in basins_gl:
        wide_df[f"{b}_int"] = wide_df[f"{b}_int"].astype(int)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_new(counts, OUT_DIR / f"ibtracs_all_agency_counts_by_year_{FIRST_YEAR}_{LAST_YEAR}.csv")
    write_new(long_df, OUT_DIR / f"{NAME}_time_bins_1yr.csv", index=False)
    write_new(wide_df, OUT_DIR / f"{NAME}_time_bins_wide_1yr.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nMean storms per year by decade:")
    print(counts.groupby((counts.index // 10) * 10).mean().round(1).to_string())
    print("\nShare of counted storms using another agency's wind (%), by decade:")
    print(other_share.reindex(columns=BASINS).round(0).to_string())
    print("\nYears with 0 storms:", {b: counts.index[counts[b] == 0].tolist() for b in BASINS if (counts[b] == 0).any()})


if __name__ == "__main__":
    main()
