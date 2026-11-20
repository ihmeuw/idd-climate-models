import gdal_env  # noqa: F401  (sets GDAL_DATA/PROJ_DATA before rasterio is used)
import os
import argparse
import time
import traceback
from pathlib import Path
from typing import NamedTuple
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies

import xarray as xr  # type: ignore
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import rasterra as rt  # type: ignore

from scipy.interpolate import interp1d  # type: ignore
from affine import Affine  # type: ignore
from rasterra import RasterArray  # type: ignore

# Constants
ROOT_PATH = cfg.stage_root("stage1")
SAVE_ROOT = cfg.stage_root("stage2")

SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID
SAMPLE_NAME = "mean"
RELATIVE_RISKS = ["indirect_resp_draw", "indirect_cvd_draw"]
RES = 0.1  # stage 1 grid step and basin template resolution (degrees)

# Fixed impact duration per storm-affected pixel (20 days), as a year-fraction
# for the PAF formula: PAF = (RR - 1) / RR * (days / 365). Earlier versions
# built a per-storm raster of 20.0 inside the intensity footprint, resampled
# it to the template and divided it by 365 in float32; every pixel with RR > 0
# has a finite intensity >= the RR table's lowest wind speed (> 0), so it saw
# exactly float32(20) / 365. This constant is that same float32 value.
IMPACT_DAYS_FRACTION = np.float32(20.0) / np.float32(365.0)

##########################################
#          Helper Functions              #
##########################################

def normalize_dataset(ds: xr.Dataset) -> xr.Dataset:
    ds = ds.assign_coords(
        lon=(((ds.lon + 180) % 360) - 180)
    ).sortby("lon")

    return ds


def ensure_min_grid(
    da: "xr.DataArray | xr.Dataset",
    buffer_deg: float = 0.1,
) -> "xr.DataArray | xr.Dataset":
    """
    Pad a single-pixel lat/lon dimension with NaN neighbors so rasterization
    sees at least a 3-cell axis. Works for both DataArray and Dataset.
    """
    if da.lat.size == 1:
        c = float(da.lat.values[0])
        da = da.reindex(lat=[c-buffer_deg, c, c+buffer_deg], fill_value=np.nan)

    if da.lon.size == 1:
        c = float(da.lon.values[0])
        da = da.reindex(lon=[c-buffer_deg, c, c+buffer_deg], fill_value=np.nan)

    return da


def to_raster(
    ds: xr.DataArray,
    no_data_value: float | int,
    lat_col: str = "lat",
    lon_col: str = "lon",
    crs: str = "EPSG:4326",
    expected_res: float | None = None,
) -> rt.RasterArray:
    lat, lon = ds[lat_col].data, ds[lon_col].data

    dlat = (lat[1:] - lat[:-1]).mean()
    dlon = (lon[1:] - lon[:-1]).mean()

    # The affine transform assumes a regular grid at the stage 1 resolution,
    # so check the step itself, not just uniformity.
    if expected_res is not None:
        target_lat, target_lon = expected_res, expected_res
    else:
        target_lat, target_lon = abs(dlat), abs(dlon)
    if not (
        np.allclose(np.abs(np.diff(lat)), target_lat, atol=1e-6)
        and np.allclose(np.abs(np.diff(lon)), target_lon, atol=1e-6)
    ):
        raise ValueError(
            f"to_raster requires coords uniformly spaced at "
            f"{expected_res if expected_res is not None else 'a constant step'}; "
            f"got lat steps {np.unique(np.round(np.diff(lat), 6))}, "
            f"lon steps {np.unique(np.round(np.diff(lon), 6))}"
        )

    # 🔑 detect latitude direction
    lat_increasing = lat[1] > lat[0]

    if lat_increasing:
        # south → north → flip required
        data = ds.data[::-1]
        y_origin = lat[-1]
    else:
        # already north → south → no flip
        data = ds.data
        y_origin = lat[0]

    transform = Affine(
        a=dlon,
        b=0.0,
        c=lon[0],
        d=0.0,
        e=-abs(dlat),
        f=y_origin,
    )

    return rt.RasterArray(
        data=data,
        transform=transform,
        crs=crs,
        no_data_value=no_data_value,
    )

class RRInterpolator(NamedTuple):
    """Relative-risk interpolation context for one RR curve, built once per task."""
    interp: object       # interp1d callable over windspeed_ms -> RR
    min_ms: float        # lowest windspeed in the RR table (m/s)
    max_ms: float        # highest windspeed in the RR table (m/s)
    max_rr: float        # RR value at the highest windspeed (used as a cap)
    sample_name: str     # column name in rr_samples_df


def build_rr_interpolator(rr_samples_df: pd.DataFrame, sample_name: str) -> RRInterpolator:
    # The RR tables' windspeed column is already in m/s (25-125 kt in 5 kt steps, converted: 12.8611 ...
    # 64.3055), the unit of the CLIMADA intensity, so it is used as is. Converting it from knots again
    # (as before 2026-11-20) put each pixel on the RR for ~1.94x its wind.
    windspeed_ms = rr_samples_df["windspeed"].values
    rr_values = rr_samples_df[sample_name].values

    interp = interp1d(
        windspeed_ms,
        rr_values,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )

    return RRInterpolator(
        interp=interp,
        min_ms=float(windspeed_ms.min()),
        max_ms=float(windspeed_ms.max()),
        max_rr=float(rr_values[np.argmax(windspeed_ms)]),
        sample_name=sample_name,
    )


def rr_from_windspeed(windspeed_ms: np.ndarray, rr_ctx: RRInterpolator) -> np.ndarray:
    """
    Relative risk for windspeeds (m/s). Below the RR table's lowest windspeed
    (and NaN) -> 0, above its highest -> the table's max RR, linear in
    between. Same dtype as the input.
    """
    rr = np.zeros_like(windspeed_ms)

    above_max_mask = windspeed_ms > rr_ctx.max_ms
    interpolation_mask = (windspeed_ms >= rr_ctx.min_ms) & (windspeed_ms <= rr_ctx.max_ms)

    if np.any(above_max_mask):
        rr[above_max_mask] = rr_ctx.max_rr

    if np.any(interpolation_mask):
        rr[interpolation_mask] = rr_ctx.interp(windspeed_ms[interpolation_mask])

    return rr


def generate_basin_template_raster(
    year: int | str,
    basin: str,
    res: float = RES,
):
    # read in summary extent of all storms in the basin-year
    summary_file = (
        ROOT_PATH
        / SOURCE_ID
        / VARIANT_LABEL
        / EXPERIMENT_ID
        / str(year)
        / basin
        / "storm_extent_summary.csv"
    )

    if not summary_file.exists():
        raise FileNotFoundError(f"Storm extent summary not found: {summary_file}")

    extent_df = pd.read_csv(summary_file)

    # get min/max lat/lon across all storms
    lon_min = extent_df["lon_min"].min()
    lon_max = extent_df["lon_max"].max()
    lat_min = extent_df["lat_min"].min()
    lat_max = extent_df["lat_max"].max()

    # generate template raster
    # --- Normalize NA basin to -180 → 180 ---
    if basin == "NA":
        lon_min = ((lon_min + 180) % 360) - 180
        lon_max = ((lon_max + 180) % 360) - 180

        # ensure monotonic bounds
        if lon_max <= lon_min:
            lon_max += 360


    # Number of rows/cols
    n_cols = int(np.ceil((lon_max - lon_min) / res))
    n_rows = int(np.ceil((lat_max - lat_min) / res))

    # Create empty data array
    data = np.zeros((n_rows, n_cols), dtype=np.float32)

    # Create affine transform: from array index (col,row) to geographic coords
    # Affine: (scale_x, 0, x_min, 0, scale_y, y_max)
    # scale_y is negative because row index increases downward
    transform = Affine(res, 0, lon_min, 0, -res, lat_max)

    # Wrap as RasterArray
    raster = RasterArray(data=data,
                         transform=transform,
                         crs="EPSG:4326",
                         no_data_value=np.nan
                         )
    return raster

##########################################
#             Read in Data               #
##########################################
def load_relative_risk_df(relative_risk: str,root: Path = Path("/mnt/team/rapidresponse/pub/tropical-storms/data/relative_risk_samples/")):

    if relative_risk == "indirect_resp_draw":
        return pd.read_csv(root / "rd_rr_samples.csv")
    if relative_risk == "indirect_cvd_draw":
        return pd.read_csv(root / "cvd_rr_samples.csv")
    raise ValueError(f"Unknown relative_risk {relative_risk!r}; expected one of {RELATIVE_RISKS}")


##########################################
#         Ibtracs NC Files Functions    #
##########################################
def get_ibtracs_intensity_dir(
    source_id: str,
    variant_label: str,
    experiment_id: str,
    year: str | int,
    basin: str,
    root: Path = ROOT_PATH,
):
    dir_path = root / source_id / variant_label / experiment_id / str(year) / basin / "intensity"
    return dir_path


def save_raster(
    raster_data: np.ndarray,
    template_raster: rt.RasterArray,
    source_id: str,
    variant_label: str,
    relative_risk: str,
    experiment_id: str,
    basin: str,
    year: int,
    save_root: Path = SAVE_ROOT,
    max_retries: int = 3,
    retry_delay: float = 1.0,
):
    """
    Generic function to save raster data as GeoTIFF, with retries.

    Parameters
    ----------
    raster_data : np.ndarray
        2D array to save.
    template_raster : rt.RasterArray
        Raster template to copy CRS, transform, and no_data_value.

    """
    raster_data = raster_data.astype(np.float32)

    save_dir = save_root / source_id / variant_label / experiment_id / str(year) / basin / "raw_paf"
    save_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"draw_mean_raw_paf_{relative_risk}_{basin}_{source_id}_"
        f"{experiment_id}_{variant_label}_{year}.tif"
    )
    save_path = save_dir / filename

    raster_array = rt.RasterArray(
        data=raster_data,
        transform=template_raster.transform,
        crs=template_raster.crs,
        no_data_value=template_raster.no_data_value,
    )

    # Retry loop for robust saving
    for attempt in range(max_retries):
        try:
            raster_array.to_file(
                save_path,
                driver="GTiff",
                compress="deflate",
                predictor=3,
                tiled=True,
                blockxsize=256,
                blockysize=256,
            )
            print(f"Saved raw_paf raster as TIFF: {save_path}")
            break
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"⚠️ Save failed for {save_path}, retrying in {retry_delay}s ({attempt+1}/{max_retries})...")
                time.sleep(retry_delay)
            else:
                raise RuntimeError(f"Failed to save {save_path} after {max_retries} attempts") from e

    # tight chmod on the saved file + its parent dir (was a recursive walk
    # of the entire year/basin tree, which got expensive across many saves).
    os.chmod(save_path, 0o775)
    os.chmod(save_dir, 0o775)

def _is_valid_raster(path: Path) -> bool:
    try:
        _ = rt.load_raster(path)
        return True
    except Exception:
        return False


def check_if_draw_complete(
    source_id: str,
    variant_label: str,
    experiment_id: str,
    year: str | int,
    basin: str,
    relative_risk: str,
    save_root: Path = SAVE_ROOT,
):
    """
    Check if the expected output raster for one cause already exists.

    Returns True if it is present and loads, False otherwise (an invalid file
    is deleted so it gets recomputed).
    """

    save_dir = save_root / source_id / variant_label / experiment_id / str(year) / basin / "raw_paf"
    filename = (
        f"draw_mean_raw_paf_{relative_risk}_{basin}_{source_id}_"
        f"{experiment_id}_{variant_label}_{year}.tif"
    )
    save_path = save_dir / filename
    if not save_path.exists():
        return False

    # No size cutoff: a basin-year with one small storm gives a valid ~790-byte
    # TIF (e.g. EP 1974, 2005), which a 1 KB cutoff deleted on every run.
    if save_path.stat().st_size == 0:
        save_path.unlink(missing_ok=True)
        print(f"⚠️ Found invalid raster (empty file): {save_path}. Deleting and marking draw as incomplete.")
        return False

    if not _is_valid_raster(save_path):
        save_path.unlink(missing_ok=True)
        print(f"⚠️ Found invalid raster (failed to load): {save_path}. Deleting and marking draw as incomplete.")
        return False

    return True
##########################################
#          Main Stage 2 Function         #
##########################################

def add_storm_paf(
    totals: list[np.ndarray],
    storm_ds: xr.Dataset,
    rr_ctxs: list[RRInterpolator],
    template_raster: rt.RasterArray,
) -> None:
    """Add one storm's raw PAF to each cause's basin-year sum (in place).

    The storm's intensity is resampled to the basin grid once and each cause's
    RR curve is applied there. RR is computed pixel by pixel and the resample
    is nearest-neighbour, so this equals resampling each cause's RR raster
    (the earlier per-cause code).
    """
    intensity = to_raster(
        ds=storm_ds["intensity"],
        no_data_value=np.nan,
        lat_col="lat",
        lon_col="lon",
        crs="EPSG:4326",
        expected_res=template_raster.transform.a,
    ).resample_to(target=template_raster, resampling="nearest")._ndarray

    # Work in the window that holds the storm's footprint.
    finite = np.isfinite(intensity)
    if not finite.any():
        return
    rows = np.flatnonzero(finite.any(axis=1))
    cols = np.flatnonzero(finite.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    windspeed = intensity[r0:r1, c0:c1]

    for total, rr_ctx in zip(totals, rr_ctxs):
        rr = rr_from_windspeed(windspeed, rr_ctx)
        # Pixels with a positive RR contribute; NaN windspeeds have RR 0.
        mask = rr > 0
        if mask.any():
            total[r0:r1, c0:c1][mask] += (rr[mask] - 1) / rr[mask] * IMPACT_DAYS_FRACTION


def process_ibtracs(
    year: str | int,
    basin: str,
    template_raster: rt.RasterArray,
    rr_ctxs: list[RRInterpolator],
) -> tuple[list[np.ndarray] | None, list[str]]:
    """Sum the raw PAF of every storm of the basin-year, once per RR curve.

    Each storm file is read once and applied to every curve. Returns
    (sums, failed storm ids); sums is None when there are no storm files.
    """
    intensity_dir = get_ibtracs_intensity_dir(
        source_id=SOURCE_ID,
        variant_label=VARIANT_LABEL,
        experiment_id=EXPERIMENT_ID,
        year=year,
        basin=basin,
    )

    # Directory order (not sorted): the delivered outputs were summed in this
    # order, and float32 sums of overlapping storms depend on it.
    storm_paths_in_year = (
        list(intensity_dir.glob("*.nc")) if intensity_dir.exists() else []
    )

    if not storm_paths_in_year:
        print(f"⚠️ No intensity .nc files found for basin {basin}, year {year}.")
        return None, []

    sums = [np.zeros_like(template_raster._ndarray, dtype=np.float32) for _ in rr_ctxs]
    failures: list[str] = []

    for storm_path in storm_paths_in_year:
        storm_id = storm_path.name  # fallback identifier if the open fails
        try:
            # Read the file once, eagerly, and close it.
            with xr.open_dataset(storm_path) as raw:
                storm_ds = ensure_min_grid(raw.load())
            storm_id = storm_ds.attrs.get("storm_id", storm_path.name)

            # normalize dataset if basin = NA
            if basin == "NA":
                storm_ds = normalize_dataset(storm_ds)

            add_storm_paf(sums, storm_ds, rr_ctxs, template_raster)
        except Exception as e:
            print(
                f"❌ Storm {storm_id} failed in basin {basin}, year {year}: "
                f"{type(e).__name__}: {e}"
            )
            traceback.print_exc()
            failures.append(str(storm_id))

    print(f"Completed calculation for basin {basin}, year {year} ({len(storm_paths_in_year)} storms)")
    return sums, failures

def check_storm_outputs_exist(year: str | int, basin: str, root: Path = ROOT_PATH) -> bool:
    try:
        intensity_dir = get_ibtracs_intensity_dir(
            source_id=SOURCE_ID,
            variant_label=VARIANT_LABEL,
            experiment_id=EXPERIMENT_ID,
            year=year,
            basin=basin,
            root=root,
        )
        return any(intensity_dir.glob("*.nc"))
    except Exception as e:
        print(f"Error checking storm outputs for year {year}, basin {basin}: {e}")
        return False

def main(
    year: str | int,
    basin: str,
    relative_risks: list[str] = RELATIVE_RISKS,
    sample_name: str = SAMPLE_NAME,
    save_root: Path = SAVE_ROOT,
):
    # check if year and basin have storm outputs
    if not check_storm_outputs_exist(year, basin):
        print(f"⚠️ No storm outputs found for basin {basin}, year {year}. Skipping processing.")
        return

    # only the causes whose raster is missing (or invalid) are computed
    todo = [
        rr for rr in relative_risks
        if not check_if_draw_complete(
            source_id=SOURCE_ID,
            variant_label=VARIANT_LABEL,
            experiment_id=EXPERIMENT_ID,
            year=year,
            basin=basin,
            relative_risk=rr,
            save_root=save_root,
        )
    ]
    if not todo:
        print("✅ Output rasters already exist. Skipping processing.")
        return
    print(f"Computing {todo} for basin {basin}, year {year}")

    # Generate basin-wide template raster once
    template_raster = generate_basin_template_raster(year, basin, res=RES)
    rr_ctxs = [build_rr_interpolator(load_relative_risk_df(rr), sample_name) for rr in todo]

    sums, failures = process_ibtracs(
        year=year,
        basin=basin,
        template_raster=template_raster,
        rr_ctxs=rr_ctxs,
    )

    if sums is None:
        print(f"⚠️ Year PAF is None for basin {basin}, year {year}. Skipping saving.")
        return

    if failures:
        # Nothing is saved: a raster missing a storm would count as complete.
        # Non-zero exit so Jobmon marks the task failed and retries it.
        print(f"❌ {len(failures)} storm(s) failed in basin {basin}, year {year}; nothing saved: {failures}")
        raise SystemExit(1)

    for relative_risk, total in zip(todo, sums):
        save_raster(
            raster_data=total,
            template_raster=template_raster,
            source_id=SOURCE_ID,
            variant_label=VARIANT_LABEL,
            experiment_id=EXPERIMENT_ID,
            relative_risk=relative_risk,
            basin=basin,
            year=int(year),
            save_root=save_root,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="IBTrACS CLIMADA stage 2: raw PAF rasters of one basin-year (both causes by default)"
    )
    parser.add_argument("--year", type=str, required=True, help="Year")
    parser.add_argument("--basin", type=str, required=True, help="Basin")
    parser.add_argument("--relative_risk", action="append", choices=RELATIVE_RISKS, default=None,
                        help="only this cause (repeatable); default both")
    args = parser.parse_args()

    main(
        year=args.year,
        basin=args.basin,
        relative_risks=args.relative_risk or RELATIVE_RISKS,
        sample_name=SAMPLE_NAME,
    )
