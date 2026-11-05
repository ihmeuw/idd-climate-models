import gdal_env  # noqa: F401  (sets GDAL_DATA/PROJ_DATA before rasterio is used)
from pathlib import Path
import numpy as np  # type: ignore
import functools
import os
import rasterra as rt  # type: ignore
import pandas as pd  # type: ignore
from rasterio.features import shapes  # type: ignore
from rasterio.errors import WindowError  # type: ignore
import geopandas as gpd  # type: ignore
import argparse
import traceback
from rra_tools.parallel import run_parallel  # type: ignore
import shapely  # type: ignore
import shapely.affinity  # type: ignore
from shapely.geometry import (
    box,
    shape,
    Polygon,
    MultiPolygon,
    GeometryCollection,
    LineString,
)  # type: ignore
from shapely.ops import split, unary_union  # type: ignore
import pyarrow.parquet as pq  # type: ignore
from rasterra import RasterArray  # type: ignore

parser = argparse.ArgumentParser(
    description="CLIMADA stage 3: per-admin PAF parquets for every storm draw x cause of one combo"
)
parser.add_argument("--source_id", type=str, required=True, help="Source Id")
parser.add_argument("--variant_label", type=str, required=True, help="Variant Label")
parser.add_argument("--experiment_id", type=str, required=True, help="Experiment Id")
parser.add_argument("--batch_year", type=str, required=True, help="Batch Year")
parser.add_argument("--basin", type=str, required=True, help="Basin")
parser.add_argument("--year", type=int, default=None, help="Only this year of batch_year (default: all)")
parser.add_argument("--num_cores", type=int, required=True, help="Years processed in parallel")
parser.add_argument("--admin_level", type=int, required=False, default=0, choices=[0, 1], help="Admin level (0 or 1)")
parser.add_argument("--storm_draws", type=str, default=None,
                    help="Only storm draws A-B (inclusive storm draw numbers), e.g. 1-25 (default: every storm draw of the combo)")

# Parse arguments (module level: the admin level sets the paths below)
args = parser.parse_args()
admin_level = args.admin_level


import source_config as src  # CLIMADA_SOURCE: cmip6 (default) or era5

# Constants
PAF_ROOT = src.out("stage2_v3")
GRIDED_POP_PATH = Path("/mnt/team/rapidresponse/pub/population-model/results/2026_05_16/")
POP_TOTALS_PATH = src.POP_TOTALS_PATH
STORM_DRAW_TABLE_PATH = src.STORM_DRAW_TABLE_PATH
# Causes in storm_draw_table.csv; each storm draw has one RR sample per cause.
RELATIVE_RISKS = ["indirect_resp_draw", "indirect_cvd_draw"]
ANTIMERIDIAN = LineString([(180, -90), (180, 90)])

_SHP_ROOT = Path("/mnt/team/rapidresponse/pub/tropical-storms/data/global_shapefile")

if admin_level == 0:
    SAVE_ROOT = src.out("stage3_v3_admin0")
    GDF_PATH = _SHP_ROOT / "global_WGS84_admin0.parquet"
    SHP_ROOT_NORMALIZED = _SHP_ROOT / "global_WGS84_admin0_normalized.parquet"
elif admin_level == 1:
    SAVE_ROOT = src.out("stage3_v3_admin1")
    GDF_PATH = _SHP_ROOT / "global_WGS84_admin1_0_360.parquet"
    # admin1 is already FHS-filtered so no special-region merging is needed.
    # For NA basin the 0-360 file is normalized to -180..180 at load time.
    SHP_ROOT_NORMALIZED = _SHP_ROOT / "global_WGS84_admin1_0_360.parquet"
else:
    raise ValueError(f"admin_level must be 0 or 1, got {admin_level!r}")

##############################
#     Helper Functions       #
##############################
def to_pm180(geom):
    """Translate a 0-360 geometry lying entirely east of 180 back to -180..180.

    Used before reprojecting a piece's bbox to CEA: pyproj maps lon 180 to
    +20,037 km but lon 181 to about -19,900 km, so a piece spanning 180..182
    would otherwise yield a globe-wide (40,075 km) population window.
    """
    if geom.is_empty or geom.bounds[0] < 180:
        return geom
    return shapely.affinity.translate(geom, xoff=-360)


def normalize_geom_to_0_360(geom):
    """Shift WGS84 geometry from -180–180 to 0–360 for clipping against 0–360 raster."""
    def shift_x(x, y, _z=None):
        return x + 360 if x < 0 else x, y
    return shapely.ops.transform(shift_x, geom)

_WEST_OF_180 = box(-360, -90, 180, 90)
_EAST_OF_180 = box(180, -90, 540, 90)


def normalize_longitudes(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Move 0-360 geometries to -180..180.

    Geometries entirely east of 180 are translated by -360. Geometries that
    straddle 180 (e.g. Russia's Chukotka ring, Antarctica) are cut at 180
    first and only the eastern part is translated; shifting vertex-by-vertex
    would instead turn such a ring into an invalid shape spanning 360°.
    """
    def shift_geom(geom):
        if geom is None or geom.is_empty:
            return geom
        minx, _, maxx, _ = geom.bounds
        if maxx <= 180:
            return geom
        if minx >= 180:
            return shapely.affinity.translate(geom, xoff=-360)
        west = geom.intersection(_WEST_OF_180)
        east = shapely.affinity.translate(geom.intersection(_EAST_OF_180), xoff=-360)
        return _polygonize(unary_union([west, east]))
    gdf = gdf.copy()
    gdf["geometry"] = gdf["geometry"].apply(shift_geom)
    return gdf

def subset_affected_area(
    rr_raster: rt.RasterArray,
    threshold: float = 0.0,
) -> rt.RasterArray:
    """
    Subset a RasterArray to the minimal bounding box where RR > threshold.

    If no pixels exceed the threshold, the original raster is returned.

    Parameters
    ----------
    rr_raster : RasterArray
        Storm relative risk raster.
    threshold : float
        Threshold defining affected pixels.

    Returns
    -------
    RasterArray
        Subset raster clipped to affected area, or original raster if none affected.
    """
    data = np.asarray(rr_raster.data)

    mask = np.isfinite(data) & (data > threshold)
    if not np.any(mask):
        # No affected pixels → return original raster
        print("[INFO] subset_affected_area: no pixels above threshold, returning original raster")
        return rr_raster

    rows, cols = np.where(mask)

    transform = rr_raster.transform
    a, _b, c, _d, e, f = transform[:6]

    # Pixel → coordinate conversion
    xmin = c + cols.min() * a
    xmax = c + (cols.max() + 1) * a
    ymax = f + rows.min() * e
    ymin = f + (rows.max() + 1) * e

    # Build geometry
    geom = box(xmin, ymin, xmax, ymax)
    gdf = gpd.GeoDataFrame(geometry=[geom], crs=rr_raster.crs)

    # Clip raster to affected area
    return rr_raster.clip(gdf)

def reproject_shapefile_to_equal_area(intersected_shapes):
    # --- Normalize longitudes if crossing antimeridian ---
    maxx = intersected_shapes.geometry.bounds.maxx.max()
    if maxx > 180:
        intersected_shapes = normalize_longitudes(intersected_shapes)

    # Reproject shapes to equal-area CRS (cheap, vector-only).
    intersected_shapes = intersected_shapes.to_crs("ESRI:54034")

    intersected_shapes["geometry"] = intersected_shapes.geometry.apply(_polygonize)
    return intersected_shapes


##############################
#     Load Raw PAF Raster    #
##############################
def load_raw_paf_raster(
    storm_draw: str,
    source_id: str,
    variant_label: str,
    sample_name: str,
    relative_risk: str,
    experiment_id: str,
    batch_year: str,
    basin: str,
    year: int,
    metric: str = "raw_paf",
    paf_root: Path = PAF_ROOT,
):
    year = str(year)
    root_dir = paf_root / storm_draw / source_id / variant_label / experiment_id / batch_year / year / basin / metric
    start_year, end_year = batch_year.split("-")

    filename = (
        f"draw_mean_{metric}_{storm_draw}_{relative_risk}_{sample_name}_{basin}_{source_id}_"
        f"{experiment_id}_{variant_label}_{start_year}01_{end_year}12_{year}.tif"
    )

    paf_path = root_dir / filename
    if not paf_path.exists():
        raise FileNotFoundError(f"PAF raster not found: {paf_path}")
    
    raw_paf_raster = rt.load_raster(paf_path)

    return raw_paf_raster

def clean_paf_raster(raw_paf_raster):

    # Ensure float32 and operate directly on raster array
    raw_paf_raster._ndarray = raw_paf_raster._ndarray.astype(np.float32, copy=False)

    # Convert 0 → NaN in-place
    raw_paf_raster._ndarray[raw_paf_raster._ndarray == 0] = np.nan

    raw_paf_raster = subset_affected_area(raw_paf_raster)

    return raw_paf_raster

##########################################
#           Load Shapefile               #
##########################################

# The loaders below are cached per process: callers only filter or clip the
# returned frames (which copies), never modify them. `main` loads them before
# the per-year workers fork, so the workers reuse them instead of each reading
# the files again.
@functools.lru_cache(maxsize=1)
def load_shapefiles():
    shapefile=gpd.read_parquet(GDF_PATH)

    return shapefile

@functools.lru_cache(maxsize=1)
def load_shapefiles_normalized(
    shapefile_root: Path = SHP_ROOT_NORMALIZED,
) -> gpd.GeoDataFrame:
    """Load NA-basin admin shapes. For admin0 this is a pre-normalized parquet
    (-180..180, special regions merged). For admin1 the 0-360 parquet is used
    and lon-normalized here so it matches the NA PAF raster convention."""
    gdf = gpd.read_parquet(shapefile_root)
    if admin_level == 1:
        gdf = normalize_longitudes(gdf)
    return gdf
##########################################
#           Load Population              #
##########################################
@functools.lru_cache(maxsize=1)
def load_population_dataframe():
    pop_df = pd.read_parquet(POP_TOTALS_PATH)

    return pop_df

def get_population_total(pop_df: pd.DataFrame, year: int, admin_id: int):

    subset = pop_df[
        (pop_df["year_id"] == year) &
        (pop_df["location_id"] == admin_id) &
        (pop_df["age_group_id"] == 22) &
        (pop_df["sex_id"] == 3)
    ]

    if subset.empty:
        return 1.0, True  # sentinel population but explicitly flagged

    if len(subset) > 1:
        raise ValueError(
            f"Multiple population rows found for admin_id={admin_id}, year={year}"
        )

    return subset["population"].item(), False

#######################################
#      Read in Gridded Population     #
#######################################


def load_in_gridded_population(year: int | str, meters: int | str, bounds: tuple | None = None):
    pop_path = GRIDED_POP_PATH
    
    if bounds is None:
        pop_raster = rt.load_raster(pop_path / f"world_cylindrical_{meters}" / f"{year}q1.tif")
        return pop_raster
    else:
        pop_raster = rt.load_raster(pop_path / f"world_cylindrical_{meters}" / f"{year}q1.tif", 
                                bounds=bounds)
    
    return pop_raster


##########################################
#     Intersect Shapefiles with data     #
##########################################
def _polygonize(geom):
    if geom is None:
        return None

    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom

    if isinstance(geom, GeometryCollection):
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon))]
        if not polys:
            return None
        return unary_union(polys)

    return None


def intersect_shapefile_with_raster(
    shapefile_gdf: gpd.GeoDataFrame,
    rr_raster,  # RasterArray
    buffer_degrees: float = 0.0,
) -> gpd.GeoDataFrame:
    """
    Find shapefile features that intersect areas with RR > 0 in a raster.

    Parameters
    ----------
    shapefile_gdf : geopandas.GeoDataFrame
        Input polygons
    rr_raster : RasterArray
        Relative risk raster (GeoTIFF-derived)
    buffer_degrees : float, optional
        Optional buffer applied to RR mask geometry (degrees)

    Returns
    -------
    geopandas.GeoDataFrame
        Subset of shapefile intersecting RR>0 areas
    """


    # compute raster bounds
    height, width = rr_raster._ndarray.shape
    transform = rr_raster.transform
    xmin, ymin = transform * (0, height)
    xmax, ymax = transform * (width, 0)
    raster_bbox = box(xmin, ymin, xmax, ymax)
    shapefile_gdf = shapefile_gdf.clip(raster_bbox)

    shapefile_gdf["geometry"] = shapefile_gdf.geometry.apply(_polygonize)
    shapefile_gdf = shapefile_gdf.dropna(subset=["geometry"]).reset_index(drop=True)
    # ------------------------------
    # 1. Build RR>0 mask
    # ------------------------------
    rr_data = rr_raster._ndarray
    mask = rr_data > 0 # we already converted 0s to nans, so > 0 excludes all nans

    if not mask.any():
        print("⚠️ No nonzero RR pixels found")
        return shapefile_gdf.iloc[0:0].copy()

    # ------------------------------
    # 2. Convert mask → polygons
    # ------------------------------
    shapes_gen = shapes(
        mask.astype(np.uint8),
        transform=rr_raster.transform,
    )

    geometries = [
        shape(geom).buffer(0) for geom, value in shapes_gen if value == 1
    ]

    rr_geom = unary_union(geometries)

    if isinstance(rr_geom, GeometryCollection):
        polys = [g for g in rr_geom.geoms if isinstance(g, (Polygon, MultiPolygon))]
        rr_geom = unary_union(polys)

    if buffer_degrees > 0:
        rr_geom = rr_geom.buffer(buffer_degrees)

    rr_gdf = gpd.GeoDataFrame(geometry=[rr_geom], crs=rr_raster.crs)

    # ------------------------------
    # 3. CRS alignment
    # ------------------------------
    if shapefile_gdf.crs != rr_gdf.crs:
        shapefile_gdf = shapefile_gdf.to_crs(rr_gdf.crs)

    # ------------------------------
    # 4. Spatial intersection
    # ------------------------------
    intersected = shapefile_gdf[
        shapefile_gdf.intersects(rr_geom)
    ].copy().reset_index(drop=True)

    print(
        f"Found {len(intersected)} shapefile features intersecting RR raster"
    )

    return intersected



##########################################
#            Save Functions              #
##########################################
def _year_paf_path(
    storm_draw: str,
    source_id: str,
    variant_label: str,
    sample_name: str,
    relative_risk: str,
    experiment_id: str,
    batch_year: str,
    year: int,
    basin: str,
    save_root: Path = SAVE_ROOT,
) -> Path:
    """Path to one year's PAF parquet. The launcher's `_stage3_paf_path` must match."""
    start_year, end_year = batch_year.split("-")
    return (
        save_root / storm_draw / source_id / variant_label / experiment_id
        / batch_year / basin / str(year) / "paf_df"
        / (
            f"paf_{storm_draw}_{relative_risk}_{sample_name}_{basin}_"
            f"{source_id}_{experiment_id}_{variant_label}_{start_year}01_{end_year}12_{year}.parquet"
        )
    )


def _no_intersection_marker_path(paf_path: Path) -> Path:
    """Written instead of the parquet when no admin intersects the year's PAF
    raster, so the year counts as complete without a parquet (anything that
    globs *.parquet still sees no file for that year, as before)."""
    return paf_path.with_suffix(".no_intersection")


def save_batch_paf_dataframe(
    paf_df: pd.DataFrame,
    storm_draw: str,
    source_id: str,
    variant_label: str,
    sample_name: str,
    relative_risk: str,
    experiment_id: str,
    batch_year: str,
    year: int,
    basin: str,
    save_root: Path = SAVE_ROOT,
):
    """
    Save batch-year population-weighted PAF dataframe.

    Expected paf_df columns (minimum):
        - location_id
        - year
        - total_population
        - population_weighted_paf
    """
    save_path = _year_paf_path(
        storm_draw, source_id, variant_label, sample_name, relative_risk,
        experiment_id, batch_year, year, basin, save_root,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Optional: enforce consistent column order
    preferred_cols = [
        "storm_draw",
        "location_id",
        "year",
        "total_population",
        "population_weighted_paf",
    ]
    existing_cols = [c for c in preferred_cols if c in paf_df.columns]
    other_cols = [c for c in paf_df.columns if c not in existing_cols]
    paf_df = paf_df[existing_cols + other_cols]

    paf_df.to_parquet(save_path, index=False)
    print(f"Saved batch-year PAF dataframe: {save_path}")

    # Set permissions on the file we just wrote and its parent so the group
    # can read + traverse. Wrapped because a chmod failure shouldn't
    # invalidate a successful parquet write.
    try:
        os.chmod(save_path, 0o775)
        os.chmod(save_path.parent, 0o775)
    except Exception as e:
        print(f"⚠️ Could not set permissions for {save_path}: {e}")


def check_if_year_complete(
    storm_draw: str,
    source_id: str,
    variant_label: str,
    sample_name: str,
    relative_risk: str,
    experiment_id: str,
    batch_year: str,
    year: int,
    basin: str,
    save_root: Path = SAVE_ROOT,
) -> bool:
    """Return True if the yearly PAF Parquet exists and is valid, or the year
    has a no-intersection marker.

    Returns False if missing, empty, zero-byte, or corrupt.
    """
    save_path = _year_paf_path(
        storm_draw, source_id, variant_label, sample_name, relative_risk,
        experiment_id, batch_year, year, basin, save_root,
    )

    # 0. No admin intersects this year's raster: complete without a parquet.
    if _no_intersection_marker_path(save_path).exists():
        return True

    # 1. File must exist
    if not save_path.exists():
        return False

    # 2. File must not be zero bytes
    if save_path.stat().st_size == 0:
        return False

    # 3. File must be readable
    try:
        pf = pq.ParquetFile(save_path)
    except Exception:
        return False

    # 4. File must have rows
    if pf.metadata.num_rows == 0:
        return False

    return True

##########################################
#       Antemeridian Function            #
##########################################
def split_antimeridian_geom(geom_cea):
    gdf = gpd.GeoSeries([geom_cea], crs="ESRI:54034")
    geom_ll = gdf.to_crs("EPSG:4326").iloc[0]

    minx, _, maxx, _ = geom_ll.bounds

    # no crossing
    if not (maxx > 180 or minx < -180 or (maxx - minx > 180)):
        return [geom_cea], [geom_ll]  # <--- return both CEA and WGS84

    result = split(geom_ll, ANTIMERIDIAN)

    pieces = [g for g in result.geoms if g.geom_type in ("Polygon", "MultiPolygon")]

    west = []
    east = []

    for g in pieces:
        if g.centroid.x < 0:
            west.append(g)
        else:
            east.append(g)

    west_union = unary_union(west) if west else None
    east_union = unary_union(east) if east else None

    out_ll = [g for g in [west_union, east_union] if g is not None]

    out_cea = (
        gpd.GeoSeries(out_ll, crs="EPSG:4326")
        .to_crs("ESRI:54034")
        .tolist()
    )

    # WGS84 output
    out_wgs84 = out_ll

    return out_cea, out_wgs84

##########################################
#            MAIN FUNCTION               #
##########################################
def process_combo_year(
    source_id: str,
    variant_label: str,
    experiment_id: str,
    batch_year: str,
    basin: str,
    year: int,
    jobs: list[tuple[str, str, str]],
    paf_root: Path = PAF_ROOT,
    save_root: Path = SAVE_ROOT,
) -> dict[tuple[str, str, str], list]:
    """
    Per-admin PAF for every job (storm_draw, relative_risk, sample_name) of one
    combo-year, reading each population window once.

    All jobs of a combo come from the same Stage 1 storms and differ only in
    the RR sample, so their admin pieces mostly need the same 100 m population
    window. Each job's PAF steps are unchanged; pieces that need an identical
    window (same year, bounds and piece geometry) share one read + mask, and
    each admin's piece sums are added in the original piece order.

    Returns {job: failed admin ids}; a job with failures is not saved.
    """
    if basin == "NA":
        shapefile = load_shapefiles_normalized()
    else:
        shapefile = load_shapefiles()
    pop_df = load_population_dataframe()

    failed: dict[tuple[str, str, str], list] = {job: [] for job in jobs}
    # (job, admin_id) -> [(numerator, exposed) per piece, in piece order]; None = piece skipped
    contribs: dict = {}
    admins_by_job: dict = {}
    # population window key -> [(job, admin_id, piece_index, paf_piece)]
    by_window: dict = {}

    # ---- per job: PAF raster, intersecting admins, pieces ----
    for job in jobs:
        storm_draw, relative_risk, sample_name = job
        raw_paf_raster = clean_paf_raster(
            load_raw_paf_raster(
                storm_draw=storm_draw,
                source_id=source_id,
                variant_label=variant_label,
                sample_name=sample_name,
                relative_risk=relative_risk,
                experiment_id=experiment_id,
                batch_year=batch_year,
                basin=basin,
                year=year,
                paf_root=paf_root,
            )
        )
        intersected_shapes = intersect_shapefile_with_raster(shapefile, raw_paf_raster, buffer_degrees=0.0)

        if len(intersected_shapes) == 0:
            marker = _no_intersection_marker_path(_year_paf_path(
                storm_draw, source_id, variant_label, sample_name, relative_risk,
                experiment_id, batch_year, year, basin, save_root,
            ))
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            admins_by_job[job] = None
            continue

        intersected_shapes = reproject_shapefile_to_equal_area(intersected_shapes)
        admins_by_job[job] = []

        for admin_shape in intersected_shapes.itertuples(index=False):
            admin_id = getattr(admin_shape, "loc_id", None)
            admins_by_job[job].append(admin_id)
            try:
                admin_geom = admin_shape.geometry
                geom_pieces_cea, geom_pieces_wgs84 = split_antimeridian_geom(admin_geom)
                if not geom_pieces_cea:
                    geom_pieces_cea = [admin_geom]
                    geom_pieces_wgs84 = [gpd.GeoSeries([admin_geom], crs="ESRI:54034").to_crs("EPSG:4326").iloc[0]]

                contribs[(job, admin_id)] = [None] * len(geom_pieces_cea)
                for k, (piece_cea, piece_wgs84) in enumerate(zip(geom_pieces_cea, geom_pieces_wgs84)):
                    if basin != "NA":
                        piece_wgs84 = normalize_geom_to_0_360(piece_wgs84)

                    paf_piece = raw_paf_raster.clip(piece_wgs84).mask(piece_wgs84, all_touched=True)
                    paf_piece = subset_affected_area(paf_piece)

                    minx, maxx, miny, maxy = paf_piece.bounds
                    buffer = 0.2
                    raster_bounds = box(minx - buffer, miny - buffer, maxx + buffer, maxy + buffer)
                    intersection = piece_wgs84.intersection(raster_bounds)
                    intersection_gdf = gpd.GeoDataFrame(geometry=[to_pm180(intersection)], crs="EPSG:4326")
                    intersection_cea_bounds = intersection_gdf.to_crs("ESRI:54034").iloc[0].geometry.bounds

                    key = (intersection_cea_bounds, piece_cea.wkb)
                    by_window.setdefault(key, []).append((job, admin_id, k, paf_piece, piece_cea))
            except Exception as e:
                print(f"❌ Admin {admin_id} failed in year {year} ({storm_draw}/{source_id}/"
                      f"{variant_label}/{experiment_id}/{batch_year}/{basin}): {type(e).__name__}: {e}")
                traceback.print_exc()
                failed[job].append(admin_id)
        del raw_paf_raster, intersected_shapes

    # ---- per population window: read + mask once, then every job's PAF piece ----
    for (intersection_cea_bounds, _), items in by_window.items():
        piece_cea = items[0][4]
        try:
            pop_piece = load_in_gridded_population(year, 100, bounds=intersection_cea_bounds)
            try:
                pop_piece_masked = pop_piece.mask(piece_cea, all_touched=True)
                del pop_piece
            except WindowError:
                print("[INFO] Admin piece does not intersect raster → skipping piece")
                continue  # contributions stay None: the piece is skipped
            pop_arr = pop_piece_masked._ndarray.astype(np.float32, copy=False)
        except Exception as e:
            for job, admin_id, *_ in items:
                print(f"❌ Admin {admin_id} failed in year {year} ({job[0]}/{source_id}/{variant_label}/"
                      f"{experiment_id}/{batch_year}/{basin}): {type(e).__name__}: {e}")
                failed[job].append(admin_id)
            traceback.print_exc()
            continue

        for job, admin_id, k, paf_piece, _ in items:
            try:
                paf_arr = (
                    paf_piece
                    .resample_to(pop_piece_masked, resampling="nearest")
                    ._ndarray.astype(np.float32, copy=False)
                )
                valid_mask = (pop_arr > 0) & np.isfinite(pop_arr) & (paf_arr > 0) & np.isfinite(paf_arr)
                if valid_mask.any():
                    contribs[(job, admin_id)][k] = (
                        (pop_arr[valid_mask] * paf_arr[valid_mask]).sum(),
                        pop_arr[valid_mask].sum(),
                    )
                else:
                    contribs[(job, admin_id)][k] = (0, 0)
                del paf_arr, valid_mask
            except Exception as e:
                print(f"❌ Admin {admin_id} failed in year {year} ({job[0]}/{source_id}/{variant_label}/"
                      f"{experiment_id}/{batch_year}/{basin}): {type(e).__name__}: {e}")
                traceback.print_exc()
                failed[job].append(admin_id)
        del pop_piece_masked, pop_arr

    # ---- per job: records and save ----
    for job in jobs:
        storm_draw, relative_risk, sample_name = job
        admins = admins_by_job.get(job)
        if admins is None:
            continue  # no-intersection marker written
        if failed[job]:
            print(f"❌ Year {year} {job}: {len(failed[job])} admin(s) failed {failed[job]}; not saving the year.")
            continue

        paf_records = []
        for admin_id in admins:
            numerator_total = 0.0
            population_exposed_total = 0.0
            for piece in contribs[(job, admin_id)]:
                if piece is not None and piece != (0, 0):
                    numerator_total += piece[0]
                    population_exposed_total += piece[1]

            pop_sum, special_region_flag = get_population_total(pop_df=pop_df, year=year, admin_id=admin_id)
            if pop_sum == 0:
                weighted_paf = 0.0
                population_exposed = 0.0
            else:
                weighted_paf = numerator_total / pop_sum
                population_exposed = population_exposed_total

            paf_records.append({
                "storm_draw": storm_draw,
                "location_id": admin_id,
                "year": year,
                "total_population": float(pop_sum),
                "population_exposed": float(population_exposed),
                "population_weighted_paf": float(weighted_paf),
                "relative_risk": relative_risk,
                "special_region_flag": special_region_flag,
            })

        final_paf_df = (
            pd.DataFrame.from_records(paf_records)
            .sort_values(["storm_draw", "location_id", "year"])
            .reset_index(drop=True)
        )
        save_batch_paf_dataframe(
            final_paf_df, storm_draw, source_id, variant_label, sample_name, relative_risk,
            experiment_id, batch_year, year, basin, save_root,
        )

    return failed


def combo_jobs(source_id: str, variant_label: str) -> list[tuple[str, str, str]]:
    """(storm_draw, relative_risk, sample_name) for every storm draw x cause of
    (source_id, variant_label), from storm_draw_table.csv."""
    table = pd.read_csv(STORM_DRAW_TABLE_PATH)
    table = table[(table["source_id"] == source_id) & (table["variant_label"] == variant_label)]
    return [
        (f"storm_draw_{row.storm_draw:04d}", relative_risk, getattr(row, relative_risk))
        for row in table.sort_values("storm_draw").itertuples(index=False)
        for relative_risk in RELATIVE_RISKS
    ]


def _run_combo_year(args) -> dict:
    return process_combo_year(*args)


def main(
    source_id: str,
    variant_label: str,
    experiment_id: str,
    batch_year: str,
    basin: str,
    num_cores: int,
    year: int | None = None,
    save_root: Path = SAVE_ROOT,
    storm_draws: str | None = None,
):
    """Write the per-admin PAF parquets of every storm draw x cause of one combo
    (or one year of it), for the (job, year) pairs not yet complete."""
    jobs = combo_jobs(source_id, variant_label)
    if storm_draws:
        # One group of storm draws: a task holding every draw x cause of a combo-year in memory runs out of memory
        # when the combo has many storm draws (ERA5: all 100 belong to one source).
        lo, hi = map(int, storm_draws.split("-"))
        jobs = [job for job in jobs if lo <= int(job[0].removeprefix("storm_draw_")) <= hi]
        if not jobs:
            raise SystemExit(f"--storm_draws {storm_draws}: no storm draws of {source_id}/{variant_label} in that range")
    start_year, end_year = map(int, batch_year.split("-"))

    years = [year] if year is not None else list(range(start_year, end_year + 1))
    if year is not None and not start_year <= year <= end_year:
        raise SystemExit(f"--year {year} is outside batch_year {batch_year}")

    year_args = []
    for year in years:
        missing = [
            job for job in jobs
            if not check_if_year_complete(
                job[0], source_id, variant_label, job[2], job[1],
                experiment_id, batch_year, year, basin, save_root,
            )
        ]
        if missing:
            year_args.append((source_id, variant_label, experiment_id, batch_year, basin,
                              year, missing, PAF_ROOT, save_root))
    if not year_args:
        print(f"✅ All outputs exist for {source_id}/{variant_label}/{experiment_id}/{batch_year}/{basin}.")
        return
    print(f"{len(jobs)} job(s); years to compute: {[(a[5], len(a[6])) for a in year_args]} (year, jobs)")

    # Read the admin shapes and population totals once here, before the
    # per-year workers fork; each worker then reuses the cached copies.
    if basin == "NA":
        load_shapefiles_normalized()
    else:
        load_shapefiles()
    load_population_dataframe()

    results = run_parallel(runner=_run_combo_year, arg_list=year_args, num_cores=num_cores)

    failed = {
        (args_[5], job): admins
        for args_, result in zip(year_args, results)
        for job, admins in result.items() if admins
    }
    if failed:
        # Non-zero exit so Jobmon retries; the retry recomputes only the
        # unsaved (job, year) pairs.
        print(f"❌ {len(failed)} (year, job) pair(s) not saved; failed admins: {dict(list(failed.items())[:20])}")
        raise SystemExit(1)
    print(f"Completed {len(jobs)} job(s) for {source_id}/{variant_label}/{experiment_id}/{batch_year}/{basin}")


main(
    source_id=args.source_id,
    variant_label=args.variant_label,
    experiment_id=args.experiment_id,
    batch_year=args.batch_year,
    basin=args.basin,
    num_cores=args.num_cores,
    year=args.year,
    storm_draws=args.storm_draws,
)
