import gdal_env  # noqa: F401  (sets GDAL_DATA/PROJ_DATA before rasterio is used)
import os
import argparse
import traceback
from pathlib import Path
import ibtracs_run_config as cfg  # IBTRACS_VARIANT: official (default) or all_agencies

import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import geopandas as gpd  # type: ignore
import rasterra as rt  # type: ignore
import rasterio  # type: ignore
import shapely
import shapely.affinity  # type: ignore

from rasterio.features import shapes  # type: ignore
from shapely.geometry import box, shape, Polygon, MultiPolygon, GeometryCollection, LineString
from shapely.ops import split, unary_union

parser = argparse.ArgumentParser(description="IBTrACS CLIMADA stage 3: per-admin PAF parquets for both causes of one year-basin")
parser.add_argument("--year", type=str, required=True, help="Year")
parser.add_argument("--basin", type=str, required=True, help="Basin")
parser.add_argument("--admin_level", type=int, default=0, choices=[0, 1], help="Admin level (0 or 1)")
parser.add_argument("--relative_risk", type=str, default=None,
                    help="Only this cause (default: both causes in RELATIVE_RISKS)")

args = parser.parse_args()
year = args.year
basin = args.basin
admin_level = args.admin_level

# Causes; one parquet per cause. Each population window is read once and used for every cause.
RELATIVE_RISKS = [args.relative_risk] if args.relative_risk else ["indirect_resp_draw", "indirect_cvd_draw"]

# Constants
PAF_ROOT = cfg.stage_root("stage2")
GRIDED_POP_PATH = Path("/mnt/team/rapidresponse/pub/population-model/results/2026_05_16/")
POP_TOTALS_PATH = cfg.POP_TOTALS_PATH  # 1950-2100 file for all_agencies
ANTIMERIDIAN = LineString([(180, -90), (180, 90)])

_SHP_ROOT = Path("/mnt/team/rapidresponse/pub/tropical-storms/data/global_shapefile")
if admin_level == 0:
    SAVE_ROOT = cfg.stage_root("stage3")
    GDF_PATH = _SHP_ROOT / "global_WGS84_admin0.parquet"
    SHP_ROOT_NORMALIZED = _SHP_ROOT / "global_WGS84_admin0_normalized.parquet"
else:
    # FHS admin 1 units (280, the set with population totals); same shapes as the June admin 1 run.
    SAVE_ROOT = cfg.stage_root("stage3_admin1")
    GDF_PATH = _SHP_ROOT / "global_WGS84_admin1_0_360.parquet"
    SHP_ROOT_NORMALIZED = GDF_PATH  # normalized to -180..180 at load time for NA

SOURCE_ID = cfg.SOURCE_ID
VARIANT_LABEL = cfg.VARIANT_LABEL
EXPERIMENT_ID = cfg.EXPERIMENT_ID
SAMPLE_NAME = "mean"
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
    def shift_x(x, y, z=None):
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
    """
    data = np.asarray(rr_raster.data)

    mask = np.isfinite(data) & (data > threshold)
    if not np.any(mask):
        # No affected pixels → return original raster
        print("[INFO] subset_affected_area: no pixels above threshold, returning original raster")
        return rr_raster

    rows, cols = np.where(mask)

    transform = rr_raster.transform
    a, b, c, d, e, f = transform[:6]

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
    # Normalize longitudes (a no-op for geometries west of 180)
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
def raw_paf_path(relative_risk: str, metric: str = "raw_paf") -> Path:
    return (
        PAF_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID / str(year) / basin / metric
        / f"draw_mean_{metric}_{relative_risk}_{basin}_{SOURCE_ID}_{EXPERIMENT_ID}_{VARIANT_LABEL}_{year}.tif"
    )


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

def load_shapefiles():
    return gpd.read_parquet(GDF_PATH)


def load_shapefiles_normalized(
    shapefile_root: Path = SHP_ROOT_NORMALIZED,
) -> gpd.GeoDataFrame:
    """NA-basin admin shapes in -180..180 lon convention.
    Admin 0: pre-normalized parquet with special regions merged.
    Admin 1: FHS 0-360 parquet, normalized to -180..180 at load time."""
    gdf = gpd.read_parquet(shapefile_root)
    if admin_level == 1:
        gdf = normalize_longitudes(gdf)
    return gdf

##########################################
#           Load Population              #
##########################################
def load_population_dataframe():
    return pd.read_parquet(POP_TOTALS_PATH)


def get_population_total(pop_df: pd.DataFrame, year: int | str, admin_id: int):

    subset = pop_df[
        (pop_df["year_id"] == int(year)) &
        (pop_df["location_id"] == admin_id)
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
    path = GRIDED_POP_PATH / f"world_cylindrical_{meters}" / f"{year}q1.tif"
    if bounds is None:
        return rt.load_raster(path)
    return rt.load_raster(path, bounds=bounds)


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
    """Shapefile features that intersect areas with RR > 0 in a raster."""

    # compute raster bounds
    height, width = rr_raster._ndarray.shape
    transform = rr_raster.transform
    xmin, ymin = transform * (0, height)
    xmax, ymax = transform * (width, 0)
    raster_bbox = box(xmin, ymin, xmax, ymax)
    shapefile_gdf = shapefile_gdf.clip(raster_bbox)

    shapefile_gdf["geometry"] = shapefile_gdf.geometry.apply(_polygonize)
    shapefile_gdf = shapefile_gdf.dropna(subset=["geometry"]).reset_index(drop=True)

    # 1. RR>0 mask (0s were converted to NaN, so > 0 excludes all NaNs)
    rr_data = rr_raster._ndarray
    mask = rr_data > 0

    if not mask.any():
        print("⚠️ No nonzero RR pixels found")
        return shapefile_gdf.iloc[0:0].copy()

    # 2. mask → polygons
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

    # 3. CRS alignment
    if shapefile_gdf.crs != rr_gdf.crs:
        shapefile_gdf = shapefile_gdf.to_crs(rr_gdf.crs)

    # 4. Spatial intersection
    intersected = shapefile_gdf[
        shapefile_gdf.intersects(rr_geom)
    ].copy().reset_index(drop=True)

    print(f"Found {len(intersected)} shapefile features intersecting RR raster")

    return intersected


##########################################
#            Save Functions              #
##########################################
def stage3_paf_path(relative_risk: str) -> Path:
    """Mirrored by `_stage3_paf_path` in 03_admin_level_paf_launcher.py."""
    return (
        SAVE_ROOT / SOURCE_ID / VARIANT_LABEL / EXPERIMENT_ID / str(year) / basin / "paf_df"
        / f"paf_{relative_risk}_{SAMPLE_NAME}_{basin}_{SOURCE_ID}_{EXPERIMENT_ID}_{VARIANT_LABEL}_{year}.parquet"
    )


def _chmod(path: Path, mode: int):
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def save_batch_paf_dataframe(paf_df: pd.DataFrame, relative_risk: str):
    """Save the year-basin population-weighted PAF dataframe of one cause."""
    save_path = stage3_paf_path(relative_risk)
    save_dir = save_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)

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
    _chmod(save_path, 0o775)
    _chmod(save_dir, 0o775)
    print(f"Saved batch-year PAF dataframe: {save_path}")


def mark_no_intersection(relative_risk: str):
    """Record that this cause's PAF raster touches no admin shape (nothing to save)."""
    marker = stage3_paf_path(relative_risk).with_suffix(".no_intersection")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    _chmod(marker, 0o775)
    print(f"No intersected shapes for {relative_risk}: wrote {marker}")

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

    return out_cea, out_ll

##########################################
#            MAIN FUNCTION               #
##########################################
def piece_window(paf_raster, piece_wgs84):
    """PAF of one cause clipped to an admin piece, and the CEA bounds of the population window it needs."""
    paf_piece = paf_raster.clip(piece_wgs84).mask(piece_wgs84, all_touched=True)
    paf_piece = subset_affected_area(paf_piece)

    # take the intersection of piece_wgs84 with the raster bounds (+0.2° buffer)
    minx, maxx, miny, maxy = paf_piece.bounds
    buffer = 0.2
    raster_bounds = box(minx - buffer, miny - buffer, maxx + buffer, maxy + buffer)

    intersection = piece_wgs84.intersection(raster_bounds)
    intersection_gdf = gpd.GeoDataFrame(geometry=[to_pm180(intersection)], crs="EPSG:4326")
    intersection_cea = intersection_gdf.to_crs("ESRI:54034").iloc[0].geometry
    return paf_piece, intersection_cea.bounds


def admin_paf(admin_geom, rrs, paf_rasters):
    """Population-weighted PAF numerators and exposed population of one admin, for each cause in rrs.

    Each cause sums its pieces in the same order as a one-cause run; a population window is read and
    masked once per piece and shared by every cause that needs the same window."""
    geom_pieces_cea, geom_pieces_wgs84 = split_antimeridian_geom(admin_geom)
    if not geom_pieces_cea:
        geom_pieces_cea = [admin_geom]
        geom_pieces_wgs84 = [gpd.GeoSeries([admin_geom], crs="ESRI:54034").to_crs("EPSG:4326").iloc[0]]

    print(f"Split into {len(geom_pieces_cea)} pieces after antimeridian check")

    numerator = {rr: 0.0 for rr in rrs}
    exposed = {rr: 0.0 for rr in rrs}

    for piece_cea, piece_wgs84 in zip(geom_pieces_cea, geom_pieces_wgs84):
        if basin != "NA":
            piece_wgs84 = normalize_geom_to_0_360(piece_wgs84)

        windows = {}  # CEA bounds -> masked population window (None: piece outside the raster)
        for rr in rrs:
            paf_piece, bounds = piece_window(paf_rasters[rr], piece_wgs84)

            if bounds not in windows:
                pop_piece = load_in_gridded_population(year, 100, bounds=bounds)
                try:
                    windows[bounds] = pop_piece.mask(piece_cea, all_touched=True)
                except rasterio.errors.WindowError:
                    windows[bounds] = None
                del pop_piece
            pop_piece_masked = windows[bounds]
            if pop_piece_masked is None:
                print("[INFO] Admin piece does not intersect raster → skipping piece")
                continue

            pop_arr = pop_piece_masked._ndarray.astype(np.float32, copy=False)

            # --- resample PAF to masked grid ---
            paf_arr = (
                paf_piece
                .resample_to(pop_piece_masked, resampling="nearest")
                ._ndarray.astype(np.float32, copy=False)
            )

            valid_mask = (pop_arr > 0) & np.isfinite(pop_arr) & (paf_arr > 0) & np.isfinite(paf_arr)

            if valid_mask.any():
                numerator[rr] += (pop_arr[valid_mask] * paf_arr[valid_mask]).sum()
                exposed[rr] += pop_arr[valid_mask].sum()
            del pop_arr, paf_arr, valid_mask, paf_piece
        del windows

    return numerator, exposed


def process_year():
    # Inputs: causes without a stage 2 raster have no storms (stage 2 writes nothing for them)
    rrs = [rr for rr in RELATIVE_RISKS if raw_paf_path(rr).exists()]
    for rr in sorted(set(RELATIVE_RISKS) - set(rrs)):
        print(f"Raw PAF raster not found for {rr}, year {year}, basin {basin}: {raw_paf_path(rr)}. Skipping.")
    if not rrs:
        return

    shapefile = load_shapefiles_normalized() if basin == "NA" else load_shapefiles()
    pop_df = load_population_dataframe()

    # Per cause: cleaned PAF raster and the admin shapes it touches
    paf_rasters, admins_by_rr = {}, {}
    for rr in rrs:
        paf_rasters[rr] = clean_paf_raster(rt.load_raster(raw_paf_path(rr)))
        hit = intersect_shapefile_with_raster(shapefile, paf_rasters[rr], buffer_degrees=0.0)
        if len(hit) == 0:
            mark_no_intersection(rr)
            continue
        hit = reproject_shapefile_to_equal_area(hit)
        admins_by_rr[rr] = list(hit.itertuples(index=False))
    if not admins_by_rr:
        return

    # Admins in first-seen order; each admin's causes processed together
    admins = {}
    for rr, rows in admins_by_rr.items():
        for row in rows:
            admins.setdefault(row.loc_id, (row.geometry, []))[1].append(rr)
    print(f"Processing year {year}, basin {basin}, admin {admin_level}: {len(admins)} admins, causes {list(admins_by_rr)}")

    records = {rr: [] for rr in admins_by_rr}
    failed = []
    for admin_id, (admin_geom, admin_rrs) in admins.items():
        try:
            numerator, exposed = admin_paf(admin_geom, admin_rrs, paf_rasters)
            pop_sum, special_region_flag = get_population_total(pop_df=pop_df, year=year, admin_id=admin_id)
            for rr in admin_rrs:
                if pop_sum == 0:
                    weighted_paf, population_exposed = 0.0, 0.0
                else:
                    weighted_paf, population_exposed = numerator[rr] / pop_sum, exposed[rr]
                records[rr].append({
                    "location_id": admin_id,
                    "year": year,
                    "total_population": float(pop_sum),
                    "population_exposed": float(population_exposed),
                    "population_weighted_paf": float(weighted_paf),
                    "relative_risk": rr,
                    "special_region_flag": special_region_flag,
                })
        except Exception as e:
            print(f"❌ Admin {admin_id} failed in basin {basin}, year {year}: {type(e).__name__}: {e}")
            traceback.print_exc()
            failed.append(admin_id)

    # A missing admin would read as "no exposure" downstream: save nothing and fail so jobmon retries
    if failed:
        print(f"❌ {len(failed)} admin(s) failed ({failed}); nothing saved for year {year}, basin {basin}")
        raise SystemExit(1)

    for rr, recs in records.items():
        final_paf_df = (
            pd.DataFrame.from_records(recs)
            .sort_values(["location_id", "year"])
            .reset_index(drop=True)
        )
        save_batch_paf_dataframe(final_paf_df, rr)


process_year()
