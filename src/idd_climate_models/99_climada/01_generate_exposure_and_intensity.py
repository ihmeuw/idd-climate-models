from climada.hazard import TCTracks, TropCyclone, Centroids
import xarray as xr  # type: ignore
import numpy as np # type: ignore
import re
from pathlib import Path
import rasterra as rt # type: ignore
import os
import datetime as dt

def read_custom_tracks(
    root_path: Path,
    model: str,
    variant: str,
    scenario: str,
    batch_year: str,
    basin: str,
    draw: int,
    year: int = None,
) -> TCTracks:
    """
    Read tc risk model outputs for CLIMADA processing.
    """
    start_year = batch_year.split("-")[0]
    end_year = batch_year.split("-")[1] 

    draw_text = f'_e{draw - 1}' if draw > 0 else ''
    track_file = f'tracks_{basin}_{model}_{scenario}_{variant}_{start_year}01_{end_year}12{draw_text}.nc'

    file_path = root_path / model / variant / scenario / batch_year / basin / track_file

    ds_custom = xr.open_dataset(file_path)

    if year is not None:
        ds_custom = ds_custom.sel(n_trk=np.where(ds_custom["tc_years"].values == year)[0])

    return ds_custom

def prepare_minimal_tctracks_from_custom(ds_custom):
    """
    Convert custom synthetic tracks with time in seconds and per-track
    year/month info into a TCTracks object compatible with
    TropCyclone.from_tracks(), preserving year-track association.
    """

    storms = []
    n_trk = ds_custom.sizes["n_trk"]
    raw_time = ds_custom["time"].values  # seconds since start

    # Compute time step in hours
    if len(raw_time) > 1:
        dt_hours = np.diff(raw_time).mean() / 3600.0
    else:
        dt_hours = 1.0

    # Identify all unique years in the dataset
    years = np.unique(ds_custom["tc_years"].values)

    for year in years:
        # Select only tracks for this year
        year_idx = np.where(ds_custom["tc_years"].values == year)[0]

        # Prepare container for datetime arrays per year
        tracks_time = []

        # First loop: compute datetime arrays for this year's tracks
        for i in year_idx:
            start_year = int(ds_custom["tc_years"][i].item())
            start_month = int(ds_custom["tc_month"][i].item())

            start_date = np.datetime64(f"{start_year:04d}-{start_month:02d}-01T00:00", "s")

            if raw_time.ndim == 2:
                time_seconds = raw_time[i].astype("timedelta64[s]")
            else:
                time_seconds = raw_time.astype("timedelta64[s]")

            time_dt = start_date + time_seconds
            time_dt = time_dt.astype("datetime64[h]")
            tracks_time.append(time_dt)

        # Second loop: build each storm dataset for this year
        for idx, i in enumerate(year_idx):
            lon = ds_custom["lon_trks"][i].values
            lat = ds_custom["lat_trks"][i].values
            vmax = ds_custom["vmax_trks"][i].values

            cp = ds_custom["m_trks"][i].values # needs changes will be in tc_risk eventually
            env = cp + 20.0 # needs changes - will be in tc_risk eventually

            time_dt = tracks_time[idx]

            # Trim NaNs
            valid_idx = np.isfinite(lon) & np.isfinite(lat)
            lon = lon[valid_idx]
            lat = lat[valid_idx]
            vmax = vmax[valid_idx]
            cp = cp[valid_idx]
            env = env[valid_idx]
            time_dt = time_dt[valid_idx]
            n_time = len(lon)

            if n_time == 0:
                continue  # skip empty storms safely

            lon = ((lon + 180) % 360) - 180
            lat = np.clip(lat, -90, 90)

            vmax_max = vmax.max().item() 
            category = (
                0 if vmax_max < 33 else
                1 if vmax_max < 43 else
                2 if vmax_max < 50 else
                3 if vmax_max < 58 else
                4 if vmax_max < 70 else
                5
            ) # will not need category

            start_date_iso = time_dt[0].astype("datetime64[D]").item().isoformat()
            end_date_iso = time_dt[-1].astype("datetime64[D]").item().isoformat()
            storm_name = f"{start_date_iso}_{end_date_iso}"
            storm_basin = np.unique(ds_custom["tc_basins"][i].values)[0]

            ds = xr.Dataset(
                coords={"time": time_dt},
                data_vars={
                    "lon": (("time",), lon),
                    "lat": (("time",), lat),
                    "max_sustained_wind": (("time",), vmax),
                    "central_pressure": (("time",), cp),
                    "environmental_pressure": (("time",), env),
                    "basin": (("time",), np.repeat(ds_custom["tc_basins"][i].item(), n_time)),
                    "radius_max_wind": (("time",), np.zeros(n_time)),
                    "radius_oci": (("time",), np.zeros(n_time)),
                    "time_step": (("time",), np.full(n_time, dt_hours)),
                },
                attrs={
                    "name": storm_name,
                    "start_date": start_date_iso,
                    "end_date": end_date_iso,
                    "storm_basin": storm_basin,
                    "sid": int(i),
                    "id_no": int(i),
                    "category": category,
                    "orig_event_flag": True,
                    "data_provider": "custom",
                    "max_sustained_wind_unit": "kn",
                    "central_pressure_unit": "mb",
                }
            )

            storms.append(ds)

    return TCTracks(data=storms)

    
def normalize_lon(lon: float) -> float:
    """Normalize longitude to [-180, 180] range."""
    lon = ((lon + 180) % 360) - 180
    return lon

def generate_basin_centroids(basin: str, res: float = 0.1) -> "Centroids":
    """
    Generate Centroids for a specific tropical cyclone basin.
    """

    # Dictionary of basin bounds
    basin_bounds = {
        'EP': ['180E', '0N', '290E', '60N'],
        'NA': ['260E', '0N', '360E', '60N'],
        'NI': ['30E', '0N', '100E', '50N'],
        'SI': ['20E', '45S', '100E', '0S'],
        'AU': ['100E', '45S', '180E', '0S'],
        'SP': ['180E', '45S', '250E', '0S'], # Original SA - possible mismatch
        'WP': ['100E', '0N', '180E', '60N'],
        'GL': ['0E', '90S', '360E', '90N']
    }

    if basin not in basin_bounds:
        raise ValueError(f"Basin '{basin}' not recognized. Available: {list(basin_bounds.keys())}")

    def parse_coord(coord_str: str) -> float:
        """Convert coordinate string with direction to float degrees."""
        match = re.match(r"([0-9\.]+)([ENWS])", coord_str)
        if not match:
            raise ValueError(f"Invalid coordinate string: {coord_str}")
        val, dir_ = match.groups()
        val = float(val)
        if dir_ in ['W', 'S']:
            val = -val
        return val

    lon_min, lat_min, lon_max, lat_max = [parse_coord(c) for c in basin_bounds[basin]]

    # Normalize longitudes to [-180, 180]
    lon_min = normalize_lon(lon_min)
    lon_max = normalize_lon(lon_max)

    # Expand upper bounds by resolution to include last grid cell
    lon_max += res
    lat_max += res

    # Create Centroids for the basin
    centroids = Centroids.from_pnt_bounds((lon_min, lat_min, lon_max, lat_max), res=res)

    return centroids



def generate_hazard_per_track(tc_tracks: TCTracks, centroids: Centroids) -> TropCyclone:
    """
    Generate CLIMADA TropCyclone hazard object from TCTracks and Centroids.
    """

    haz = TropCyclone.from_tracks(tc_tracks, centroids=centroids, store_windfields=True)

    return haz

def generate_speed_per_storm(haz: TropCyclone, centroids: Centroids, tc_tracks: TCTracks) -> list[xr.DataArray]:
    """
    Generate per-storm wind speed DataArrays for a list of tropical cyclones.
    """

    lat = np.unique(centroids.coord[:, 0])
    lon = np.unique(centroids.coord[:, 1])
    lat = np.sort(lat)

    storm_list_speed = []

    for i, event in enumerate(tc_tracks.data):
        storm_name = event.name  # <-- Grab the storm name directly
        storm_start_date = event.start_date
        storm_end_date = event.end_date
        storm_basin = event.storm_basin
        storm_category = event.category
        times = event.time  # array of timesteps
        wf = haz.windfields[i].toarray()  # shape: (time, n_centroids, 2)

        n_time = len(times)
        n_lat = len(lat)
        n_lon = len(lon)

        try:
            wf_reshaped = wf.reshape(n_time, n_lat, n_lon, 2)
        except ValueError:
            print(f"⚠️ Skipping storm {storm_name} due to shape mismatch")
            continue

        # Preserve timestep if it exists
        timestep = getattr(event, "time_step", None)
        coords = {"time": times, "lat": np.flip(lat), "lon": lon, "dir": ["u", "v"]}
        if timestep is not None:
            coords["time_step"] = ("time", np.array(timestep))


        da = xr.DataArray(
            wf_reshaped,
            coords=coords,
            dims=["time", "lat", "lon", "dir"],
            name=f"{storm_name}_windfields"
        )

        # Compute wind speed
        da_speed = np.sqrt(da.isel(dir=0)**2 + da.isel(dir=1)**2)
        da_speed.name = storm_name  # <-- Name the DataArray after the storm
        da_speed.attrs.update({
            "description": f"Storm {storm_name} wind speed",
            "units": "m/s",
            "storm_name": storm_name,
            "start_date": storm_start_date,
            "end_date": storm_end_date,
            "basin": storm_basin,
            "category": storm_category,
        })

        storm_list_speed.append(da_speed)

        # Free memory
        del wf, wf_reshaped, da, da_speed

    return storm_list_speed


def compute_exposure_per_basin_year(
    storm_list: list[xr.DataArray],
    wind_threshold: float = 18.0,
) -> dict[str, xr.DataArray]:
    """
    Compute total yearly exposure (in hours) per severity level.
    Automatically aggregates by year and ensures time coordinates are standardized
    to 'YYYY-01-01'.

    Output:
    {
        "severe":   DataArray(yearly total),
        "moderate": DataArray(yearly total),
        "tropical": DataArray(yearly total),
    }

    Each DataArray has:
        dims: ('time', 'lat', 'lon')
        time: multiple timestamps (start of each year)
    """
    import pandas as pd

    category_severity_map = {
        "severe": [3, 4, 5],
        "moderate": [1, 2],
        "tropical": [0],
    }

    # Initialize accumulators: nested dict[severity][year] = DataArray
    severity_year_totals = {k: {} for k in category_severity_map.keys()}

    for storm_da in storm_list:
        # --- Safety checks ---
        if "time_step" not in storm_da.coords or "time" not in storm_da.coords:
            raise ValueError(f"Storm {storm_da.name} missing required coordinates")

        # --- Get classification ---
        storm_category = storm_da.attrs.get("category", None)
        if storm_category is None:
            raise ValueError(f"Storm {storm_da.name} missing 'category' metadata")

        # Find severity label
        severity = next((s for s, cats in category_severity_map.items() if storm_category in cats), None)
        if severity is None:
            continue

        # --- Step 1: Mask where wind ≥ threshold ---
        mask = xr.where(storm_da >= wind_threshold, 1.0, 0.0)

        # --- Step 2: Exposure ---
        exposure_raw = mask * storm_da["time_step"]

        # --- Step 3: Sum per year ---
        years = pd.DatetimeIndex(storm_da["time"].values).year
        for yr in np.unique(years):
            storm_total_year = exposure_raw.sel(time=years == yr).sum(dim="time", skipna=True)
            
            if yr in severity_year_totals[severity]:
                severity_year_totals[severity][yr] += storm_total_year
            else:
                severity_year_totals[severity][yr] = storm_total_year

    # --- Final formatting: combine per severity, add standardized time ---
    result_dict = {}
    for severity, year_dict in severity_year_totals.items():
        if not year_dict:
            continue
        # Stack per year into single DataArray with time dimension
        da_list = []
        time_coords = []
        for yr, da in sorted(year_dict.items()):
            da_list.append(da)
            time_coords.append(np.datetime64(f"{yr}-01-01"))

        final_da = xr.concat(da_list, dim="time")
        final_da = final_da.assign_coords(time=time_coords)
        final_da = final_da.astype("float32")

        final_da.attrs.update({
            "description": (
                f"Total yearly exposure hours per pixel for storms in category {severity} "
                f"where wind ≥ {wind_threshold} m/s"
            ),
            "units": "hours",
            "aggregation": "total_year",
            "wind_threshold_m_s": wind_threshold,
            "severity_level": severity,
            "category_values": category_severity_map[severity],
        })
        final_da.name = "exposure"
        result_dict[severity] = final_da

    return result_dict


def generate_yearly_intensity_by_severity(
    haz: TropCyclone,
    centroids: Centroids,
    tc_tracks: TCTracks,
) -> dict[str, xr.DataArray]:
    """
    Generate yearly max intensity per severity.
    Now supports single or multi-year tc_tracks automatically.

    Output:
        {
            "severe":   DataArray(time=years, lat, lon),
            "moderate": DataArray(time=years, lat, lon),
            "tropical": DataArray(time=years, lat, lon),
        }
    """
    
    category_severity_map = {
        "severe": [3, 4, 5],
        "moderate": [1, 2],
        "tropical": [0],
    }

    # Extract grid dimensions
    lat = np.sort(np.unique(centroids.coord[:, 0]))
    lon = np.unique(centroids.coord[:, 1])
    n_lat, n_lon = len(lat), len(lon)

    # Store per severity & per year
    severity_year_max = {s: {} for s in category_severity_map.keys()}

    for i, event in enumerate(tc_tracks.data):
        storm_name = event.name
        storm_category = getattr(event, "category", None)

        if storm_category is None:
            raise ValueError(f"Storm {storm_name} missing 'category' attribute")

        # Map to severity
        severity = next((s for s, vals in category_severity_map.items() if storm_category in vals), None)
        if severity is None:
            continue

        # Get storm year
        try:
            storm_year = int(event['time'].dt.year[0].item())
        except:
            storm_year = int(event.time.dt.year.mode().item())

        # Extract intensity
        try:
            intensity_1d = haz.intensity.toarray()[i, :]
        except Exception as e:
            print(f"⚠️ Failed to extract intensity for {storm_name}: {e}")
            continue

        # Check grid compatibility
        if intensity_1d.size != n_lat * n_lon:
            print(f"⚠️ Skipping {storm_name}, wrong grid size: {intensity_1d.size} vs {n_lat*n_lon}")
            continue

        # Format to 2D
        intensity_2d = np.flip(intensity_1d.reshape(n_lat, n_lon), axis=0)

        # Build DataArray
        da = xr.DataArray(
            intensity_2d[np.newaxis, :, :],
            coords={"time": [np.datetime64(f"{storm_year}-01-01")],
                    "lat": np.flip(lat),
                    "lon": lon},
            dims=["time", "lat", "lon"],
        )

        # Accumulate max per year
        if storm_year not in severity_year_max[severity]:
            severity_year_max[severity][storm_year] = da
        else:
            severity_year_max[severity][storm_year] = xr.DataArray(
                np.maximum(severity_year_max[severity][storm_year].values, da.values),
                coords=da.coords,
                dims=da.dims,
            )

        del intensity_1d, intensity_2d, da

    # Finalize per severity
    final_result = {}
    for s, year_dict in severity_year_max.items():
        if not year_dict:
            continue

        # Stack along time
        da_list = []
        years_sorted = sorted(year_dict.keys())
        for yr in years_sorted:
            da = year_dict[yr]
            da.attrs.update({
                "description": f"Max gust intensity for {s} storms in {yr}",
                "units": "m/s",
                "aggregation": "max_yearly_intensity",
                "year": yr,
                "severity_level": s,
                "category_values": category_severity_map[s],
            })
            da.name = "intensity"
            da_list.append(da)

        final_da = xr.concat(da_list, dim="time")
        final_result[s] = final_da

    return final_result



# create function to run across all basins
def generate_merged_data_across_basins(
    root_path: Path,
    model: str,
    variant: str,
    scenario: str,
    batch_year: str,
    draw: int | str,
    resolution: float,
    year: int = None,
) -> tuple[dict[str, xr.DataArray], dict[str, xr.DataArray]]:
    basins = ['EP', 'NA', 'NI', 'SI', 'SP', 'WP']
    
    basin_level_exposure = {}
    basin_level_intensity = {}

    for basin in basins:
        print(f"Processing basin: {basin}")

        ds_custom = read_custom_tracks(
            root_path,
            model,
            variant,
            scenario,
            batch_year,
            basin,
            draw,
            year=year,  # let function read all years
        )

        tc_tracks = prepare_minimal_tctracks_from_custom(ds_custom)
        centroids = generate_basin_centroids(basin=basin, res=resolution)
        haz = generate_hazard_per_track(tc_tracks, centroids)
        storm_list = generate_speed_per_storm(haz, centroids, tc_tracks)

        severity_exposure = compute_exposure_per_basin_year(storm_list, wind_threshold=18.0)
        severity_intensity = generate_yearly_intensity_by_severity(haz, centroids, tc_tracks)

        basin_level_exposure[basin] = severity_exposure
        basin_level_intensity[basin] = severity_intensity

    # Merge exposure across basins per year
    merged_exposure = {}
    for severity in ["tropical", "moderate", "severe"]:
        da_list = [basin_level_exposure[b][severity] for b in basins if severity in basin_level_exposure[b]]
        if da_list:
            merged_da = xr.concat(da_list, dim="basin", join="outer").sum(dim="basin")  # sum across basins
            merged_exposure[severity] = merged_da

    # Merge intensity across basins per year
    merged_intensity = {}
    for severity in ["tropical", "moderate", "severe"]:
        da_list = [basin_level_intensity[b][severity] for b in basins if severity in basin_level_intensity[b]]
        if da_list:
            merged_da = xr.concat(da_list, dim="basin", join="outer").max(dim="basin")  # max across basins
            merged_intensity[severity] = merged_da

    return merged_exposure, merged_intensity



##### TEST RR MODELS #####
# Log-linear RR model
def rr_function(exposure, reference, beta):
    return np.exp(beta * (exposure - reference))

# Define range of wind intensities (m/s) for testing
# Modify as needed based on realistic storm ranges
WIND_RANGE = np.arange(0, 70, 1)  # 0–69 m/s

# Placeholder model dictionaries using lookup tables
RR_CARDIO_MODEL = {
    "winds": WIND_RANGE,
    "rr": rr_function(WIND_RANGE, reference=0, beta=0.02)  # example slope
}

RR_RESP_MODEL = {
    "winds": WIND_RANGE,
    "rr": rr_function(WIND_RANGE, reference=0, beta=0.03)  # example steeper slope
}
#########################################################################################

def compute_yearly_rr(merged_intensity: dict[str, xr.DataArray], rr_model: dict[str, np.ndarray]) -> dict[str, xr.DataArray]:

    
    rr_severity = {}
    winds = rr_model["winds"]
    rr_vals = rr_model["rr"]
    rr_func = lambda w: np.interp(w, winds, rr_vals)

    for severity, da in merged_intensity.items():
        # Flatten to safely apply np.interp
        flat = da.values.flatten()
        rr_flat = rr_func(flat)
        rr_data = rr_flat.reshape(da.shape)

        da_rr = xr.DataArray(
            rr_data,
            coords=da.coords,
            dims=da.dims,
            name=f"rr_{severity}",
            attrs={
                "description": f"Annual RR ({severity}) based on max wind intensity",
                "units": "relative risk (multiplier)",
                "severity": severity,
            },
        )
        rr_severity[severity] = da_rr

    return rr_severity


def build_severity_dataset(
    merged_exposure: dict,
    merged_intensity: dict,
    rr_cardio: dict,
    rr_resp: dict,
    crs: str = None,
):
    """
    Build a single dataset with 3 severity bands and multi-year time dimension.
    Includes exposure, intensity, and relative risk (cardio and respiratory).
    """

    severity_order = ["tropical", "moderate", "severe"]
    
    exposure_da_list = []
    intensity_da_list = []
    rr_cardio_da_list = []
    rr_resp_da_list = []
    valid_severities = []

    for sev in severity_order:
        for d in [merged_exposure, merged_intensity, rr_cardio, rr_resp]:
            assert sev in d, f"Missing {sev} in input"
        
        exposure_da_list.append(merged_exposure[sev])
        intensity_da_list.append(merged_intensity[sev])
        rr_cardio_da_list.append(rr_cardio[sev])
        rr_resp_da_list.append(rr_resp[sev])
        valid_severities.append(sev)

    # Concatenate along band dimension
    exposure_band_da = xr.concat(exposure_da_list, dim="band").assign_coords(band=valid_severities)
    intensity_band_da = xr.concat(intensity_da_list, dim="band").assign_coords(band=valid_severities)
    rr_cardio_band_da = xr.concat(rr_cardio_da_list, dim="band").assign_coords(band=valid_severities)
    rr_resp_band_da = xr.concat(rr_resp_da_list, dim="band").assign_coords(band=valid_severities)

    # Build final dataset
    final_ds = xr.Dataset(
        {
            "exposure": exposure_band_da,
            "intensity": intensity_band_da,
            "rr_cardio": rr_cardio_band_da,
            "rr_resp": rr_resp_band_da,
        }
    )

    # Preserve CRS and years metadata
    if crs is None:
        crs = getattr(exposure_band_da, "crs", None)
    if crs is not None:
        final_ds.attrs["crs"] = crs
    final_ds.attrs["years"] = list(merged_exposure[severity_order[0]].time.dt.year.values)

    return final_ds

def save_global_dataset(
    ds: xr.Dataset,
    output_root: Path,
    model: str,
    variant: str,
    scenario: str,
    batch_year: str,
    draw: int | str,
    year: int = None,
):
    """
    Save global dataset to NetCDF with efficient compression and safe defaults.
    """


    base_path = output_root / model / variant / scenario / batch_year
    if year is not None:
        base_path = base_path / str(year)
    base_path.mkdir(parents=True, exist_ok=True)


    draw_suffix = f"_e{draw - 1}" if isinstance(draw, int) and draw > 0 else ""

    if year is not None:
        fname = f"{model}_{scenario}_{variant}_{batch_year}_{year}{draw_suffix}.nc"
    else:
        fname = f"{model}_{scenario}_{variant}_{batch_year}{draw_suffix}.nc"

    output_file = base_path / fname

    # Global compression config
    comp = dict(zlib=True, complevel=5)
    encoding = {
        var: {
            "dtype": "float32",
            **comp,
        }
        for var in ds.data_vars
    }

    # Time handling:
    if "time" in ds.coords:
        if np.issubdtype(ds["time"].dtype, np.integer) and year is not None:
            encoding["time"] = {"dtype": "int16"}
        else:
            encoding["time"] = {}

    ds.to_netcdf(output_file, encoding=encoding)
    os.chmod(output_file, 0o775)


def generate_global_dataset(
    root_path: Path,
    model: str,
    variant: str,
    scenario: str,
    batch_year: str,
    draw: int | str,
    resolution: float,
    year: int = None,
    output_root: Path = None,
) -> xr.Dataset:
    """
    Generate global severity dataset for given parameters.
    """
    merged_exposure, merged_intensity = generate_merged_data_across_basins(
        root_path,
        model,
        variant,
        scenario,
        batch_year,
        draw,
        resolution,
        year,
    )

    rr_severity_cardio = compute_yearly_rr(
        merged_intensity,
        RR_CARDIO_MODEL,
    )

    rr_severity_resp = compute_yearly_rr(
        merged_intensity,
        RR_RESP_MODEL,
    )

    final_ds = build_severity_dataset(
        merged_exposure,
        merged_intensity,
        rr_severity_cardio,
        rr_severity_resp,
        crs="EPSG:4326",
    )

    save_global_dataset(
        final_ds,
        output_root,
        model,
        variant,
        scenario,
        batch_year,
        draw,
        year,
    )

    return
