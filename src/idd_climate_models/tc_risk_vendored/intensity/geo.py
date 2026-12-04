import numpy as np
import xarray as xr
from pathlib import Path

from scipy.interpolate import RectBivariateSpline as interp2d

# LAZY IMPORT: import namelist_loader as namelist in each function that needs it

# Global cache - pre-loaded data shared across all calls
_bathy_cache = {}
_land_cache = {}
_drag_cache = {}
_initialized = False

def _initialize_cache(config_dict):
    """Load all data files once in the main process before workers access them."""
    global _initialized
    if _initialized:
        return
    
    fdir = config_dict['src_directory']
    
    try:
        # Load bathymetry
        fn = f'{fdir}/intensity/data/bathymetry.nc'
        ds = xr.open_dataset(fn, engine='netcdf4')
        _bathy_cache['_raw_lon'] = ds['lon'].data.copy()
        _bathy_cache['_raw_lat'] = ds['lat'].data.copy()
        _bathy_cache['_raw_bathy'] = ds['bathymetry'].data.copy()
        ds.close()
    except Exception as e:
        print(f"Warning: Could not pre-load bathymetry: {e}")
    
    try:
        # Load land mask
        fn = f'{fdir}/intensity/data/land.nc'
        ds = xr.open_dataset(fn, engine='netcdf4')
        _land_cache['_raw_lon'] = ds['lon'].data.copy()
        _land_cache['_raw_lat'] = ds['lat'].data.copy()
        _land_cache['_raw_land'] = ds['land'].data.copy()
        ds.close()
    except Exception as e:
        print(f"Warning: Could not pre-load land mask: {e}")
    
    try:
        # Load drag coefficient
        fn = f'{fdir}/intensity/data/Cd.nc'
        ds = xr.open_dataset(fn, engine='netcdf4')
        _drag_cache['_raw_lon'] = ds['longitude'].data.copy()
        _drag_cache['_raw_lat'] = ds['latitude'].data.copy()
        _drag_cache['_raw_Cd'] = ds['Cd'].data.copy()
        ds.close()
    except Exception as e:
        print(f"Warning: Could not pre-load drag coefficient: {e}")
    
    _initialized = True

# Reads in bathymetry file.
def read_bathy(basin, config_dict):
    global _bathy_cache
    
    # Initialize cache if not already done
    _initialize_cache(config_dict)
    
    # Create cache key based on basin name
    cache_key = getattr(basin, 'basin_id', basin.__class__.__name__)   # per basin (was the class name for all basins)
    
    # Return from cache if already processed
    if cache_key in _bathy_cache:
        return _bathy_cache[cache_key]
    
    # Get raw data from cache
    if '_raw_bathy' not in _bathy_cache:
        raise RuntimeError("Bathymetry data not loaded")
    
    lon = _bathy_cache['_raw_lon']
    lat = _bathy_cache['_raw_lat']
    bathy = _bathy_cache['_raw_bathy']
    
    lon_b, lat_b, bathy_b = basin.transform_global_field(lon, lat, bathy)
    f_bath = interp2d(lon_b, lat_b, bathy_b.T, kx=1, ky=1)
    
    # Cache the processed result
    _bathy_cache[cache_key] = f_bath
    
    return f_bath

# Reads in land mask file.
def read_land(basin, config_dict):
    global _land_cache
    
    # Initialize cache if not already done
    _initialize_cache(config_dict)
    
    # Create cache key based on basin name
    cache_key = getattr(basin, 'basin_id', basin.__class__.__name__)   # per basin (was the class name for all basins)
    
    # Return from cache if already processed
    if cache_key in _land_cache:
        return _land_cache[cache_key]
    
    # Get raw data from cache
    if '_raw_land' not in _land_cache:
        raise RuntimeError("Land mask data not loaded")
    
    lon = _land_cache['_raw_lon']
    lat = _land_cache['_raw_lat']
    land = _land_cache['_raw_land']
    
    lon_b, lat_b, land_b = basin.transform_global_field(lon, lat, land)
    f_land = interp2d(lon_b, lat_b, land_b.T, kx=1, ky=1)
    
    # Cache the processed result
    _land_cache[cache_key] = f_land
    
    return f_land

# Reads in drag coefficient file.
def read_drag(basin, config_dict):
    global _drag_cache
    
    # Initialize cache if not already done
    _initialize_cache(config_dict)
    
    # Create cache key based on basin name
    cache_key = getattr(basin, 'basin_id', basin.__class__.__name__)   # per basin (was the class name for all basins)
    
    # Return from cache if already processed
    if cache_key in _drag_cache:
        return _drag_cache[cache_key]
    
    # Get raw data from cache
    if '_raw_Cd' not in _drag_cache:
        raise RuntimeError("Drag coefficient data not loaded")
    
    lon = _drag_cache['_raw_lon']
    lat = _drag_cache['_raw_lat']
    Cd = _drag_cache['_raw_Cd']
    
    Cd_gradient = Cd / (1 + 250.0 * Cd)
    Cd_norm = Cd_gradient / np.min(Cd_gradient)
    Cd = config_dict['Cd'] * Cd_norm

    lon_b, lat_b, Cd_b = basin.transform_global_field(lon, lat, Cd)
    f_Cd = interp2d(lon_b, lat_b, Cd_b.T, kx=1, ky=1)
    
    # Cache the processed result
    _drag_cache[cache_key] = f_Cd
    
    return f_Cd


# Share of land within a radius, for the land effect on potential intensity of developing storms (param package,
# 4 Dec 2026). Same computation as the tuning (idd-climate-models notebooks/tc_risk_fixes_lib.py land_share).
_land_share_cache = {}

def land_share_field(lon, lat, r_km, config_dict):
    """Share of land within r_km of each point of the (lat, lon) grid, from tc_risk's 0.125 deg land mask averaged to
    0.25 deg. Returns an array [lat, lon] in 0-1. Cached per radius and grid."""
    key = (float(r_km), len(lon), len(lat), float(lon[0]), float(lat[0]))
    if key in _land_share_cache:
        return _land_share_cache[key]
    _initialize_cache(config_dict)
    L = np.asarray(_land_cache['_raw_land']).astype(np.float32)
    llat, llon = np.asarray(_land_cache['_raw_lat']), np.asarray(_land_cache['_raw_lon'])
    L = L[: (L.shape[0] // 2) * 2, : (L.shape[1] // 2) * 2]
    L = L.reshape(L.shape[0] // 2, 2, L.shape[1] // 2, 2).mean((1, 3))
    glat = llat[: (len(llat) // 2) * 2].reshape(-1, 2).mean(1)
    glon = llon[: (len(llon) // 2) * 2].reshape(-1, 2).mean(1)
    dl = abs(glat[1] - glat[0]) * 111.2
    k = int(np.ceil(r_km / dl))
    kx = int(np.ceil(r_km / (dl * 0.5)))   # wide enough up to 60 deg latitude
    acc = np.zeros_like(L)
    cnt = np.zeros_like(L)
    coslat = np.cos(np.radians(glat))[:, None]
    for dy in range(-k, k + 1):
        Ly = np.roll(L, dy, axis=0)
        vy = np.ones(L.shape[0], bool)
        if dy > 0:
            vy[:dy] = False
        elif dy < 0:
            vy[dy:] = False
        for dx in range(-kx, kx + 1):
            inside = ((dy * dl) ** 2 + (dx * dl * coslat) ** 2 <= r_km ** 2) & vy[:, None]
            if inside.any():
                acc += np.where(inside, np.roll(Ly, dx, axis=1), 0)
                cnt += inside
    share = acc / np.maximum(cnt, 1)
    f = interp2d(glat, glon, share, kx=1, ky=1)
    out = np.clip(f(lat, np.asarray(lon) % 360), 0, 1)
    _land_share_cache[key] = out
    return out
