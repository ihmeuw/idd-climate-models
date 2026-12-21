import dask
import datetime
import numpy as np
import os
import xarray as xr

# Lazy import: only import namelist when functions need it (not at module level)
# This allows Dask workers to import this module without having namelist_loader
from dask.distributed import LocalCluster, Client
from ..util import input

"""
Returns the name of the file containing environmental wind statistics.
"""
def get_env_wnd_fn(namelist_dict):
    fn_out = '%s/env_wnd_%s_%d%02d_%d%02d.nc' % (namelist_dict['output_directory'], namelist_dict['exp_prefix'],
                                                 namelist_dict['start_year'], namelist_dict['start_month'],
                                                 namelist_dict['end_year'], namelist_dict['end_month'])
    return(fn_out)

"""
Generates variable names in the monthly mean wind vector.
"""
def wind_mean_vector_names(namelist_dict):
    p_lvls = namelist_dict['steering_levels']
    var_names = sum([['ua%s' % x, 'va%s' % x] for x in p_lvls], [])
    var_Mean = [x + '_Mean' for x in var_names]
    return var_Mean

"""
Generates variable names in the monthly wind covariance matrix.
"""
def wind_cov_matrix_names(namelist_dict):
    p_lvls = namelist_dict['steering_levels']
    var_names = sum([['ua%s' % x, 'va%s' % x] for x in p_lvls], [])
    var_Mean = [x + '_Mean' for x in var_names]
    var_Var = [['' for i in range(len(var_names))] for j in range(len(var_names))]
    for i in range(len(var_names)):
        for j in range(0, i+1):
            if i == j:
                var_Var[i][j] = var_names[i] + '_Var'
            else:
                var_Var[i][j] = var_names[i] + '_' + var_names[j] + '_cov'
    return var_Var

"""
Extracts the deep-layer from the wind vector 'env_wnds',
which is assumed to be a 2-D array of dimensions (time, nWLvl).
Used to generate deep-layer shear.
"""
def deep_layer_winds(env_wnds, namelist_dict):
    var_names = wind_mean_vector_names(namelist_dict)
    u250 = env_wnds[:, var_names.index('ua250_Mean')]
    v250 = env_wnds[:, var_names.index('va250_Mean')]
    u850 = env_wnds[:, var_names.index('ua850_Mean')]
    v850 = env_wnds[:, var_names.index('va850_Mean')]
    return (u250, v250, u850, v850)

"""
Read the mean and covariance of the upper/lower level zonal and meridional winds.
"""
def read_env_wnd_fn(fn_wnd_stat, namelist_dict, dt_s = None, dt_e = None):
    var_Mean = wind_mean_vector_names(namelist_dict)
    var_Var = wind_cov_matrix_names(namelist_dict)

    if dt_s is None:
        ds = xr.open_dataset(fn_wnd_stat)
    else:
        ds = xr.open_dataset(fn_wnd_stat).sel(time = slice(dt_s, dt_e))
    wnd_Mean = [ds[x] for x in var_Mean]
    wnd_Cov = [['' for i in range(len(var_Mean))] for j in range(len(var_Mean))]
    for i in range(len(var_Mean)):
        for j in range(len(var_Mean)):
            if j > i:
                wnd_Cov[i][j] = ds[var_Var[j][i]]
            else:
                wnd_Cov[i][j] = ds[var_Var[i][j]]

    return (wnd_Mean, wnd_Cov)

"""
Generate the wind mean and covariance matrices used to advect
tropical cyclones.
"""
def gen_wind_mean_cov(namelist_dict):
    fn_out = get_env_wnd_fn(namelist_dict)
    print(f"[DEBUG] gen_wind_mean_cov: fn_out = {fn_out}")
    
    if os.path.exists(fn_out):
        print(f"[DEBUG] gen_wind_mean_cov: Output file exists, returning early")
        return

    # Since the operations are massively parallelized, we want individual
    # control over the files being opened.
    print(f"[DEBUG] gen_wind_mean_cov: Getting u_key...")
    u_key = namelist_dict['var_keys'][namelist_dict['dataset_type']]['u']
    print(f"[DEBUG] gen_wind_mean_cov: u_key = {u_key}")
    
    print(f"[DEBUG] gen_wind_mean_cov: Finding ua files...")
    fns_ua = input._glob_prefix(u_key, namelist_dict)
    print(f"[DEBUG] gen_wind_mean_cov: Found {len(fns_ua)} ua files")
    for fn in fns_ua:
        print(f"[DEBUG]   - {fn}")
    
    print(f"[DEBUG] gen_wind_mean_cov: Getting v_key...")
    v_key = namelist_dict['var_keys'][namelist_dict['dataset_type']]['v']
    print(f"[DEBUG] gen_wind_mean_cov: v_key = {v_key}")
    
    print(f"[DEBUG] gen_wind_mean_cov: Finding va files...")
    fns_va = input._glob_prefix(v_key, namelist_dict)
    print(f"[DEBUG] gen_wind_mean_cov: Found {len(fns_va)} va files")
    for fn in fns_va:
        print(f"[DEBUG]   - {fn}")

    print(f"[DEBUG] gen_wind_mean_cov: Creating LocalCluster...")
    # Add remaining keys needed by workers to the dict
    worker_namelist_dict = {
        **namelist_dict,
        'u_key': u_key,
        'v_key': v_key,
        'lon_key': namelist_dict['var_keys'][namelist_dict['dataset_type']]['lon'],
        'lat_key': namelist_dict['var_keys'][namelist_dict['dataset_type']]['lat'],
        'lvl_key': namelist_dict['var_keys'][namelist_dict['dataset_type']]['lvl'],
    }
    
    cl_args = {'n_workers': namelist_dict['n_procs'],
               'processes': True,
               'threads_per_worker': 1}
    lazy_results = []
    
    with LocalCluster(**cl_args) as cluster, Client(cluster) as client:
        print(f"[DEBUG] gen_wind_mean_cov: Cluster created, scheduling tasks...")
        
        for i in range(min(len(fns_ua), len(fns_va))):
            print(f"[DEBUG] gen_wind_mean_cov: Scheduling task {i}")
            lazy_result = dask.delayed(wnd_stat_wrapper)(
                (fns_ua[i], fns_va[i]),
                worker_namelist_dict
            )
            lazy_results.append(lazy_result)
        
        print(f"[DEBUG] gen_wind_mean_cov: Computing {len(lazy_results)} tasks...")
        out = dask.compute(*lazy_results)
        
        print(f"[DEBUG] gen_wind_mean_cov: Compute finished, filtering results...")
        out_fns = [x for x in out if x is not None]
        print(f"[DEBUG] gen_wind_mean_cov: out_fns has {len(out_fns)} files")
        for fn in out_fns:
            print(f"[DEBUG]   - {fn}")

    # Combine all intermediate files into one dataset, and delete
    print(f"[DEBUG] gen_wind_mean_cov: Opening {len(out_fns)} intermediate files...")
    ds = input._open_fns(out_fns)
    da = ds['wnd_stats']

    var_Mean = wind_mean_vector_names(namelist_dict)
    var_Var = sum([[x for x in y if len(x) > 0] for y in wind_cov_matrix_names(namelist_dict)], [])
    var_names = var_Mean + var_Var
    var_dict = dict()
    for i in range(len(var_names)):
        var_dict[var_names[i]] = da[:, i, :, :].rename(var_names[i])
    # Load the combined statistics (small: one value per month and grid cell) before closing the
    # intermediate files; writing the lazy dataset after ds.close() could stall on the cluster.
    ds_e = xr.Dataset(data_vars = var_dict).compute(scheduler = 'synchronous')
    ds.close()

    # Write under a temporary name and rename when complete: a killed job must not leave a partial
    # file, because a rerun skips this step whenever fn_out exists.
    fn_tmp = fn_out + '.tmp'
    ds_e.to_netcdf(fn_tmp, mode = 'w')
    os.replace(fn_tmp, fn_out)
    print('Saved %s' % fn_out)

    # Remove intermediate files
    for fn in out_fns:
        os.remove(fn)

def wnd_stat_wrapper(args, namelist_dict):
    print(f"[DEBUG] wnd_stat_wrapper: START")
    fn_u, fn_v = args
    print(f"[DEBUG] wnd_stat_wrapper: fn_u = {os.path.basename(fn_u)}")
    print(f"[DEBUG] wnd_stat_wrapper: fn_v = {os.path.basename(fn_v)}")

    # Use passed-in namelist dict - no imports needed!
    import calendar
    dt_start = datetime.datetime(namelist_dict['start_year'], namelist_dict['start_month'], 1)
    N_day = calendar.monthrange(namelist_dict['end_year'], namelist_dict['end_month'])[1]
    dt_end = datetime.datetime(namelist_dict['end_year'], namelist_dict['end_month'], N_day)
    print(f"[DEBUG] wnd_stat_wrapper: Time bounds: {dt_start} to {dt_end}")
    
    ds_ua = input._load_var_daily(fn_u)
    ds_va = input._load_var_daily(fn_v)
    ua = ds_ua[namelist_dict['u_key']]
    va = ds_va[namelist_dict['v_key']]
    print(f"[DEBUG] wnd_stat_wrapper: Loaded u and v data")

    # Find all of the months to average over.
    dts = input.convert_to_datetime(ds_ua, ds_ua['time'].values)
    dt_start = max([dt_start, dts[0]])
    t_months = [dt_start]
    while t_months[-1] <= min([dt_end, dts[-1]]):
        cYear = t_months[-1].year
        cMonth = t_months[-1].month
        if cMonth == 12:
            t_months.append(datetime.datetime(cYear + 1, 1, 15))
        else:
            t_months.append(datetime.datetime(cYear, cMonth + 1, 15))

    t_months = t_months[0:-1]
    nMonths = len(t_months)
    print(f"[DEBUG] wnd_stat_wrapper: nMonths = {nMonths}")

    # No computations found for this file.
    if nMonths == 0:
        print(f"[DEBUG] wnd_stat_wrapper: nMonths == 0, returning None")
        return

    # Compute mean and covariances for upper and lower level horizontal winds.
    out = [0]*nMonths
    for i in range(nMonths):
        out[i] = calc_wnd_stat(ua, va, t_months[i], namelist_dict)

    # Save the results using an intermediate file.
    da_wnd = xr.DataArray(data = xr.concat(out, dim = "time").data,
                          dims = ['time', 'stat', 'lat', 'lon'],
                          coords = dict(lon = ("lon", ds_ua[namelist_dict['lon_key']].data),
                                        lat = ("lat", ds_ua[namelist_dict['lat_key']].data),
                                        time = ("time", input.convert_from_datetime(ds_ua, t_months).astype('datetime64[ns]'))))
    ds_wnd = da_wnd.to_dataset(name='wnd_stats')
    fn_ds_wnd = '%s/env_wnd_%s_p%d%02d_%d%02d.nc' % (namelist_dict['output_directory'], namelist_dict['exp_prefix'],
                                                     t_months[0].year, t_months[0].month,
                                                     t_months[-1].year, t_months[-1].month)
    ds_wnd.to_netcdf(fn_ds_wnd)
    return fn_ds_wnd

"""
Computes mean and covariance of environmental winds across a month.
"""
def calc_wnd_stat(ua, va, dt, namelist_dict):
    cYear = dt.year
    cMonth = dt.month

    if cMonth == 12:
        tEnd = datetime.datetime(cYear + 1, 1, 1)
    else:
        tEnd = datetime.datetime(cYear, cMonth + 1, 1)
    month_mask = ((input.convert_to_datetime(ua, ua['time'].values) >= datetime.datetime(cYear, cMonth, 1)) &
                  (input.convert_to_datetime(ua, ua['time'].values) < tEnd))

    lvl_key = namelist_dict['lvl_key']  # Use dict instead of calling getter
    lvl = ua[lvl_key]
    if lvl.units in ['millibars', 'hPa']:
        p_upper = 250; p_lower = 850;
    else:
        p_upper = 25000; p_lower = 85000;

    # RCR: Added rounding to ensure compatibility with float precision issues.
    # Create a new index by rounding the existing plev coordinate values
    rounded_plev = ua[lvl_key].round(0) 
    
    # Assign the new, clean coordinate index to the DataArrays
    ua = ua.assign_coords({lvl_key: rounded_plev})
    va = va.assign_coords({lvl_key: rounded_plev})

    # If time step is less than one day, group by day.
    dt_step = (np.timedelta64(1, 'D') - (ua['time'][1] - ua['time'][0]).data) / np.timedelta64(1, 's')
    if dt_step > 0:  # upstream fix a540a1e (7 May 2026): sub-daily winds are averaged to daily
        ua_month = ua.sel(time = month_mask).groupby("time.day").mean(dim = 'time')
        va_month = va.sel(time = month_mask).groupby("time.day").mean(dim = 'time')
        t_unit = 'day'
    else:
        ua_month = ua.sel(time = month_mask)
        va_month = va.sel(time = month_mask)
        t_unit = 'time'

    # Compute the daily averages
    ua250_month = ua_month.sel({lvl_key: p_upper}) 
    va250_month = va_month.sel({lvl_key: p_upper})
    ua850_month = ua_month.sel({lvl_key: p_lower})
    va850_month = va_month.sel({lvl_key: p_lower})

    month_wnds = [ua250_month, va250_month,
                  ua850_month, va850_month]
    month_mean_wnds = [0] * len(month_wnds)
    month_var_wnds = [[np.empty(0) for i in range(len(month_wnds))] for j in range(len(month_wnds))]
    for i in range(len(month_wnds)):
        month_mean_wnds[i] = month_wnds[i].mean(dim = t_unit)
        for j in range(0, i+1):
            if i == j:
                month_var_wnds[i][j] = month_wnds[i].var(dim = t_unit)
            else:
                month_var_wnds[i][j] = xr.cov(month_wnds[i], month_wnds[j], dim = t_unit)

    wnd_vars = [[x for x in y if len(x) > 0] for y in month_var_wnds]
    stats = sum(wnd_vars, month_mean_wnds)
    wnd_stats = np.zeros((len(stats),) + month_mean_wnds[0].shape)
    for i in range(len(stats)):
        wnd_stats[i, :, :] = stats[i]

    # Extract lon and lat keys from namelist_dict instead of calling getter functions
    lon_key = namelist_dict['var_keys'][namelist_dict['dataset_type']]['lon']
    lat_key = namelist_dict['var_keys'][namelist_dict['dataset_type']]['lat']
    
    wnd_stats = xr.DataArray(
            data = wnd_stats,
            dims = ["stat", "lat", "lon"],
            coords = dict(
                lon=(ua[lon_key].values),
                lat=(ua[lat_key].values)))

    return wnd_stats
