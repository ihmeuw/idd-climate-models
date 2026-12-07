"""Helpers for notebooks/2026_12_01_tc_risk_fixes.ipynb: tune tc_risk fixes 3, 4 and 6 in the East Pacific (EP).

Each setting ("variant") is run through tc_risk's own code (src/idd_climate_models/tc_risk_vendored) on the same
candidate seeds: same position, month, starting wind and random wind draw (Fourier phases). Differences between
variants therefore come only from the knobs. Seeds and their random draws come from the earlier re-run
(/mnt/share/scratch/users/mfiking/tc_risk_diag/sim/out/sim_<year>_<chunk>.npz, ERA5 0.25 v4 inputs, 1991-2020,
5,000 candidates per year and chunk). Seeds that failed tc_risk's PI or ventilation test as run are skipped: no
knob here can make them pass (fix 3 only lowers PI), so skipping them changes no result.

Knobs (keys of a variant dict; leave a key out for tc_risk's own behaviour):
  Fix 3, coastal PI for developing storms (code change in intensity/coupled_fast.py)
    coast_r_km     radius of the land share around the storm centre (km). Off when missing.
    coast_alpha    strength: PI x max(0, 1 - coast_alpha x land share). Default 1.
    coast_v_ms     the penalty applies while the axisymmetric wind is below this (m/s). Missing: every storm.
    coast_ramp_ms  width (m/s) over which the penalty fades to zero above coast_v_ms. Default 0 (a step).
  Fix 4, steering weights (config: y_alpha, m_alpha, alpha_min, alpha_max)
    w850, w250     constant weights at every intensity.
    w_scale        instead: multiply tc_risk's intensity-dependent weights by this.
  Fix 6, drift (code change in track/bam_track.py: per-basin u_beta, v_beta)
    u_beta         zonal drift (m/s, negative = west), times cos(lat). tc_risk: -1.0
    v_beta         poleward drift (m/s), times cos(lat). tc_risk: 2.5
    v_beta_slope   change of v_beta per degree of latitude away from 20 deg (m/s per deg). Default 0.
  Intensity (option 2, config only; tested outside the notebook for now)
    h_bl           EP boundary-layer depth atm_bl_depth (m). tc_risk: 1400. Thinner = faster strengthening and decay.
    PI_reduc       factor on potential intensity. tc_risk: 0.8
    log_chi_fac, chi_fac   dry-air transform chi' = exp(ln(chi) + log_chi_fac) + chi_fac. tc_risk: 0.5, 1.3
  Paper vs code checks
    v2d            survival threshold at day 2 (m/s). Code: 6.5; paper: 7
    alpha_cfg      dict overriding y_alpha, m_alpha, alpha_min, alpha_max (steering weights by intensity)
  Other
    T_days         period of the random wind series (days). tc_risk: 20
    rw_scale       multiply tc_risk's random wind (the day-to-day part around the monthly mean) by this. Default 1.
                   Applies to steering and to shear (ventilation, the seed's ventilation test), as in tc_risk.
    rw_steer_only  True: apply rw_scale to steering only; shear keeps the full random wind.

Use from the notebook: submit(), wait(), load(), summarize(), score(). Slurm tasks call this file as a script.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/mnt/share/homes/mfiking/github_repos/idd-climate-models")
SIM = Path("/mnt/share/scratch/users/mfiking/tc_risk_diag/sim")
BATCHES = Path("/mnt/share/scratch/users/mfiking/tc_risk_diag/tuning")
RUN = Path("/mnt/share/scratch/users/mfiking/era5_tc_risk_run_v4_deg0p25/tc_risk/output/era5/ERA5/deg0p25/historical")
TE = Path("/mnt/share/scratch/users/mfiking/track_explorer/data")
PYTHON = "/mnt/share/code/mfiking/miniconda3/envs/tropical_cyclones/bin/python"
KT = 1.943844
N_WAVES = 15
STEP_H = 3   # metrics use every 3rd hourly point: IBTrACS positions are 3-hourly, so landfall is judged the same way
YEARS = list(range(1991, 2021))

# Real EP storms, IBTrACS v04r01 1980-2025 (wind = max of USA and WMO), same definitions as the simulated metrics.
# Computed in tc_risk_diag/sim/post.py (storms_ib.parquet + IBTrACS for the 64 kt landfall).
REAL = {"gen100": 0.038, "gen300": 0.244, "landfall": 0.123, "landfall64": 0.058, "speed": 4.83, "h_to_land": 66.0,
        # lifetime peak (kt) of storms reaching 34 kt, 3-hourly; share of landfalls that are hurricanes
        # (tc_risk_diag/tuning/diag_landfall_intensity.py)
        "peak_p75": 100.0, "peak_p90": 125.0, "peak_ge64": 0.544, "hurr_share": 0.47}
# tc_risk as run, full ERA5 0.25 v4 run (draws 0-9, 1980-2025), for reference.
AS_RUN_FULL = {"gen100": 0.229, "gen300": 0.394, "landfall": 0.369, "speed": 5.75, "h_to_land": 26.0}

# The settings published on the explainer page, for reference.
PAGE_PACKAGE = {"coast_r_km": 100, "coast_alpha": 1.0, "coast_v_ms": 17.5, "w850": 0.40, "w250": 0.28,
                "u_beta": -2.52, "v_beta": 1.68}
FIT_WEIGHTS = {"all basins": (0.40, 0.28), "EP": (0.44, 0.20)}   # (850, 250) from the real-storm steering fit
FIT_DRIFT = {"all basins": (-1.20, 2.16), "EP": (-2.52, 1.68)}    # (u, v) from the same fit
# Other basins (3 Dec 2026): IBTrACS targets per basin, same definitions, written by allbasins/pipeline.py targets.
REAL_BY_BASIN = Path("/mnt/share/scratch/users/mfiking/tc_risk_diag/allbasins/real_targets.json")


def real_for(basin):
    """IBTrACS targets for one basin: REAL for EP (the tuning's own values), else allbasins/real_targets.json."""
    if basin == "EP":
        return REAL
    return json.load(open(REAL_BY_BASIN))[basin]


def seed_file(basin, year, chunk):
    """Candidate seeds of one basin, year and chunk (sim/sim_ep.py; EP files sit directly in sim/out)."""
    return SIM / "out" / ("" if basin == "EP" else basin) / f"sim_{year}_{chunk}.npz"

# ---------------------------------------------------------------------------------------------------------------
# metrics


_R = {}


def _rasters():
    if not _R:
        _R["country"] = np.load(TE / "country_raster.npy")
        _R["dist"] = np.load(TE / "dist_km.npy")
    return _R["country"], _R["dist"]


def raster(x, y):
    """Land flag and distance to land (km) from the IHME admin0 raster (0.05 deg, rows from 70N, cols from 0E)."""
    cr, dk = _rasters()
    r = ((70.0 - y) / 0.05).astype(int)
    c = ((x % 360) / 0.05).astype(int) % 7200
    ok = (r >= 0) & (r < 2600)
    land = np.zeros(len(x), bool)
    dist = np.full(len(x), 65000.0)
    land[ok] = cr[r[ok], c[ok]] > 0
    dist[ok] = dk[r[ok], c[ok]]
    return land, dist


def storm_metrics(lon, lat, vmax_ms, dt_h):
    """Genesis = first point at >= 34 kt. Landfall = centre over land at >= 34 kt after genesis."""
    x, y, v = np.asarray(lon, float), np.asarray(lat, float), np.asarray(vmax_ms, float) * KT
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    x, y, v = x[ok], y[ok], v[ok]
    s = v >= 34
    if len(x) < 2 or not s.any():
        return None
    land, dist = raster(x, y)
    i0 = int(np.argmax(s))
    after = s & land & (np.arange(len(x)) >= i0)
    il = int(np.argmax(after)) if after.any() else -1
    seg = np.hypot(np.diff(x) * 111.2 * np.cos(np.radians((y[1:] + y[:-1]) / 2)), np.diff(y) * 111.2)
    both = s[1:] & s[:-1]
    return {"seed_dist": float(dist[0]), "gen_dist": float(dist[i0]), "landfall": bool(after.any()),
            "landfall64": bool((after & (v >= 64)).any()), "h_to_land": (il - i0) * dt_h if il >= 0 else np.nan,
            "land_lon": float(x[il]) if il >= 0 else np.nan, "land_lat": float(y[il]) if il >= 0 else np.nan,
            "land_kt": float(v[il]) if il >= 0 else np.nan, "peak_kt": float(v.max()),
            "speed": float(seg[both].mean() / (dt_h * 3.6)) if both.any() else np.nan}


# ---------------------------------------------------------------------------------------------------------------
# simulation (runs inside Slurm tasks, tropical_cyclones environment)


def land_share(lon, lat, r_km):
    """Share of land within r_km of each point of the (lat, lon) grid, from tc_risk's 0.125 deg land mask."""
    import xarray as xr
    from scipy.interpolate import RectBivariateSpline
    ld = xr.open_dataset("/mnt/share/homes/bcreiner/repos/tropical_cyclone_risk/intensity/data/land.nc")
    L = ld.land.values.astype(np.float32)
    llat, llon = ld.lat.values, ld.lon.values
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
    f = RectBivariateSpline(glat, glon, share, kx=1, ky=1)
    return np.clip(f(lat, lon % 360), 0, 1)


def fourier(phases, T_days, t_s):
    """tc_risk's random wind series (track/bam_track.py gen_f) with given phases."""
    n = np.arange(1, N_WAVES + 1)
    amp = np.sqrt(2 / np.sum(n ** -3.0)) * n ** -1.5
    T = T_days * 86400.0
    return np.stack([np.sum(amp[:, None] * np.sin(2 * np.pi * (np.outer(n, t_s) / T + ph[:, None])), axis=0)
                     for ph in phases])


class CoastPI:
    """PI field seen by tc_risk: PI x scale (PI_reduc knob) x max(0, 1 - k x land share) (fix 3; k set from the wind)."""

    def __init__(self, f_pi, f_share=None, scale=1.0):
        self.f_pi, self.f_share, self.k, self.scale = f_pi, f_share, 0.0, scale

    def ev(self, x, y):
        p = self.f_pi.ev(x, y)
        if self.scale != 1.0:
            p = p * self.scale
        if self.k == 0 or self.f_share is None:
            return p
        return p * np.maximum(0.0, 1.0 - self.k * np.clip(self.f_share.ev(x, y), 0, 1))


def chi_field(mo, lcf, cf):
    """tc_risk's dry-air field for one month with given log_chi_fac and chi_fac (compute.py line 185), cached."""
    from scipy.interpolate import RectBivariateSpline
    key = (float(lcf), float(cf))
    if key not in mo["f_chi"]:
        c = np.maximum(np.minimum(np.exp(np.log(mo["chi_raw"] + 1e-3) + lcf) + cf, 5), 1e-5)
        lon_b, lat_b, cb = mo["b"].transform_global_field(mo["lon"], mo["lat"], c)
        mo["f_chi"][key] = RectBivariateSpline(lon_b, lat_b, cb.T, kx=1, ky=1)
    return mo["f_chi"][key]


def setup(year, radii, basin="EP"):
    """Copy of util/compute.py run_tracks setup for one basin and year (inputs and saved config of the ERA5 v4 run)."""
    import copy
    import datetime
    from scipy.interpolate import RectBivariateSpline
    sys.path.insert(0, str(REPO / "src"))
    from idd_climate_models.tc_risk_vendored.util import compute, basins, input as tcinput, mat
    from idd_climate_models.tc_risk_vendored.intensity import coupled_fast, ocean
    from idd_climate_models.tc_risk_vendored.thermo import calc_thermo
    from idd_climate_models.tc_risk_vendored.track import env_wind
    from idd_climate_models.tc_risk_vendored.intensity import geo
    for c in (geo._bathy_cache, geo._land_cache, geo._drag_cache):
        c.pop("TC_Basin", None)   # geo caches basin-cut fields under the class name, not the basin: clear per setup
    cfg = json.load(open(RUN / f"{year}-{year}/{basin}/config.json"))
    b = basins.TC_Basin(basin, cfg)
    ds = compute.load_dataset_safe(calc_thermo.get_fn_thermo(cfg))
    dtb = tcinput.convert_from_datetime(ds, [datetime.datetime(year - 1, 12, 31), datetime.datetime(year, 12, 31)])
    ds = ds.sel(time=slice(dtb[0], dtb[1])).load()
    lon, lat = ds["lon"].data, ds["lat"].data
    mld = ocean.mld_climatology(year, basins.TC_Basin("GL", cfg))
    strat = ocean.strat_climatology(year, basins.TC_Basin("GL", cfg))
    vpot = ds["vmax"] * cfg["PI_reduc"] * np.sqrt(cfg["Ck"] / cfg["Cd"])
    rh_mid, chi = ds["rh_mid"], ds["chi"]
    if (lat[0] - lat[1]) > 0:
        vpot = vpot.reindex({"lat": lat[::-1]})
        rh_mid = rh_mid.reindex({"lat": lat[::-1]})
        chi = chi.reindex({"lat": lat[::-1]})
        lat = lat[::-1]
    shares = {}
    for r in sorted(set(radii)):
        lon_b, lat_b, sb = b.transform_global_field(lon, lat, land_share(lon, lat, r))
        shares[r] = RectBivariateSpline(lon_b, lat_b, sb.T, kx=1, ky=1)
    fn_wnd = env_wind.get_env_wnd_fn(cfg)
    ds_wnd = compute.load_dataset_safe(fn_wnd)
    months = []
    for i in range(12):
        dtm = tcinput.convert_from_datetime(ds_wnd, [datetime.datetime(year, i + 1, 15)])[0].astype("datetime64[ns]")
        vpot_m = np.nan_to_num(vpot.interp(time=dtm).data, 0)
        rh_m = rh_mid.interp(time=dtm).data
        chi_m = chi.interp(time=dtm).data
        chi_m[np.isnan(chi_m)] = 5
        chi_raw = chi_m.copy()
        chi_m = np.maximum(np.minimum(np.exp(np.log(chi_m + 1e-3) + cfg["log_chi_fac"]) + cfg["chi_fac"], 5), 1e-5)
        mld_m = mat.interp_2d_grid(mld["lon"], mld["lat"], np.nan_to_num(mld[:, :, i]), lon, lat)
        strat_m = mat.interp_2d_grid(strat["lon"], strat["lat"], np.nan_to_num(strat[:, :, i]), lon, lat)
        fast = coupled_fast.Coupled_FAST(fn_wnd, b, dtm, copy.deepcopy(cfg))
        fast.init_fields(lon, lat, chi_m, vpot_m, mld_m, strat_m)
        months.append({"fast": fast, "f_pi": fast.f_vpot, "m_init_fx": mat.interp2_fx(lon, lat, rh_m), "chi_raw": chi_raw,
                       "b": b, "lon": lon, "lat": lat, "f_chi": {(float(cfg["log_chi_fac"]), float(cfg["chi_fac"])): fast.f_chi}})
    return cfg, shares, months


def run_one(cfg, mo, shares, lo, la, v0, phases, var, basin="EP"):
    """One seed under one variant. Returns (outcome, (lon, lat, vmax m/s) hourly or None). Mirrors compute.py 239-282."""
    from idd_climate_models.tc_risk_vendored.util import compute
    from idd_climate_models.tc_risk_vendored.wind import tc_wind
    fast = mo["fast"]
    nd = fast.namelist_dict
    for k in ("dydt", "_step_bam_track"):
        fast.__dict__.pop(k, None)
    # fix 4: steering weights
    if var.get("alpha_cfg"):
        a = var["alpha_cfg"]
        nd["y_alpha"], nd["m_alpha"], nd["alpha_min"], nd["alpha_max"] = a["y_alpha"], a["m_alpha"], a["alpha_min"], a["alpha_max"]
    elif var.get("w850") is not None:
        w = [var["w250"], var["w850"]]
        nd["y_alpha"], nd["m_alpha"], nd["alpha_min"], nd["alpha_max"] = w, [0.0, 0.0], w, w
    else:
        s = var.get("w_scale", 1.0)
        nd["y_alpha"] = [a * s for a in cfg["y_alpha"]]
        nd["m_alpha"] = [a * s for a in cfg["m_alpha"]]
        nd["alpha_min"] = [a * s for a in cfg["alpha_min"]]
        nd["alpha_max"] = [a * s for a in cfg["alpha_max"]]
    # fix 6: drift
    ub, vb = var.get("u_beta", cfg["u_beta"]), var.get("v_beta", cfg["v_beta"])
    fast.u_beta, fast.v_beta = ub, vb
    slope = var.get("v_beta_slope", 0.0)
    rw = float(var.get("rw_scale", 1.0))
    steer_only = bool(var.get("rw_steer_only", False)) and rw != 1.0
    if slope or steer_only:
        import datetime

        def step(clon, clat, ts, coefs):
            if np.abs(clat) >= 80:
                return (np.zeros(2), np.zeros(fast.nWLvl))
            wnds = fast._env_winds(clon, clat, ts)
            sw = wnds
            if steer_only:   # steering sees the monthly mean + rw x random wind; shear (returned wnds) the full wind
                wm, _ = fast.interp_wnd_mean_cov(clon, clat, fast.datetime_start + datetime.timedelta(seconds=ts))
                sw = wm + rw * (wnds - wm)
            wl = np.cos(np.deg2rad(clat))
            vb_lat = vb + slope * (np.abs(clat) - 20.0)
            return (np.array([np.dot(sw[fast.u_Mean_idxs], coefs) + ub * wl,
                              np.dot(sw[fast.v_Mean_idxs], coefs) + np.sign(clat) * vb_lat * wl]), wnds)
        fast._step_bam_track = step
    # intensity knobs (option 2): dry air, PI factor, boundary layer
    fast.f_chi = chi_field(mo, var.get("log_chi_fac", cfg["log_chi_fac"]), var.get("chi_fac", cfg["chi_fac"]))
    scale = var.get("PI_reduc", cfg["PI_reduc"]) / cfg["PI_reduc"]
    # fix 3: coastal PI for developing storms
    r = var.get("coast_r_km")
    if r:
        pf = CoastPI(mo["f_pi"], shares[r], scale)
        alpha = var.get("coast_alpha", 1.0)
        vthr, ramp = var.get("coast_v_ms"), var.get("coast_ramp_ms", 0.0)

        def gain(v):
            if vthr is None or v < vthr:
                return 1.0
            return max(0.0, 1.0 - (v - vthr) / ramp) if ramp else 0.0
        pf.k = alpha * gain(v0)
        fast.f_vpot = pf
        bound = type(fast).dydt.__get__(fast)

        def dydt(t, y):
            pf.k = alpha * gain(y[2])
            return bound(t, y)
        fast.dydt = dydt
    elif scale != 1.0:
        fast.f_vpot = CoastPI(mo["f_pi"], None, scale)
    else:
        fast.f_vpot = mo["f_pi"]
    # random wind
    Fs = fourier(phases, var.get("T_days", cfg["T_days"]), fast.t_s)
    if rw != 1.0 and not steer_only:
        Fs = Fs * rw   # the random wind is wnd_mean + chol(cov) @ Fs, so this scales the random part only
    fast.gen_synthetic_f = lambda: Fs
    # tc_risk's seed tests and storm tests
    if float(fast.f_vpot.ev(lo, la)) <= 35:
        return "pi", None
    m0 = np.maximum(0, compute.default_f_mInit(float(mo["m_init_fx"].ev(lo, la))))
    fast.h_bl = var.get("h_bl", cfg["atm_bl_depth"][basin])
    res = fast.gen_track(lo, la, v0, m0)
    if r:
        pf.k = alpha
    if res is None:
        return "vent", None
    tl, ta, vt = res.y[0], res.y[1], res.y[2]
    if not (np.any(vt >= cfg["seed_v_threshold_ms"]) and np.interp(2 * 86400, res.t, vt) >= var.get("v2d", cfg["seed_v_2d_threshold_ms"])):
        return "weak", None
    env = np.array([fast._env_winds(tl[i], ta[i], fast.t_s[i]) for i in range(len(tl))])
    vmax = np.asarray(tc_wind.axi_to_max_wind(tl, ta, fast.dt_track, vt, env)).reshape(-1)
    if np.nanmax(vmax) < cfg["seed_vmax_threshold_ms"]:
        return "vmax", None
    return "tc", (tl, ta, vmax)


def run_task(batch, year, chunk, group, n_groups, limit=None):
    """Slurm task: all candidates of one year and chunk, the variants of one group. Writes storms to CSV."""
    bdir = BATCHES / batch
    variants = json.load(open(bdir / "variants.json"))
    names = sorted(variants)[group::n_groups]
    basin = (bdir / "basin.txt").read_text().strip() if (bdir / "basin.txt").exists() else "EP"
    base = np.load(seed_file(basin, year, chunk))
    vnames = [str(v) for v in base["variants"]]
    keep = np.where(~np.isin(base["outcome"][:, vnames.index("orig")], ["pi", "vent"]))[0]
    if any(k in v for v in variants.values() for k in ("PI_reduc", "chi_fac", "log_chi_fac", "rw_scale")):
        keep = np.arange(len(base["seed"]))   # these knobs can let seeds pass that failed tc_risk's seed tests as run
    if limit:
        keep = keep[:limit]
    seed, phases = base["seed"], base["phases"]
    t0 = time.time()
    cfg, shares, months = setup(year, [variants[n]["coast_r_km"] for n in names if variants[n].get("coast_r_km")], basin)
    print(f"setup {time.time() - t0:.0f}s, {len(keep)} candidates, {len(names)} variants", flush=True)
    rows, counts, tracks = [], {n: {} for n in names}, {}
    for j, i in enumerate(keep):
        lo, la, mon, v0 = seed[i, 0], seed[i, 1], int(seed[i, 2]), seed[i, 3]
        for n in names:
            oc, tr = run_one(cfg, months[mon - 1], shares, lo, la, v0, phases[i], variants[n], basin)
            counts[n][oc] = counts[n].get(oc, 0) + 1
            if tr is not None:
                x, y, v = (np.asarray(a)[::STEP_H] for a in tr)
                tracks[f"{n}|{i}"] = np.stack([x, y, v]).astype(np.float32)
                m = storm_metrics(x, y, v, float(STEP_H))
                if m:
                    rows.append({"variant": n, "year": year, "chunk": chunk, "i": int(i), "month": mon, **m})
        if j % 500 == 0:
            print(f"{j}/{len(keep)} {time.time() - t0:.0f}s storms {len(rows)}", flush=True)
    out = bdir / "out"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"{year}_{chunk}_{group}.csv", index=False)
    np.savez_compressed(out / f"{year}_{chunk}_{group}_tracks.npz", **tracks)  # 3-hourly lon, lat, vmax (m/s)
    json.dump(counts, open(out / f"{year}_{chunk}_{group}.json", "w"))
    print(f"done {time.time() - t0:.0f}s, {len(rows)} storms", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# batches (notebook side)


def _tasks(years, chunks, n_groups):
    return [(y, c, g) for y in years for c in chunks for g in range(n_groups)]


def submit(batch, variants, years=YEARS, chunks=(0,), n_groups=3, mem="8G", time_limit="04:00:00", basin="EP"):
    """Write the batch and submit one Slurm array task per (year, chunk, variant group).
    If the batch already exists with the same variants, nothing is resubmitted: the existing job id is returned.
    Results go to <BATCHES>/<batch>/out/."""
    bdir = BATCHES / batch
    meta = {"variants": variants, "years": list(years), "chunks": list(chunks), "n_groups": n_groups}
    if (bdir / "batch.json").exists():
        old = json.load(open(bdir / "batch.json"))
        if old["variants"] == variants and old["years"] == meta["years"] and old["chunks"] == meta["chunks"]:
            print(f"{batch}: already submitted as job {old.get('job')}; not resubmitting")
            return old.get("job")
        raise ValueError(f"{batch} exists with different settings: use a new batch name")
    (bdir / "logs").mkdir(parents=True, exist_ok=True)
    json.dump(variants, open(bdir / "variants.json", "w"), indent=1)
    if basin != "EP":
        meta["basin"] = basin
        (bdir / "basin.txt").write_text(basin + "\n")   # read by run_task; written before any task starts
    tasks = _tasks(meta["years"], meta["chunks"], n_groups)
    (bdir / "tasks.txt").write_text("\n".join(f"{y} {c} {g}" for y, c, g in tasks) + "\n")
    script = f"""#!/bin/bash
#SBATCH -J tune_{batch}
#SBATCH -p all.q
#SBATCH -A proj_rapidresponse
#SBATCH -c 1
#SBATCH --mem={mem}
#SBATCH -t {time_limit}
#SBATCH --array=0-{len(tasks) - 1}
#SBATCH -o {bdir}/logs/task_%a.log
read Y C G < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {bdir}/tasks.txt)
cd {REPO}/notebooks
{PYTHON} tc_risk_fixes_lib.py {batch} $Y $C $G {n_groups} 2>&1 | grep --line-buffered -v "DEBUG\\|getfattr"
exit ${{PIPESTATUS[0]}}
"""
    (bdir / "run.sbatch").write_text(script)
    job = subprocess.run(["sbatch", "--parsable", str(bdir / "run.sbatch")], capture_output=True, text=True,
                         check=True).stdout.strip().split(";")[0]
    meta["job"] = job
    json.dump(meta, open(bdir / "batch.json", "w"), indent=1)
    print(f"{batch}: {len(variants)} variants, {len(tasks)} tasks, job {job}")
    return job


def status(batch):
    meta = json.load(open(BATCHES / batch / "batch.json"))
    n = len(_tasks(meta["years"], meta["chunks"], meta["n_groups"]))
    done = len(list((BATCHES / batch / "out").glob("*.json"))) if (BATCHES / batch / "out").exists() else 0
    st = subprocess.run(["sacct", "-j", str(meta["job"]), "-n", "-X", "-o", "State"], capture_output=True, text=True).stdout.split()
    return {"tasks": n, "written": done, "failed": sum(s in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED") for s in st),
            "running": sum(s in ("RUNNING", "PENDING") for s in st)}


def wait(batch, poll=60):
    """Block until every task of the batch has written its output (or the array has stopped)."""
    while True:
        s = status(batch)
        if s["written"] >= s["tasks"] or (s["running"] == 0 and s["written"] + s["failed"] >= s["tasks"]):
            print(f"{batch}: {s}")
            return s
        time.sleep(poll)


def load(*batches):
    """Storm rows of one or more batches. Variant names are prefixed with nothing; keep them unique across batches."""
    frames, settings, counts = [], {}, {}
    for batch in batches:
        bdir = BATCHES / batch
        settings.update(json.load(open(bdir / "variants.json")))
        for f in sorted((bdir / "out").glob("*.csv")):
            if f.stat().st_size > 1:
                frames.append(pd.read_csv(f))
        for f in sorted((bdir / "out").glob("*.json")):
            for n, c in json.load(open(f)).items():
                for k, v in c.items():
                    counts.setdefault(n, {}).setdefault(k, 0)
                    counts[n][k] += v
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df, settings, counts


def summarize(df):
    g = df.groupby("variant")
    t = pd.DataFrame({"storms": g.size(), "gen100": g.gen_dist.apply(lambda s: (s <= 100).mean()),
                      "gen300": g.gen_dist.apply(lambda s: (s <= 300).mean()), "landfall": g.landfall.mean(),
                      "landfall64": g.landfall64.mean(), "speed": g.speed.mean(), "h_to_land": g.h_to_land.median(),
                      "peak_kt": g.peak_kt.median(), "peak_p75": g.peak_kt.quantile(0.75),
                      "peak_p90": g.peak_kt.quantile(0.9), "peak_ge64": g.peak_kt.apply(lambda s: (s >= 64).mean())})
    t["hurr_share"] = t.landfall64 / t.landfall
    return t


# Score weights. Forward speed is in as a guard: without it the search prefers storms that race away from the coast
# (stage 1 found settings 40% faster than real storms that otherwise scored best).
TARGET_WEIGHTS = {"gen100": 1.0, "landfall": 1.0, "landfall64": 1.0, "speed": 1.0}
# Stage 1 picks the track setting on the track measures only; genesis near land is fix 3's job (stage 2).
TRACK_WEIGHTS = {"landfall": 1.0, "landfall64": 1.0, "speed": 1.0}
# Option 2 (intensity knobs): the four targets plus the strong end of the lifetime-peak distribution.
INTENSITY_WEIGHTS = {"gen100": 1.0, "landfall": 1.0, "landfall64": 1.0, "speed": 1.0, "peak_p75": 1.0, "peak_p90": 1.0}


def score(t, weights=None, real=None):
    """Distance from real storms: weighted mean of squared log ratios (sim / real). 0 is a perfect match; with the
    default four measures, 0.02 is about one measure 30% off and the rest exact. Default weights: TARGET_WEIGHTS."""
    weights = weights or TARGET_WEIGHTS
    tot = sum(weights.values())
    real = real or REAL
    s = sum(w * np.log(np.clip(t[k], 1e-4, None) / real[k]) ** 2 for k, w in weights.items()) / tot
    return s


if __name__ == "__main__":
    b, y, c, g, ng = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    lim = int(sys.argv[6]) if len(sys.argv) > 6 else None
    run_task(b, y, c, g, ng, lim)
