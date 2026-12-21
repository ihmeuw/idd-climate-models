"""
BayesPoisson time bins for the ERA5 TempestExtremes counts scaled to IBTrACS, built the same way as the GCM bins.

Input: the unrounded scaled yearly series written by 00_create_era5_te_counts.py --scale
(era5_te_scaled_yearly_<tag>.csv: year, basin, scaled_basin for the seven basins and GL), the counterpart of the GCM
combined_complete_data.csv. The binning is bcreiner's notebooks/detect_time_bins.ipynb (cell 16 TCBinDetector,
BayesPoisson only; cell 20 export), copied below without the ruptures-based methods, which the GCM export does not use:
  - one years x basins matrix of scaled_basin (GL included); breaks shared across basins
  - for k segments, a dynamic program minimises the summed Poisson negative log-likelihood with every segment
    min_size..max_size years; each candidate then has long bins split (max_size) and a short final bin merged
    (min_size); the k with the lowest Poisson BIC wins
  - per bin and basin: mean_storms = mean of the yearly values (3 decimals), int_storms = int(round(mean)),
    mae = mean absolute deviation (3 decimals)
--validate_gcm reruns this on the GCM combined_complete_data.csv and compares with bayespoisson_time_bins.csv.

--breaks_by basin --breaks_on raw (the CMIP6 production method, floor then multiply, 2026-12-16; ERA5 rerun 2026-12-20):
  a separate BayesPoisson fit for each of the seven basins on its floored, unscaled TE counts (unscaled_storms), so a
  basin's breaks come from its own counts and not from the multiplier or the other basins; each bin's mean and MAE are
  then taken from that basin's scaled series. GL is not fitted: in the one-year layout each year carries its own scaled
  GL value. tc_risk runs ERA5 as one-year periods, so each year simply takes each basin's own bin mean (no common
  segments needed). Writes the long bins file (one row per basin x its own bin) and the one-year files; no wide bins
  file (basins have different bins). Tags get _breaks_raw_basin.

Writes (create-only) to --out_dir, tag taken from the input name (era5_te_scaled_yearly_<tag>.csv):
  era5_te_bayespoisson_bins_<tag>.csv            long, GCM bins format (one row per bin x basin)
  era5_te_bayespoisson_bins_wide_<tag>.csv       wide, GCM bins format (one row per bin)
  era5_te_bayespoisson_time_bins_1yr_<tag>.csv   + _time_bins_wide_1yr_: the same counts laid out as one-year periods
                                                 (each year gets its bin's int_storms), the layout the ERA5 tc_risk
                                                 launcher reads (COUNTS_LONG). tc_risk years are independent, so this
                                                 equals running the bins split into <=5-year periods.

Run: python 00_create_era5_te_bins.py --yearly <era5_te_scaled_yearly_....csv> [--first_year 1950 --last_year 2025]
     ERA5 floor-then-multiply rerun: --yearly ..._1985_2025_ref1985_2014_..._deg0p25.csv --variant deg0p25
         --breaks_by basin --breaks_on raw
     python 00_create_era5_te_bins.py --validate_gcm
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

OUT_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/storm_counts/era5")
GCM_DIR = Path("/mnt/team/rapidresponse/pub/tropical-storms/tempestextremes/outputs/cmip6")
MIN_SIZE, MAX_SIZE = 10, 30   # as the GCM bins (notebook cell 17)
MODEL, SCENARIO, METHOD = "ERA5", "historical", "BayesPoisson"


class BayesPoissonBinner:
    """TCBinDetector from notebooks/detect_time_bins.ipynb cell 16 (BayesPoisson parts, code unchanged)."""

    def __init__(self, df, min_size=10, max_size=30):
        self.df = df
        self.years = df.index.values
        self.basins = df.columns.tolist()
        self.X = df.values  # shape: (n_years, n_basins)
        self.n = len(self.years)
        self.min_size = min_size
        self.max_size = max_size
        self.results = {}

    def _enforce_max_size(self, breaks):
        """Split any bins larger than max_size."""
        breaks = sorted(set(breaks))
        if len(breaks) == 0:
            breaks = [self.years[0], self.years[-1]]
        if breaks[0] != self.years[0]:
            breaks = [self.years[0]] + breaks
        if breaks[-1] != self.years[-1]:
            breaks = breaks + [self.years[-1]]
        year_to_idx = {y: i for i, y in enumerate(self.years)}
        idx_breaks = [year_to_idx.get(b, 0) for b in breaks]
        idx_breaks[-1] = self.n  # Last break is end
        new_breaks = [idx_breaks[0]]
        for i in range(1, len(idx_breaks)):
            start, end = idx_breaks[i-1], idx_breaks[i]
            size = end - start
            if size > self.max_size:
                n_splits = int(np.ceil(size / self.max_size))
                chunk_size = size // n_splits
                for j in range(1, n_splits):
                    new_breaks.append(start + j * chunk_size)
            new_breaks.append(end)
        new_breaks = sorted(set(new_breaks))
        return [self.years[min(b, self.n-1)] for b in new_breaks[:-1]] + [self.years[-1]]

    def _compute_fit_metrics(self, breaks):
        """Per-bin means and MAE (the parts of the notebook's metrics the export uses)."""
        year_to_idx = {y: i for i, y in enumerate(self.years)}
        idx_breaks = []
        for b in breaks[:-1]:
            if b in year_to_idx:
                idx_breaks.append(year_to_idx[b])
            else:
                raise ValueError(f"Somehow a break isn't a year in the data: {b}")
        idx_breaks.append(self.n)
        if len(idx_breaks) != len(set(idx_breaks)):
            raise ValueError(f"Somehow breaks contain duplicates: {breaks}")
        if idx_breaks != sorted(set(idx_breaks)):
            raise ValueError(f"Somehow breaks are not already in order: {breaks}")
        if idx_breaks[0] != 0:
            raise ValueError("Somehow the first break is not the first year")
        bin_stats = []
        for i in range(len(idx_breaks) - 1):
            start, end = idx_breaks[i], idx_breaks[i+1]
            if start >= end:
                continue
            bin_info = {'start_year': self.years[start],
                        'end_year': self.years[end-1] if end <= self.n else self.years[self.n-1],
                        'size': end - start, 'basin_means': {}, 'basin_mae': {}}
            for j, basin in enumerate(self.basins):
                segment = self.X[start:end, j]
                if len(segment) == 0:
                    continue
                mean_val = np.mean(segment)
                bin_info['basin_means'][basin] = mean_val
                bin_info['basin_mae'][basin] = np.mean(np.abs(segment - mean_val))
            bin_stats.append(bin_info)
        return {'bins': bin_stats, 'poisson_bic': self._compute_poisson_bic(breaks)}

    def _poisson_log_likelihood(self, data):
        data = np.asarray(data, dtype=float)
        if len(data) == 0:
            return 0
        lambda_hat = np.mean(data) + 1e-10  # MLE for Poisson rate
        ll = np.sum(data * np.log(lambda_hat) - lambda_hat - gammaln(data + 1))
        return ll

    def _compute_poisson_bic(self, breaks):
        n_bins = len(breaks) - 1
        if n_bins <= 0:
            return np.inf
        year_to_idx = {y: i for i, y in enumerate(self.years)}
        idx_breaks = [year_to_idx.get(b, 0) for b in breaks]
        if idx_breaks[-1] != self.n:
            idx_breaks[-1] = self.n
        total_ll = 0
        for j in range(len(self.basins)):
            for i in range(len(idx_breaks) - 1):
                start, end = idx_breaks[i], idx_breaks[i+1]
                segment = self.X[start:end, j]
                if len(segment) == 0:
                    continue
                total_ll += self._poisson_log_likelihood(segment)
        k = n_bins * len(self.basins)
        n_obs = self.n * len(self.basins)
        return -2 * total_ll + k * np.log(n_obs)

    def run_bayes_poisson(self, max_breaks=None):
        if max_breaks is None:
            max_breaks = max(1, self.n // self.min_size)
        best_breaks_by_k = {}
        best_bic_by_k = {}
        for k in range(1, max_breaks + 2):  # k = number of segments
            n_breaks = k - 1
            if n_breaks == 0:
                if self.n > self.max_size:
                    continue
                breaks = [self.years[0], self.years[-1]]
                best_breaks_by_k[k] = breaks
                best_bic_by_k[k] = self._compute_poisson_bic(breaks)
            else:
                breaks, bic = self._dp_poisson_optimal(k)
                if breaks is not None:
                    breaks = self._enforce_max_size(breaks)
                    breaks = self._enforce_min_size_final_bin(breaks)
                    best_breaks_by_k[k] = breaks
                    best_bic_by_k[k] = self._compute_poisson_bic(breaks)
        if not best_bic_by_k:
            self.results['BayesPoisson'] = [self.years[0], self.years[-1]]
            return self.results['BayesPoisson']
        best_k = min(best_bic_by_k, key=best_bic_by_k.get)
        self.results['BayesPoisson'] = best_breaks_by_k[best_k]
        return self.results['BayesPoisson']

    def _dp_poisson_optimal(self, k):
        n = self.n
        if k - 1 == 0:
            return [self.years[0], self.years[-1]], self._compute_poisson_bic([self.years[0], self.years[-1]])
        cost = np.full((n + 1, n + 1), np.inf)
        for i in range(n):
            for j in range(i + self.min_size, min(i + self.max_size + 1, n + 1)):
                seg_cost = 0
                for b in range(len(self.basins)):
                    seg_cost -= self._poisson_log_likelihood(self.X[i:j, b])
                cost[i, j] = seg_cost
        dp = np.full((k + 1, n + 1), np.inf)
        parent = np.full((k + 1, n + 1), -1, dtype=int)
        dp[0, 0] = 0
        for m in range(1, k + 1):
            for j in range(m * self.min_size, n + 1):
                for i in range(max(0, (m-1) * self.min_size), j - self.min_size + 1):
                    if j == n and (n - i) < self.min_size:
                        continue
                    if dp[m-1, i] + cost[i, j] < dp[m, j]:
                        dp[m, j] = dp[m-1, i] + cost[i, j]
                        parent[m, j] = i
        if dp[k, n] == np.inf:
            return None, np.inf
        breaks_idx = [n]
        m, j = k, n
        while m > 0:
            i = parent[m, j]
            if i == -1:
                break
            breaks_idx.append(i)
            m -= 1
            j = i
        breaks_idx = sorted(breaks_idx)
        breaks = [self.years[0]] + [self.years[min(idx, n-1)] for idx in breaks_idx[:-1]] + [self.years[-1]]
        return breaks, dp[k, n]

    def _enforce_min_size_final_bin(self, breaks):
        if len(breaks) < 3:
            return breaks
        year_to_idx = {y: i for i, y in enumerate(self.years)}
        start_year, end_year = breaks[-2], breaks[-1]
        final_bin_size = year_to_idx[end_year] - year_to_idx.get(start_year, 0) + 1
        if final_bin_size < self.min_size:
            breaks = breaks[:-2] + [end_year]
        return breaks


def bin_rows(series_df, keys, min_size, max_size):
    """Notebook cells 16 + 20 for one series: series_df has year, basin, scaled_basin. Returns long export rows."""
    pivot_df = series_df.pivot(index='year', columns='basin', values='scaled_basin')
    pivot_df = pivot_df.dropna(axis=1, how='all').apply(pd.to_numeric, errors='coerce').fillna(0)
    det = BayesPoissonBinner(pivot_df, min_size=min_size, max_size=max_size)
    metrics = det._compute_fit_metrics(det.run_bayes_poisson())
    rows = []
    for bin_idx, b in enumerate(metrics['bins']):
        for basin, mean_val in b['basin_means'].items():
            rows.append({**keys, 'method': METHOD, 'bin_idx': bin_idx, 'start_year': int(b['start_year']),
                         'end_year': int(b['end_year']), 'bin_size': b['size'], 'basin': basin,
                         'mean_storms': round(mean_val, 3), 'int_storms': int(round(mean_val)),
                         'mae': round(b['basin_mae'].get(basin, 0), 3)})
    return rows


def bin_rows_by_basin(series_df, keys, min_size, max_size, breaks_on):
    """Per-basin bins: for each of the seven basins, BayesPoisson on that basin alone (unscaled_storms for
    breaks_on='raw', scaled_basin for 'scaled'); mean and MAE from the basin's scaled series over each bin.
    Returns long rows (bin_idx counts each basin's own bins); GL is not binned."""
    col = 'unscaled_storms' if breaks_on == 'raw' else 'scaled_basin'
    rows = []
    for basin in [b for b in sorted(series_df.basin.unique()) if b != 'GL']:
        g = series_df[series_df.basin == basin].set_index('year').sort_index()
        fit_df = g[[col]].astype(float).rename(columns={col: basin})
        det = BayesPoissonBinner(fit_df, min_size=min_size, max_size=max_size)
        bins = det._compute_fit_metrics(det.run_bayes_poisson())['bins']
        for bin_idx, b in enumerate(bins):
            seg = g.loc[int(b['start_year']):int(b['end_year']), 'scaled_basin'].astype(float)
            mean_val = float(seg.mean())
            rows.append({**keys, 'method': METHOD, 'bin_idx': bin_idx, 'start_year': int(b['start_year']),
                         'end_year': int(b['end_year']), 'bin_size': int(b['size']), 'basin': basin,
                         'mean_storms': round(mean_val, 3), 'int_storms': int(round(mean_val)),
                         'mae': round(float((seg - mean_val).abs().mean()), 3)})
    return rows


def to_wide(long_df, keys):
    idx = keys + ['method', 'bin_idx', 'start_year', 'end_year', 'bin_size']
    w = long_df.pivot_table(index=idx, columns='basin', values=['mean_storms', 'int_storms'], aggfunc='first')
    w.columns = [f"{b}_{'mean' if s == 'mean_storms' else 'int'}" for s, b in w.columns]
    basins = sorted(long_df['basin'].unique())
    w = w[[f"{b}_{s}" for b in basins for s in ('mean', 'int')]].reset_index()
    for b in basins:
        w[f"{b}_int"] = w[f"{b}_int"].astype(int)
    return w


def write_new(df, path):
    if path.exists():
        raise FileExistsError(f"{path} already exists; left as is")
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} rows)")


def validate_gcm(min_size, max_size):
    combined = pd.read_csv(GCM_DIR / 'combined_complete_data.csv', keep_default_na=False)
    ref = pd.read_csv(GCM_DIR / 'bayespoisson_time_bins.csv', keep_default_na=False)
    rows = []
    for (m, v, s), g in combined.groupby(['model', 'variant', 'scenario']):
        rows += bin_rows(g, {'model': m, 'variant': v, 'scenario': s}, min_size, max_size)
    ours = pd.DataFrame(rows)
    k = ['model', 'variant', 'scenario', 'bin_idx', 'basin']
    merged = ours.merge(ref, on=k, how='outer', suffixes=('', '_ref'), indicator=True)
    print(f"GCM check: {len(ours)} rows rebuilt, {len(ref)} on disk, {(merged['_merge'] != 'both').sum()} unmatched")
    both = merged[merged['_merge'] == 'both']
    for c in ['start_year', 'end_year', 'bin_size', 'int_storms', 'mean_storms', 'mae']:
        diff = (both[c] != both[f'{c}_ref'])
        if c in ('mean_storms', 'mae'):
            diff = (both[c] - both[f'{c}_ref']).abs() > 0.0015
        print(f"  {c}: {diff.sum()} differ")
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yearly', type=Path, help='era5_te_scaled_yearly_<tag>.csv from 00_create_era5_te_counts.py --scale')
    ap.add_argument('--first_year', type=int)
    ap.add_argument('--last_year', type=int)
    ap.add_argument('--variant', default='deg1p0', choices=['deg1p0', 'deg0p25'])
    ap.add_argument('--min_size', type=int, default=MIN_SIZE)
    ap.add_argument('--max_size', type=int, default=MAX_SIZE)
    ap.add_argument('--out_dir', type=Path, default=OUT_DIR)
    ap.add_argument('--validate_gcm', action='store_true')
    ap.add_argument('--breaks_by', choices=['shared', 'basin'], default='shared',
                    help='shared: one fit across basins (v3, model 5); basin: one fit per basin (CMIP6 production)')
    ap.add_argument('--breaks_on', choices=['scaled', 'raw'], default='scaled',
                    help='scaled: fit on scaled counts (v3); raw: on floored, unscaled TE counts (CMIP6 production)')
    args = ap.parse_args()
    if args.validate_gcm:
        validate_gcm(args.min_size, args.max_size)
        return
    if args.yearly is None:
        ap.error('--yearly is required (or --validate_gcm)')
    prefix = 'era5_te_scaled_yearly_'
    if not args.yearly.name.startswith(prefix):
        ap.error(f'expected a file named {prefix}<tag>.csv')
    tag = args.yearly.name[len(prefix):-len('.csv')]

    y = pd.read_csv(args.yearly, keep_default_na=False)
    y0 = args.first_year or int(y.year.min())
    y1 = args.last_year or int(y.year.max())
    if (y0, y1) != (int(y.year.min()), int(y.year.max())):
        tag += f'_bins{y0}_{y1}'   # binned over part of the series
    y = y[y.year.between(y0, y1)]
    if args.variant != 'deg1p0' and not tag.endswith(f'_{args.variant}'):
        tag += f'_{args.variant}'
    keys = {'model': MODEL, 'variant': args.variant, 'scenario': SCENARIO}
    per_basin = args.breaks_by == 'basin'
    if (args.breaks_by, args.breaks_on) != ('shared', 'scaled'):
        tag += f'_breaks_{args.breaks_on}_{args.breaks_by}'
    if per_basin:
        long_df = pd.DataFrame(bin_rows_by_basin(y, keys, args.min_size, args.max_size, args.breaks_on))
        print(long_df[['basin', 'bin_idx', 'start_year', 'end_year', 'bin_size', 'mean_storms']].to_string(index=False))
    else:
        if args.breaks_on == 'raw':
            ap.error('--breaks_on raw needs --breaks_by basin')
        long_df = pd.DataFrame(bin_rows(y, keys, args.min_size, args.max_size))
        print(long_df[long_df.basin == 'GL'][['bin_idx', 'start_year', 'end_year', 'bin_size']].to_string(index=False))

    # One-year layout: each year carries its bin's counts (per basin: its own bin; GL: the year's own scaled value)
    one = []
    for r in long_df.itertuples():
        for yr in range(r.start_year, r.end_year + 1):
            one.append({**keys, 'method': f'{METHOD}Bins_{tag}', 'bin_idx': yr - 1950, 'start_year': yr,
                        'end_year': yr, 'bin_size': 1, 'basin': r.basin, 'mean_storms': r.mean_storms,
                        'int_storms': r.int_storms, 'mae': r.mae})
    if per_basin:
        for r in y[y.basin == 'GL'].itertuples():
            v = float(r.scaled_basin)
            one.append({**keys, 'method': f'{METHOD}Bins_{tag}', 'bin_idx': int(r.year) - 1950,
                        'start_year': int(r.year), 'end_year': int(r.year), 'bin_size': 1, 'basin': 'GL',
                        'mean_storms': round(v, 3), 'int_storms': int(round(v)), 'mae': 0.0})
    one_df = pd.DataFrame(one).sort_values(['start_year', 'basin']).reset_index(drop=True)
    n_basins = one_df.groupby('start_year').basin.nunique()
    if not (n_basins == n_basins.max()).all() or len(n_basins) != y1 - y0 + 1:
        raise RuntimeError('one-year layout does not have every basin in every year')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_new(long_df, args.out_dir / f'era5_te_bayespoisson_bins_{tag}.csv')
    if not per_basin:
        write_new(to_wide(long_df, list(keys)), args.out_dir / f'era5_te_bayespoisson_bins_wide_{tag}.csv')
    write_new(one_df, args.out_dir / f'era5_te_bayespoisson_time_bins_1yr_{tag}.csv')
    write_new(to_wide(one_df, list(keys)), args.out_dir / f'era5_te_bayespoisson_time_bins_wide_1yr_{tag}.csv')


if __name__ == '__main__':
    main()
