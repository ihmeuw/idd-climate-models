"""07_combine_era5_yearly_to_5yr.py: fractional storm counts per draw and tc_risk's axisymmetric wind (2026-12-20)."""
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

_FILE = (Path(__file__).resolve().parents[1] / "src" / "idd_climate_models" / "01_process_raw_through_climada_input"
         / "07_combine_era5_yearly_to_5yr.py")
_spec = importlib.util.spec_from_file_location("combine_5yr", _FILE)
comb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(comb)


def climada_input(storm_ids, year, vmax):
    """A one-year CLIMADA input file as tc_risk_functions.py writes it: valid storms, labelled by tc_risk index."""
    n = len(storm_ids)
    return xr.Dataset(
        {"lon": (("n_trk", "time"), np.zeros((n, 4))), "lat": (("n_trk", "time"), np.zeros((n, 4))),
         "max_sustained_wind": (("n_trk", "time"), vmax),
         "tc_years": (("n_trk",), np.full(n, year))},
        coords={"n_trk": storm_ids, "time": np.arange(4) * 3600.0},
        attrs={"max_sustained_wind_unit": "kn"},
    )


class TestExpectedStorms(unittest.TestCase):
    def setUp(self):
        self.wide = pd.DataFrame({"start_year": [2000, 2001], "NA_mean": [1.276, 3.0], "NA_int": [1, 3]}).set_index(
            "start_year")

    def test_int_counts_are_the_same_for_every_draw(self):
        self.assertEqual(comb.expected_storms(self.wide, "NA", 2000, 2001, 7, False), {2000: 1, 2001: 3})

    def test_fractional_counts_follow_tc_risk_and_average_to_the_mean(self):
        got = [comb.expected_storms(self.wide, "NA", 2000, 2001, d, True) for d in range(comb.NUM_DRAWS)]
        for d, e in enumerate(got):
            self.assertEqual(e[2000], comb.fractional_tracks(1.276, d, 0, comb.NUM_DRAWS))
        self.assertEqual([e[2000] for e in got[:28]], [2] * 28)
        self.assertEqual([e[2000] for e in got[28:]], [1] * 72)
        self.assertAlmostEqual(np.mean([e[2000] for e in got]), 1.28)
        self.assertTrue(all(e[2001] == 3 for e in got))


class TestCombineOne(unittest.TestCase):
    """Two one-year files into one period file, with the axisymmetric wind taken from tc_risk's own files."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.in_base = self.tmp / "climada/input/era5/ERA5/deg0p25/historical"
        self.raw_base = self.tmp / "tc_risk/output/era5/ERA5/deg0p25/historical"
        self.out_base = self.tmp / "climada_5yr/input/era5/ERA5/deg0p25/historical"
        rng = np.random.default_rng(1)
        self.v_axi = {}
        for year, n_raw, keep in [(2000, 3, [0, 2]), (2001, 2, [0, 1])]:
            v = rng.uniform(15, 60, (n_raw, 4))
            raw = xr.Dataset({"v_trks": (("n_trk", "time"), v), "vmax_trks": (("n_trk", "time"), v + 3.0)},
                             coords={"n_trk": np.arange(n_raw), "time": np.arange(4) * 3600.0})
            name = comb.track_name("NA", "deg0p25", year, year, 5)
            for base, ds in [(self.raw_base, raw), (self.in_base, climada_input(keep, year, v[keep] + 3.0))]:
                (base / f"{year}-{year}" / "NA").mkdir(parents=True)
                ds.to_netcdf(base / f"{year}-{year}" / "NA" / name)
            self.v_axi[year] = v[keep]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def job(self, expected, raw_base):
        return (self.in_base, self.out_base, "deg0p25", "NA", 2000, 2001, 5, expected, raw_base)

    def test_carries_v_trks_and_keeps_max_wind(self):
        st, msg = comb.combine_one(self.job({2000: 2, 2001: 2}, self.raw_base))
        self.assertEqual(st, "written", msg)
        with xr.open_dataset(msg) as out:
            np.testing.assert_allclose(out.axisymmetric_wind.values, np.vstack([self.v_axi[2000], self.v_axi[2001]]))
            np.testing.assert_allclose(out.max_sustained_wind.values, out.axisymmetric_wind.values + 3.0)
            self.assertEqual(list(out.n_trk.values), [0, 1, 2, 3])
            self.assertEqual(out.axisymmetric_wind.attrs["units"], "m/s")

    def test_without_the_option_the_file_is_as_before(self):
        st, msg = comb.combine_one(self.job({2000: 2, 2001: 2}, None))
        self.assertEqual(st, "written", msg)
        with xr.open_dataset(msg) as out:
            self.assertNotIn("axisymmetric_wind", out)

    def test_count_mismatch_and_wrong_storms_are_reported(self):
        self.assertEqual(comb.combine_one(self.job({2000: 3, 2001: 2}, self.raw_base))[0], "count_mismatch")
        f = self.raw_base / "2001-2001" / "NA" / comb.track_name("NA", "deg0p25", 2001, 2001, 5)
        raw = xr.load_dataset(f)
        raw["vmax_trks"] = raw["vmax_trks"] + 1.0
        raw.to_netcdf(f)
        self.assertEqual(comb.combine_one(self.job({2000: 2, 2001: 2}, self.raw_base))[0], "wind_mismatch")

    def test_draw_without_storms_gets_no_file(self):
        self.assertEqual(comb.combine_one(self.job({2000: 0, 2001: 0}, self.raw_base))[0], "no_storms")


if __name__ == "__main__":
    unittest.main()
