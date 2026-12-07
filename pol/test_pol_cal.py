"""Numerical and output checks for the ideal-receiver, no-diode entry point."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pol_cal import (
    PolarizationConfig, PolarizationRun, _figure_summary,
    analyse_polarization_slice, main,
)


def write_ideal_slice(path, *, descending=False, with_metadata=True):
    """Inject two known polarized pulses, unequal DC offsets, and white noise."""
    rng = np.random.default_rng(1732)
    time = (np.arange(1024) - 512) * 0.1
    freq = np.linspace(1000.1, 1499.9, 128)
    lam2 = (299.792458 / freq) ** 2
    envelope = (
        40.0 * np.exp(-0.5 * (time / 1.3) ** 2)
        + 32.0 * np.exp(-0.5 * ((time - 22.0) / 1.5) ** 2)
    )[:, None] * np.exp(-0.5 * ((freq - 1260.0) / 135.0) ** 2)[None, :]
    phase = 2 * (np.deg2rad(20.0) - 77.0 * (lam2 - lam2.mean()))
    q = 0.65 * envelope * np.cos(phase)
    u = 0.65 * envelope * np.sin(phase)
    v = -0.20 * envelope
    data = np.stack((
        1000.0 + (envelope - q) / 2,
        1200.0 + (envelope + q) / 2,
        3.0 + u / 2,
        -4.0 - v / 2,
    ), axis=1)
    data += rng.normal(0, 0.5, data.shape)
    bad = np.array([7])
    data[:, :, bad] = np.nan
    if descending:
        freq = freq[::-1]
        data = data[:, :, ::-1]
        bad = 127 - bad
    np.savez_compressed(
        path, data=data, freq_MHz=freq, time_from_toa_ms=time,
        rfi_mask=bad, polarization_basis="AABBCRCI",
        polarization_labels=np.array(["AA", "BB", "CR", "CI"]),
        metadata_json=json.dumps(
            {"toa_s": 1.0, "start_mjd": 60000.0, "dm": 0.0} if with_metadata else {}
        ),
    )


class NoDiodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pol_cal_test_")
        cls.root = Path(cls.tmp.name)
        cls.path = cls.root / "20260107_0001_toa1.0s_fullpol.npz"
        write_ideal_slice(cls.path)
        config = PolarizationConfig(
            detect_tdownsamp=4, detect_fdownsamp=4,
            rm_range=(-200, 200), rm_mc_trials=20,
            output_dir=cls.root / "products",
        )
        # Any attempted route into the absolute calibration must fail the test.
        with patch("frb_pol_flux_pipeline.prepare_calibration", side_effect=AssertionError("diode read")), \
             patch("frb_pol_flux_pipeline._gain_for_component", side_effect=AssertionError("gain call")), \
             contextlib.redirect_stdout(io.StringIO()):
            cls.measurement = analyse_polarization_slice(cls.path, config=config)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_known_rm_fractions_and_pa(self):
        rows = [r for r in self.measurement.rows if r["band_method"] == "fullband"]
        self.assertEqual({r["component_id"] for r in rows}, {"P01", "P02", "ALL"})
        for row in rows:
            self.assertAlmostEqual(row["rm_rad_m2"], -77.0, delta=1.0)
            self.assertAlmostEqual(row["linear_fraction"], 0.65, delta=0.03)
            self.assertAlmostEqual(row["circular_fraction"], -0.20, delta=0.02)
            phase_distance = (row["pa_mean_deg"] - 20.0 + 90) % 180 - 90
            self.assertLess(abs(phase_distance), 3.0)
            self.assertGreater(row["pa_mean_err_deg"], 0)
        all_row = next(r for r in rows if r["component_id"] == "ALL")
        self.assertTrue(np.isfinite(all_row["rm_err_low_rad_m2"]))
        self.assertTrue(np.isfinite(all_row["rm_err_high_rad_m2"]))

    def test_five_bands_and_returned_profiles(self):
        self.assertEqual(len(self.measurement.rows), 15)
        for row in self.measurement.rows:
            profile = self.measurement.profiles[row["component_id"], row["band_method"]]
            self.assertEqual(profile["I"].shape, (1024,))
            self.assertFalse(np.any(profile["on_mask"] & profile["off_mask"]))
            self.assertGreater(np.count_nonzero(profile["pa_valid"]), 0)
            for name in ("rm_err_low_rad_m2", "rm_err_high_rad_m2"):
                self.assertTrue(np.isnan(row[name]) or row[name] >= 0)
        union = self.measurement.profiles["ALL", "fullband"]["on_mask"]
        parts = self.measurement.profiles["P01", "fullband"]["on_mask"] | self.measurement.profiles["P02", "fullband"]["on_mask"]
        np.testing.assert_array_equal(union, parts)

    def test_csv_units_and_only_requested_products(self):
        self.assertEqual({Path(p).suffix for p in self.measurement.output_files}, {".csv", ".png"})
        source = next(Path(p) for p in self.measurement.output_files if p.endswith(".csv"))
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertFalse(any("flux" in field.lower() or "fluence" in field.lower() for field in rows[0]))
        self.assertAlmostEqual(float(rows[0]["Lfrac_fullband"]), 65.0, delta=3.0)
        self.assertAlmostEqual(float(rows[0]["Vfrac_signed_fullband"]), -20.0, delta=2.0)
        self.assertEqual(len(rows[0]["MJD_topo"].split(".")[1]), 11)
        self.assertEqual(len(rows[0]["Lfrac_fullband"].split(".")[1]), 2)
        self.assertGreater(float(rows[0]["PA_ref_freq_fullband"]), 1000)

    def test_descending_axis_equivalence_without_time_metadata(self):
        path = self.root / "descending.npz"
        write_ideal_slice(path, descending=True, with_metadata=False)
        config = PolarizationConfig(
            detect_tdownsamp=4, detect_fdownsamp=4,
            rm_range=(-200, 200), rm_mc_trials=0,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            run = analyse_polarization_slice(path, config=config)
        # The missing filename date/filenum does not affect the measurement.
        for original, reordered in zip(self.measurement.rows, run.rows):
            self.assertAlmostEqual(original["rm_rad_m2"], reordered["rm_rad_m2"], places=7)
        self.assertTrue(np.isnan(run.rows[0]["component_mjd"]))
        self.assertEqual(run.output_files, [])

    def test_invalid_search_config(self):
        with self.assertRaises(ValueError):
            PolarizationConfig(rm_step=0)
        with self.assertRaises(ValueError):
            PolarizationConfig(rm_range=(100, -100))

    def test_mc_interval_offset_is_not_a_negative_error(self):
        config = PolarizationConfig(
            detect_tdownsamp=4, detect_fdownsamp=4,
            rm_range=(-200, 200), rm_mc_trials=20,
        )
        with patch("pol_cal._mc_rm_uncertainty", return_value=(-1.0, 2.0, 20)), \
             contextlib.redirect_stdout(io.StringIO()):
            run = analyse_polarization_slice(self.path, config=config)
        self.assertTrue(any("INTERVAL_EXCLUDES_NATIVE" in note for note in run.warnings))
        for row in run.rows:
            self.assertTrue(np.isnan(row["rm_err_low_rad_m2"]))
            self.assertGreater(row["rm_mc_interval_low_rad_m2"], row["rm_rad_m2"])

    def test_cli_npz_custom_csv_and_configuration(self):
        output = self.root / "CLI products"
        csv_path = self.root / "CLI measurements.csv"
        run = PolarizationRun(str(self.path), self.measurement.rows)
        with patch("pol_cal.analyse_polarization_slice", return_value=run) as analyse, \
             contextlib.redirect_stdout(io.StringIO()):
            code = main([
                "--npz", str(self.path), "-o", str(output),
                "--csv", str(csv_path), "--mc-trials", "0",
                "--band-method", "fullband",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(analyse.call_args.args, (self.path,))
        config = analyse.call_args.kwargs["config"]
        self.assertEqual(config.output_dir, output)
        self.assertEqual(config.rm_mc_trials, 0)
        self.assertEqual(config.profile_band_method, "fullband")
        self.assertFalse(config.save_csv)
        self.assertTrue(csv_path.is_file())

    def test_cli_disallows_ambiguous_custom_csv(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
            main([str(self.path), str(self.path), "--csv", str(self.root / "ambiguous.csv")])
        self.assertEqual(failure.exception.code, 2)

    def test_figure_uses_percent_units_and_one_decimal(self):
        row = dict(self.measurement.rows[0])
        row.update(
            linear_fraction=0.66732, linear_fraction_err=0.01234,
            circular_fraction=-0.12345, circular_fraction_err=0.00567,
            rm_rad_m2=-77.123, rm_err_low_rad_m2=1.23, rm_err_high_rad_m2=2.34,
            pa_mean_deg=21.234, pa_mean_err_deg=0.456,
        )
        summary = _figure_summary(row)
        self.assertIn("L/I = (66.7 ± 1.2)%", summary)
        self.assertIn("V/I = (-12.3 ± 0.6)%", summary)
        self.assertIn("RM = -77.1 (-1.2, +2.3)", summary)
        self.assertIn("PA = 21.2 ± 0.5°", summary)


if __name__ == "__main__":
    unittest.main()
