"""Physical injection, rejection, sampling-grid, and catalogue regressions."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from astropy.io import fits

from detect_noise_fits import (
    DetectionConfig, detect_profiles, detect_noise_in_fits, read_noise_profiles,
    scan_noise_folders,
)


def profiles(kind="square", *, period=201, epoch=37, on=67, count=18000,
             injection=None, seed=2):
    n = np.arange(count)
    rng = np.random.default_rng(seed)
    p = 20 + rng.normal(0, .2, (count, 5))
    state = (n - epoch) % period < on
    if injection is not None:
        state &= (n >= injection[0]) & (n < injection[1])
    if kind == "square":
        p += 3 * state[:, None]
    elif kind == "oneband":
        p[:, 0] += 3 * state
        p[:, 1] += 3 * state
    elif kind == "sine":
        p += 3 * np.sin(2 * np.pi * n[:, None] / period)
    elif kind == "burst":
        p += 30 * np.exp(-.5 * ((n[:, None] - count / 2) / 6)**2)
    elif kind == "drift":
        p += (.0002 * n)[:, None]
    return p


def write_cal_fits(path, *, kind="square", start_offset=0., gap=False, npol=4):
    """Non-SUBINT-aligned 137-sample CAL with nontrivial row/pol scaling."""
    rows, ns, nc, dt = 80, 96, 64, .001
    nt = rows * ns
    n = np.arange(nt)
    state = (n - 17) % 137 < 43
    rng = np.random.default_rng(732)
    true_i = np.full((nt, nc), 40.) + rng.normal(0, .4, (nt, nc))
    if kind == "square":
        true_i += 8 * state[:, None]
    elif kind == "narrowband":
        true_i[:, 3] += 80 * state
    scale = (1 + np.arange(rows)[:, None, None] * .005) * np.ones((rows, npol, nc))
    offset = np.full((rows, npol, nc), 3.)
    raw = np.zeros((rows, ns, npol, nc), dtype=np.float32)
    for pol, fraction in ((0, .55), (1, .45)) if npol == 4 else ((0, 1.),):
        raw[:, :, pol] = (fraction * true_i.reshape(rows, ns, nc) - offset[:, pol, None, :]) / scale[:, pol, None, :]
    freq = np.tile(np.linspace(1000, 1500, nc), (rows, 1))
    times = (np.arange(rows) + .5) * ns * dt + start_offset
    if gap:
        times[40:] += .75
    columns = [
        fits.Column(name="TSUBINT", format="D", array=np.full(rows, ns * dt)),
        fits.Column(name="OFFS_SUB", format="D", array=times),
        fits.Column(name="DAT_FREQ", format=f"{nc}E", array=freq),
        fits.Column(name="DAT_WTS", format=f"{nc}E", array=np.ones((rows, nc))),
        fits.Column(name="DAT_SCL", format=f"{npol*nc}E", array=scale.reshape(rows, -1)),
        fits.Column(name="DAT_OFFS", format=f"{npol*nc}E", array=offset.reshape(rows, -1)),
        fits.Column(name="DATA", format=f"{ns*npol*nc}E", dim=f"(1,{nc},{npol},{ns})", array=raw[..., None]),
    ]
    sub = fits.BinTableHDU.from_columns(columns, name="SUBINT")
    sub.header.update(NSBLK=ns, NPOL=npol, NCHAN=nc, TBIN=dt, NBITS=32,
                      POL_TYPE="AABBCRCI" if npol == 4 else "I", CHAN_BW=500 / (nc - 1))
    primary = fits.PrimaryHDU()
    primary.header.update(STT_IMJD=60000, STT_SMJD=0, STT_OFFS=0., IBEAM="M01")
    fits.HDUList([primary, sub]).writeto(path)
    return state


class NoiseDetectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = DetectionConfig(period_min_s=.03, period_max_s=.5, bootstrap_trials=30)

    def test_period_phase_duty_and_partial_injection(self):
        p = profiles(injection=(841, 10288), count=12000)
        result = detect_profiles(p, .001, config=self.cfg)
        self.assertEqual(len(result), 1)
        row = result[0]
        self.assertEqual(row["status"], "DETECTED")
        self.assertEqual(row["period_samples"], 201)
        self.assertEqual(row["on_epoch_sample"], 37)
        self.assertEqual(row["on_samples"], 67)
        self.assertEqual(row["period_s"], 201 * .001)
        self.assertGreater(row["period_fit_error_s"], 0)
        self.assertEqual((row["start_sample"], row["stop_sample"]), (841, 10288))

    def test_native_period_invariant_to_search_downsampling(self):
        dt = 49.152e-6
        p = profiles(period=4096, epoch=581, on=1920, count=4096 * 32)
        rows = []
        for td in (8, 32):
            cfg = DetectionConfig(tdownsamp=td, bootstrap_trials=30)
            row = detect_profiles(p, dt, config=cfg)[0]
            self.assertEqual(row["status"], "DETECTED")
            self.assertEqual(row["period_samples"], 4096)
            self.assertEqual(row["on_samples"], 1920)
            self.assertEqual(row["on_epoch_sample"], 581)
            self.assertAlmostEqual(row["period_s"], .201326592, places=12)
            rows.append(row)
        self.assertNotEqual(rows[0]["detection_tdownsamp"], rows[1]["detection_tdownsamp"])

    def test_noise_drift_burst_and_sinusoid_are_not_cal(self):
        for kind in ("noise", "drift", "burst", "sine"):
            with self.subTest(kind=kind):
                rows = detect_profiles(profiles(kind), .001, config=self.cfg)
                self.assertFalse(any(row["status"] == "DETECTED" for row in rows))

    def test_subband_rejection_and_short_train_are_candidates(self):
        rows = detect_profiles(profiles("oneband"), .001, config=self.cfg)
        self.assertTrue(rows)
        self.assertTrue(all(row["status"] == "CANDIDATE" for row in rows))
        self.assertIn("SUBBAND_INCONSISTENCY", rows[0]["reason"])
        rows = detect_profiles(profiles(injection=(841, 841 + 4 * 201)), .001, config=self.cfg)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["status"], "CANDIDATE")
        self.assertIn("TOO_FEW_CYCLES", rows[0]["reason"])

    def test_integer_rounding_must_survive_phase_drift_check(self):
        p = profiles(period=201.4)
        rows = detect_profiles(p, .001, config=self.cfg)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["period_samples"], 201)
        self.assertEqual(rows[0]["status"], "CANDIDATE")
        self.assertIn("INTEGER_PERIOD_PHASE_DRIFT", rows[0]["reason"])

    def test_cycle_to_cycle_edge_jitter_is_not_stable_cal(self):
        rng = np.random.default_rng(72)
        n = np.arange(201 * 80)
        offsets = rng.integers(-18, 19, 82)
        state = (n - offsets[n // 201 + 1]) % 201 < 67
        p = 20 + 3 * state[:, None] + rng.normal(0, .2, (len(n), 5))
        rows = detect_profiles(p, .001, config=self.cfg)
        self.assertFalse(any(row["status"] == "DETECTED" for row in rows))

    def test_fits_scales_and_non_subint_period(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "arbitrary_name.fits"
            truth = write_cal_fits(path)
            result = detect_noise_in_fits(path, config=self.cfg)
            row = result.rows[0]
            self.assertEqual(row["status"], "DETECTED")
            self.assertEqual(row["period_samples"], 137)
            self.assertNotEqual(137 % result.data.metadata["nsblk"], 0)
            n = np.arange(row["start_sample"], row["stop_sample"])
            reconstructed = (n - row["on_epoch_sample"]) % row["period_samples"] < row["on_samples"]
            self.assertGreater(np.mean(reconstructed == truth[n]), .99)
            self.assertTrue(row["fullpol_available"])
            self.assertTrue(row["scale_columns_present"])

    def test_gap_does_not_join_injection_runs_and_single_I_is_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gap.fits"
            write_cal_fits(path, gap=True, npol=1)
            result = detect_noise_in_fits(path, config=self.cfg)
            self.assertEqual(result.data.metadata["time_gap_count"], 1)
            self.assertGreaterEqual(len(result.rows), 2)
            for row in result.rows:
                self.assertFalse(row["fullpol_available"])
                self.assertFalse(row["start_sample"] < 40 * 96 < row["stop_sample"])

    def test_narrowband_rfi_in_actual_fits_is_not_cal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rfi.fits"
            write_cal_fits(path, kind="narrowband")
            result = detect_noise_in_fits(path, config=self.cfg)
            self.assertFalse(any(row["status"] == "DETECTED" for row in result.rows))

    def test_inadequate_search_coverage_is_not_reported_as_absence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short.fits"
            write_cal_fits(path, kind="noise")
            cfg = DetectionConfig(period_min_s=.03, period_max_s=3., bootstrap_trials=30)
            result = detect_noise_in_fits(path, config=cfg)
            self.assertEqual(result.rows[0]["status"], "INSUFFICIENT_DATA")
            self.assertIsNone(result.rows[0]["has_noise"])

    def test_batch_single_date_update_and_bad_file_continuation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            day1, day2, day3 = [root / name for name in ("20260107", "20260108", "20260109")]
            for folder in (day1, day2, day3):
                folder.mkdir()
            write_cal_fits(day1 / "z_first.fits")
            write_cal_fits(day1 / "a_second.fits", start_offset=60)
            write_cal_fits(day2 / "not_0001.fits", kind="noise")
            # An empty FITS is a controlled per-file error, not a batch abort.
            fits.HDUList([fits.PrimaryHDU()]).writeto(day2 / "broken.fits")
            first = scan_noise_folders(root, config=self.cfg)
            self.assertEqual([row["status"] for row in first["inventory"]], ["DETECTED", "UNKNOWN", "UNKNOWN"])
            self.assertEqual(first["inventory"][0]["detected_files"], 2)
            output = root / "noise_detection"
            with (output / "noise_segments.csv").open(newline="") as handle:
                before = list(csv.DictReader(handle))
            positives = [row for row in before if row["date"] == day1.name]
            self.assertEqual([Path(row["fits_path"]).name for row in positives], ["z_first.fits", "a_second.fits"])
            self.assertEqual(positives[0]["period_s"], "0.137000000000")
            self.assertEqual(positives[0]["period_samples"], "137")
            self.assertTrue(Path(positives[0]["diagnostic_png"]).is_file())
            scan_noise_folders(day1, config=self.cfg)
            with (output / "noise_segments.csv").open(newline="") as handle:
                after = list(csv.DictReader(handle))
            self.assertEqual(before, after)
            self.assertFalse(list(output.rglob("*.npz")))

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            DetectionConfig(period_min_s=2, period_max_s=.01)
        with self.assertRaises(ValueError):
            DetectionConfig(tdownsamp=33)


if __name__ == "__main__":
    unittest.main()
