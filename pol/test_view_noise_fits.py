"""Validate decoding, complete-file reduction, and plotted coordinates."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits
from PIL import Image

from view_noise_fits import _read_intensity_grid, plot_noise_fits


def make_fits(path, *, npol=4, basis="AABBCRCI", descending=False,
              gap=False, scales=True, change_freq=False):
    """Three non-block-aligned rows, unequal receptor scales, and a row mask."""
    rows, nsblk, nchan = 3, 5, 7
    raw = (np.arange(rows * nsblk * npol * nchan) % 251).reshape(rows, nsblk, npol, nchan).astype(np.uint8)
    scale = np.arange(rows * npol * nchan, dtype=np.float32).reshape(rows, npol, nchan) / 20 + 1
    offset = np.arange(rows * npol * nchan, dtype=np.float32).reshape(rows, npol, nchan) + 5
    decoded = raw.astype(float)
    if scales:
        decoded = decoded * scale[:, None] + offset[:, None]
    expected = decoded[:, :, 0].copy()
    if basis == "AABBCRCI" and npol > 1:
        expected += decoded[:, :, 1]
    weights = np.ones((rows, nchan), dtype=np.float32)
    weights[1, 1] = 0
    expected[1, :, 1] = np.nan
    freq = np.tile(1000 + np.arange(nchan), (rows, 1)).astype(np.float32)
    if descending:
        raw, scale, offset = raw[:, :, :, ::-1], scale[:, :, ::-1], offset[:, :, ::-1]
        weights, freq = weights[:, ::-1], freq[:, ::-1]
    if change_freq:
        freq[2] += 0.5
    midpoints = 123 + (np.arange(rows) + 0.5) * 0.5
    if gap:
        midpoints[2] += 0.75
    columns = [
        fits.Column(name="TSUBINT", format="D", array=np.full(rows, 0.5)),
        fits.Column(name="OFFS_SUB", format="D", array=midpoints),
        fits.Column(name="DAT_FREQ", format=f"{nchan}E", array=freq),
        fits.Column(name="DAT_WTS", format=f"{nchan}E", array=weights),
        fits.Column(name="DATA", format=f"{nsblk*npol*nchan}B",
                    dim=f"(1,{nchan},{npol},{nsblk})", array=raw[..., None]),
    ]
    if scales:
        columns.extend([
            fits.Column(name="DAT_SCL", format=f"{npol*nchan}E", array=scale.reshape(rows, -1)),
            fits.Column(name="DAT_OFFS", format=f"{npol*nchan}E", array=offset.reshape(rows, -1)),
        ])
    subint = fits.BinTableHDU.from_columns(columns, name="SUBINT")
    subint.header.update(NSBLK=nsblk, NPOL=npol, NCHAN=nchan, TBIN=0.1,
                         NBITS=8, POL_TYPE=basis, CHAN_BW=1.0)
    fits.HDUList([fits.PrimaryHDU(), subint]).writeto(path)
    return expected.reshape(rows * nsblk, nchan)


def block_mean(array, td, fd):
    return np.array([
        [np.nanmean(array[t:t + td, f:f + fd]) for f in range(0, array.shape[1], fd)]
        for t in range(0, array.shape[0], td)
    ])


class NoiseViewerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="view_noise_fits_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_scaling_cross_subint_average_partial_bins_and_masks(self):
        path = self.root / "test.fits"
        expected = make_fits(path)
        # A time block of four samples crosses the five-sample row boundary.
        image, time, freq, info = _read_intensity_grid(path, 4, 3)
        np.testing.assert_allclose(image, block_mean(expected, 4, 3), rtol=1e-6)
        np.testing.assert_allclose(time, [0, 0.4, 0.8, 1.2, 1.5])
        np.testing.assert_allclose(freq, [999.5, 1002.5, 1005.5, 1006.5])
        self.assertEqual(info["display_shape"], (4, 3))
        self.assertEqual(info["masked_input_pixels"], 5)
        self.assertEqual(info["first_sample_offset_s"], 123)

    def test_one_eight_and_thirtytwo_factors_preserve_all_samples(self):
        path = self.root / "test.fits"
        expected = make_fits(path)
        for factor in (1, 8, 32):
            with self.subTest(factor=factor):
                image, time, _, _ = _read_intensity_grid(path, factor, factor)
                np.testing.assert_allclose(image, block_mean(expected, factor, factor), rtol=1e-6, equal_nan=True)
                self.assertAlmostEqual(time[-1], 1.5)

    def test_descending_frequency_iquv_and_single_intensity(self):
        for npol, basis in ((4, "IQUV"), (1, "AA+BB")):
            with self.subTest(npol=npol):
                path = self.root / f"{npol}.fits"
                expected = make_fits(path, npol=npol, basis=basis, descending=True)
                image, _, freq, _ = _read_intensity_grid(path, 4, 3)
                np.testing.assert_allclose(image, block_mean(expected, 4, 3), rtol=1e-6)
                self.assertTrue(np.all(np.diff(freq) > 0))

    def test_gap_is_blank_and_never_averaged_across(self):
        path = self.root / "gap.fits"
        expected = make_fits(path, gap=True)
        image, time, _, info = _read_intensity_grid(path, 4, 3)
        self.assertEqual(info["time_gap_count"], 1)
        np.testing.assert_allclose(time, [0, 0.4, 0.8, 1.0, 1.75, 2.15, 2.25])
        self.assertTrue(np.all(np.isnan(image[3])))
        np.testing.assert_allclose(image[:3], block_mean(expected[:10], 4, 3), rtol=1e-6)
        np.testing.assert_allclose(image[4:], block_mean(expected[10:], 4, 3), rtol=1e-6)

    def test_missing_scales_and_changed_grid(self):
        path = self.root / "legacy.fits"
        expected = make_fits(path, scales=False)
        with self.assertWarnsRegex(RuntimeWarning, "Missing"):
            image, _, _, info = _read_intensity_grid(path, 4, 3)
        np.testing.assert_allclose(image, block_mean(expected, 4, 3), rtol=1e-6)
        self.assertFalse(info["scale_columns_present"])
        path = self.root / "changed.fits"
        make_fits(path, change_freq=True)
        with self.assertRaisesRegex(ValueError, "Frequency grid changes"):
            _read_intensity_grid(path, 4, 3)

    def test_png_size_and_no_implicit_output(self):
        path = self.root / "plot.fits"
        make_fits(path)
        before = set(self.root.iterdir())
        fig, ax, info = plot_noise_fits(path, tdownsamp=4, fdownsamp=3)
        import matplotlib.pyplot as plt
        np.testing.assert_allclose(ax.get_xlim(), [0, 1.5])
        plt.close(fig)
        self.assertEqual(set(self.root.iterdir()), before)
        output = self.root / "overview.png"
        fig, _, info = plot_noise_fits(path, output_path=output)
        plt.close(fig)
        with Image.open(output) as saved:
            self.assertEqual(saved.size, (2400, 1000))
        self.assertEqual(info["output_bytes"], output.stat().st_size)

    def test_invalid_factors_and_reduction_memory_limit(self):
        for value in (0, -1, 33, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                plot_noise_fits("unused.fits", tdownsamp=value)
        path = self.root / "memory.fits"
        make_fits(path)
        with patch("view_noise_fits.MAX_REDUCTION_BYTES", 1), self.assertRaisesRegex(ValueError, "increase"):
            _read_intensity_grid(path, 1, 1)


if __name__ == "__main__":
    unittest.main()
