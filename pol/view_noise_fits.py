#!/usr/bin/env python3
"""Plot an entire FAST PSRFITS as an unfolded Stokes-I dynamic spectrum.

Examples::

    python3 view_noise_fits.py input.fits --tdownsamp 32 --fdownsamp 32
    python3 view_noise_fits.py input.fits --output overview.png --vmin 0 --vmax 100

DATA is decoded with DAT_SCL/DAT_OFFS before summing AA+BB.  Only one SUBINT
is decoded at a time.  Block means include partial final blocks, and time
blocks never cross an acquisition gap.  No folding, dedispersion, automatic
RFI excision, or polarization/flux calibration is performed.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from astropy.io import fits

from noise_fold_pol import _as_fullpol_view
from SPcut_pol import _reshape_scale_column


# Cap the reduction buffers rather than accidentally allocating a full-size
# unaveraged observation when users request small downsampling factors.
MAX_REDUCTION_BYTES = 512 * 1024**2


def _factor(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= value <= 32:
        raise ValueError(f"{name} must be an integer from 1 to 32")
    return int(value)


def _frequency_grid(table, primary, header, nchan: int):
    """Return native channel centres, ascending order, and true bin edges."""
    if "DAT_FREQ" in table.names:
        native = np.asarray(table["DAT_FREQ"][0], dtype=float).reshape(-1)
    else:
        centre = float(primary.get("OBSFREQ", np.nan))
        bandwidth = float(primary.get("OBSBW", np.nan))
        if not np.isfinite(centre + bandwidth) or bandwidth == 0:
            raise ValueError("Need DAT_FREQ or finite OBSFREQ and nonzero OBSBW")
        native = centre + ((np.arange(nchan) + 0.5) / nchan - 0.5) * bandwidth
    if native.size != nchan or not np.all(np.isfinite(native)):
        raise ValueError("DAT_FREQ must contain one finite frequency per channel")
    order = np.argsort(native)
    freq = native[order]
    if nchan == 1:
        width = abs(float(header.get("CHAN_BW", primary.get("OBSBW", np.nan))))
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Need a nonzero channel width for a single-channel FITS")
        edges = np.array([freq[0] - width / 2, freq[0] + width / 2])
    else:
        difference = np.diff(freq)
        if np.any(difference <= 0):
            raise ValueError("Frequency centres must be distinct")
        width = float(np.median(difference))
        edges = np.r_[freq[0] - difference[0] / 2,
                      (freq[:-1] + freq[1:]) / 2,
                      freq[-1] + difference[-1] / 2]
    return native, order, edges, width


def _time_segments(table, nsblk: int, tsamp: float):
    """Split continuous SUBINT runs, retaining gaps on the displayed axis."""
    nrows = len(table)
    duration = nsblk * tsamp
    tolerance = max(tsamp * 0.01, 1e-9)
    if "TSUBINT" in table.names:
        lengths = np.asarray(table["TSUBINT"], dtype=float).reshape(-1)
        if lengths.size != nrows or not np.allclose(lengths, duration, rtol=1e-7, atol=tolerance):
            raise ValueError("TSUBINT disagrees with NSBLK * TBIN")
    else:
        lengths = np.full(nrows, duration)
    if "OFFS_SUB" in table.names:
        starts = np.asarray(table["OFFS_SUB"], dtype=float).reshape(-1) - lengths / 2
        if starts.size != nrows or not np.all(np.isfinite(starts)):
            raise ValueError("Invalid OFFS_SUB timestamps")
        origin = float(starts[0])
        starts = starts - origin
        separation = np.diff(starts) - duration
        if np.any(separation < -tolerance):
            raise ValueError("SUBINT timestamps overlap or run backwards")
        breaks = np.flatnonzero(separation > tolerance) + 1
    else:
        origin = 0.0
        starts = np.arange(nrows) * duration
        breaks = np.array([], dtype=int)
    boundaries = np.r_[0, breaks, nrows]
    segments = [(int(a), int(b), float(starts[a])) for a, b in zip(boundaries[:-1], boundaries[1:])]
    return segments, origin


def _intensity_products(header, npol: int):
    """Identify stored total power or the two linear-feed auto-correlations."""
    basis = str(header.get("POL_TYPE", "")).upper().replace(" ", "")
    if npol == 1:
        return (0,), "Stored total intensity (native normalization)", basis
    if basis in {"AABBCRCI", "AABB"} and npol in {2, 4}:
        return (0, 1), "Stokes I = AA + BB", basis
    if basis == "IQUV" and npol == 4:
        return (0,), "Stokes I (stored IQUV)", basis
    raise ValueError(f"Unsupported or ambiguous POL_TYPE={basis!r}, NPOL={npol}")


def _decode_intensity_row(table, row, *, nsblk, npol, nchan, selected, order):
    """Decode one SUBINT; shared by the viewer and noise-diode detector."""
    raw = _as_fullpol_view(
        table["DATA"][row:row + 1], nsblk=nsblk, npol=npol, nchan=nchan,
    )[0]
    names = set(table.names)
    scale = _reshape_scale_column(
        table["DAT_SCL"][row:row + 1], nrows=1, npol=npol, nchan=nchan, name="DAT_SCL",
    )[0] if "DAT_SCL" in names else np.ones((npol, nchan))
    offset = _reshape_scale_column(
        table["DAT_OFFS"][row:row + 1], nrows=1, npol=npol, nchan=nchan, name="DAT_OFFS",
    )[0] if "DAT_OFFS" in names else np.zeros((npol, nchan))
    intensity = np.zeros((nsblk, nchan), dtype=np.float64)
    for pol in selected:
        decoded = raw[:, pol, :].astype(np.float64)
        decoded *= scale[pol]
        decoded += offset[pol]
        intensity += decoded
    if not np.array_equal(order, np.arange(nchan)):
        intensity = intensity[:, order]
    valid = np.isfinite(intensity)
    if "DAT_WTS" in names:
        weights = np.asarray(table["DAT_WTS"][row], dtype=float).reshape(-1)
        if weights.size != nchan:
            raise ValueError(f"Invalid DAT_WTS in SUBINT {row}")
        valid &= (np.isfinite(weights[order]) & (weights[order] > 0))[None, :]
    return intensity, valid


def _read_intensity_grid(fits_path: Path, td: int, fd: int):
    """Accumulate sums and valid-pixel counts without a full floating cube."""
    with fits.open(fits_path, memmap=True) as hdul:
        subint = hdul["SUBINT"] if "SUBINT" in hdul else hdul[1]
        table, header, primary = subint.data, subint.header, hdul[0].header
        if table is None or len(table) == 0 or "DATA" not in table.names:
            raise ValueError("Need a nonempty SUBINT table with a DATA column")
        nsblk, npol = int(header["NSBLK"]), int(header["NPOL"])
        nchan = int(header.get("NCHAN", primary.get("OBSNCHAN", 0)))
        tsamp = float(header["TBIN"])
        if min(nsblk, npol, nchan) <= 0 or not np.isfinite(tsamp) or tsamp <= 0:
            raise ValueError("Invalid NSBLK, NPOL, NCHAN, or TBIN")
        bits = int(header.get("NBITS", 8))
        if bits not in {8, 16, 32, 64}:
            raise ValueError(f"Packed {bits}-bit samples are unsupported; unpack them first")
        selected, quantity, basis = _intensity_products(header, npol)

        native_freq, order, freq_edges, channel_width = _frequency_grid(table, primary, header, nchan)
        frequency_starts = np.arange(0, nchan, fd)
        frequency_edges = freq_edges[np.r_[frequency_starts, nchan]]
        segments, original_offset = _time_segments(table, nsblk, tsamp)
        # Insert a masked column for every real time gap.  Partial time blocks
        # on either side remain separate and have their actual edge widths.
        time_edges = [0.0]
        layouts = []
        output_start = 0
        for index, (first, stop, start_s) in enumerate(segments):
            if index:
                time_edges.append(start_s)
                output_start += 1
            sample_count = (stop - first) * nsblk
            ntime = (sample_count + td - 1) // td
            ends = np.minimum(np.arange(1, ntime + 1, dtype=np.int64) * td, sample_count)
            time_edges.extend((start_s + ends * tsamp).tolist())
            layouts.append((first, stop, output_start))
            output_start += ntime
        shape = (output_start, frequency_starts.size)
        reduction_bytes = int(np.prod(shape)) * 16  # float64 sum + int64 count
        if reduction_bytes > MAX_REDUCTION_BYTES:
            raise ValueError(
                f"Reduction buffers would need {reduction_bytes / 1024**2:.0f} MiB "
                f"(limit {MAX_REDUCTION_BYTES / 1024**2:.0f} MiB); increase "
                "--tdownsamp and/or --fdownsamp, up to 32 each"
            )
        sums = np.zeros(shape, dtype=np.float64)
        counts = np.zeros(shape, dtype=np.int64)
        names = set(table.names)
        missing = {"DAT_SCL", "DAT_OFFS"} - names
        if missing:
            warnings.warn(
                f"Missing {', '.join(sorted(missing))}; using identity scale/zero offset for missing columns",
                RuntimeWarning, stacklevel=2,
            )
        masked_pixels = 0
        for first, stop, output_base in layouts:
            for row in range(first, stop):
                if "DAT_FREQ" in names and not np.allclose(
                    np.asarray(table["DAT_FREQ"][row]).reshape(-1), native_freq,
                    rtol=0, atol=max(channel_width * 0.01, 1e-6),
                ):
                    raise ValueError(f"Frequency grid changes in SUBINT {row}; resampling is required")
                intensity, valid = _decode_intensity_row(
                    table, row, nsblk=nsblk, npol=npol, nchan=nchan,
                    selected=selected, order=order,
                )
                masked_pixels += int(valid.size - np.count_nonzero(valid))
                intensity[~valid] = 0
                frequency_sum = np.add.reduceat(intensity, frequency_starts, axis=1)
                frequency_count = np.add.reduceat(valid.astype(np.int64), frequency_starts, axis=1)
                # Each local reduction has unique output indices.  A bin can
                # receive contributions from consecutive SUBINT rows safely.
                bins = ((row - first) * nsblk + np.arange(nsblk)) // td
                starts = np.r_[0, np.flatnonzero(np.diff(bins)) + 1]
                indices = output_base + bins[starts]
                sums[indices] += np.add.reduceat(frequency_sum, starts, axis=0)
                counts[indices] += np.add.reduceat(frequency_count, starts, axis=0)
        np.divide(sums, counts, out=sums, where=counts > 0)
        sums[counts == 0] = np.nan
        image = sums.astype(np.float32)
        info = {
            "fits_path": str(fits_path), "display_quantity": quantity,
            "input_pol_type": basis, "nsubint": len(table), "nsblk": nsblk,
            "npol": npol, "nchan": nchan, "tsamp_s": tsamp,
            "tdownsamp": td, "fdownsamp": fd, "display_shape": shape,
            "effective_tsamp_s": tsamp * td,
            "nominal_frequency_bin_MHz": channel_width * fd,
            "time_start_s": 0.0, "time_stop_s": time_edges[-1],
            "recorded_duration_s": len(table) * nsblk * tsamp,
            "first_sample_offset_s": original_offset,
            "time_gap_count": len(segments) - 1,
            "masked_input_pixels": masked_pixels,
            "scale_columns_present": not missing,
        }
    return image, np.asarray(time_edges), frequency_edges, info


def plot_noise_fits(
    fits_path: str | Path, *, tdownsamp: int = 32, fdownsamp: int = 32,
    output_path: str | Path | None = None,
    vmin: float | None = None, vmax: float | None = None,
):
    """Return ``(fig, ax, info)`` for the entire file; save only if requested.

    Time/frequency reductions are valid-pixel means, not stride sampling.
    The returned figure belongs to the caller, who should close it after use.
    Intensity is decoded instrument power in arbitrary units, never Jy.
    """
    td, fd = _factor(tdownsamp, "tdownsamp"), _factor(fdownsamp, "fdownsamp")
    for value in (vmin, vmax):
        if value is not None and not np.isfinite(value):
            raise ValueError("Color limits must be finite")
    if vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError("vmin must be smaller than vmax")
    source = Path(fits_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve() if output_path is not None else None
    if destination is not None and destination.suffix.lower() != ".png":
        raise ValueError("output_path must have a .png suffix")
    image, time_edges, frequency_edges, info = _read_intensity_grid(source, td, fd)
    finite = image[np.isfinite(image)]
    if not finite.size:
        raise ValueError("No finite, unmasked intensity samples remain")
    lower = float(finite.min()) if vmin is None else float(vmin)
    upper = float(finite.max()) if vmax is None else float(vmax)
    if lower > upper:
        raise ValueError("Color limits do not overlap the data range")
    if lower == upper:
        margin = max(abs(lower) * 1e-6, 1e-6)
        if vmin is None:
            lower -= margin
        if vmax is None:
            upper += margin

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5), dpi=200, constrained_layout=True)
    cmap = plt.get_cmap("hot").copy()
    cmap.set_bad("0.65")
    mesh = ax.pcolormesh(
        time_edges, frequency_edges, image.T, shading="flat",
        cmap=cmap, vmin=lower, vmax=upper, rasterized=True,
    )
    ax.set_xlim(time_edges[0], time_edges[-1])
    ax.set_ylim(frequency_edges[0], frequency_edges[-1])
    ax.set_xlabel("Time from first file sample (s)")
    ax.set_ylabel("Frequency (MHz)")
    ax.set_title(
        f"{source.name}\n{info['display_quantity']} | T×{td}, F×{fd} | "
        f"Δt={info['effective_tsamp_s'] * 1000:.4g} ms, "
        f"Δν≈{info['nominal_frequency_bin_MHz']:.4g} MHz",
        fontsize=10,
    )
    fig.colorbar(mesh, ax=ax, pad=0.02, label="Decoded intensity (arbitrary units)")
    info.update(vmin=lower, vmax=upper, image_pixels=(2400, 1000))
    if destination is not None:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(destination, format="png", dpi=200)
        except Exception:
            plt.close(fig)
            raise
        info.update(output_path=str(destination), output_bytes=destination.stat().st_size)
    return fig, ax, info


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits_path", type=Path, help="One FAST PSRFITS file")
    parser.add_argument("--tdownsamp", type=int, default=32, help="Time averaging factor, 1--32 (default: 32)")
    parser.add_argument("--fdownsamp", type=int, default=32, help="Frequency averaging factor, 1--32 (default: 32)")
    parser.add_argument("-o", "--output", type=Path, help="PNG path; default: <input stem>_noise_dynspec.png")
    parser.add_argument("--vmin", type=float, help="Lower linear color limit")
    parser.add_argument("--vmax", type=float, help="Upper linear color limit")
    args = parser.parse_args(argv)
    output = args.output or args.fits_path.with_name(args.fits_path.stem + "_noise_dynspec.png")
    try:
        print(f"Reading complete FITS: {args.fits_path}", flush=True)
        fig, _, info = plot_noise_fits(
            args.fits_path, tdownsamp=args.tdownsamp, fdownsamp=args.fdownsamp,
            output_path=output, vmin=args.vmin, vmax=args.vmax,
        )
        import matplotlib.pyplot as plt
        plt.close(fig)
        print(
            f"Full span: 0--{info['time_stop_s']:.6f} s; "
            f"reduced grid: {info['display_shape'][0]} time × {info['display_shape'][1]} frequency; "
            f"time gaps: {info['time_gap_count']}", flush=True,
        )
        print(f"Saved: {info['output_path']} ({info['output_bytes'] / 1024**2:.2f} MiB; 2400×1000 pixels)", flush=True)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
