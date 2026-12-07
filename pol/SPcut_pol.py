#!/usr/bin/env python3
"""Extract a dedispersed four-correlation-product slice from one FAST PSRFITS.

This is the full-polarization counterpart of ``pipeline/SPcut.py``.  It stops
before polarization calibration: the output basis remains decoded AABBCRCI
(``AA, BB, Re(AB*), Im(AB*)``), with array order ``[time, pol, frequency]``.

The default CLI values and the subint-rounded window convention follow
``SPcut.py``.  A safer non-circular dedispersion is used, so a window that
crosses a FITS boundary raises an actionable error instead of wrapping data.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.time import Time

from noise_fold_pol import _as_fullpol_view, _fastcal_compatible_rfi_mask, _jsonable


DISPERSION_CONSTANT = 4148808.0  # ms MHz^2 pc^-1 cm^3; same as SPcut.py
SECONDS_PER_DAY = 86400.0
POLARIZATION_LABELS = ("AA", "BB", "CR", "CI")
BEIJING_TIMEZONE = timezone(timedelta(hours=8))


@dataclass
class FullPolSlice:
    """In-memory result returned by :func:`extract_fullpol_slice`."""

    data: np.ndarray
    freq_MHz: np.ndarray
    dedispersion_freq_MHz: np.ndarray
    time_s: np.ndarray
    time_from_toa_ms: np.ndarray
    chan_indices: np.ndarray
    delay_bins: np.ndarray
    rfi_mask: np.ndarray
    metadata: dict[str, Any]


def _start_mjd(header: fits.Header) -> float:
    """Calculate the FITS start MJD from the standard split fields."""
    return float(
        header["STT_IMJD"]
        + (header["STT_SMJD"] + header.get("STT_OFFS", 0.0)) / SECONDS_PER_DAY
    )


def _normalize_data_rows(
    rows: np.ndarray,
    *,
    nsblk: int,
    npol: int,
    nchan: int,
) -> np.ndarray:
    """Normalize selected FITS rows without reshaping/copying the whole file."""
    return _as_fullpol_view(rows, nsblk=nsblk, npol=npol, nchan=nchan)


def _reshape_scale_column(
    values: np.ndarray,
    *,
    nrows: int,
    npol: int,
    nchan: int,
    name: str,
) -> np.ndarray:
    array = np.asarray(values)
    expected = nrows * npol * nchan
    if array.size != expected:
        raise ValueError(
            f"{name} has {array.size} values; expected {expected} "
            f"for ({nrows}, {npol}, {nchan})."
        )
    return array.reshape(nrows, npol, nchan).astype(np.float64, copy=False)


def _select_channels(
    freq_MHz: np.ndarray,
    *,
    startfreq: float,
    endfreq: float,
    chan_bw_MHz: float,
    fdownsamp: int,
    frequency_grid: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return FITS channel indices and frequencies used for delay calculation."""
    if fdownsamp <= 0:
        raise ValueError("FDownsamp must be positive.")
    lo, hi = sorted((float(startfreq), float(endfreq)))

    if frequency_grid == "spcut":
        # Preserve SPcut.py's index arithmetic and linspace delay grid.
        if chan_bw_MHz == 0:
            raise ValueError("CHAN_BW cannot be zero in SPcut frequency-grid mode.")
        offset = int(0.5 * (hi - lo) / abs(chan_bw_MHz) / fdownsamp)
        if freq_MHz.size < 2:
            raise ValueError("At least two frequency channels are required.")
        signed_df = float(freq_MHz[1] - freq_MHz[0])
        central = int(((hi + lo) / 2.0 - float(freq_MHz[0])) / signed_df)
        start = central - offset * fdownsamp
        stop = central + offset * fdownsamp
        if start < 0 or stop > freq_MHz.size or stop <= start:
            raise ValueError(
                "SPcut frequency-index calculation falls outside the FITS band: "
                f"indices [{start}, {stop}), nchan={freq_MHz.size}."
            )
        indices = np.arange(start, stop, dtype=int)
        delay_freq = np.linspace(float(startfreq), float(endfreq), indices.size)
    elif frequency_grid == "dat_freq":
        indices = np.where((freq_MHz >= lo) & (freq_MHz <= hi))[0].astype(int)
        if indices.size == 0:
            raise ValueError(f"No FITS channels lie inside {lo}--{hi} MHz.")
        if indices.size > 1 and not np.all(np.diff(indices) == 1):
            raise ValueError("Selected DAT_FREQ channels are not contiguous.")
        delay_freq = np.asarray(freq_MHz[indices], dtype=np.float64)
    else:
        raise ValueError("frequency_grid must be 'spcut' or 'dat_freq'.")

    if indices.size % fdownsamp != 0:
        raise ValueError(
            f"Selected channel count {indices.size} is not divisible by FDownsamp={fdownsamp}."
        )
    return indices, delay_freq


def _delay_bins(
    dm: float,
    freq_MHz: np.ndarray,
    ref_freq_MHz: float,
    tsamp_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positive-late dispersion delays and integer sample shifts."""
    delays_s = (
        DISPERSION_CONSTANT
        * float(dm)
        * (1.0 / np.asarray(freq_MHz, dtype=np.float64) ** 2 - 1.0 / float(ref_freq_MHz) ** 2)
        / 1000.0
    )
    bins = np.rint(delays_s / float(tsamp_s)).astype(np.int64)
    return delays_s, bins


def _window_bounds(
    *,
    toa_corrected_s: float,
    toa_original_s: float,
    window_ms: float,
    tsamp_s: float,
    nsblk: int,
    mode: str,
) -> tuple[int, int, int, int]:
    """Return final sample bounds, nominal half-width, and filename subint count."""
    if window_ms <= 0:
        raise ValueError("Window must be positive.")
    if mode == "spcut":
        requested = int(float(window_ms) / 1000.0 / tsamp_s)
        half_samples = int(np.ceil(requested / nsblk)) * nsblk
        half_samples = max(half_samples, nsblk)
        position_subint = toa_corrected_s / tsamp_s / nsblk
        start_subint = int(position_subint) - half_samples // nsblk
        if start_subint < 0:
            # This reproduces the fallback index used by SPcut.py.  The later
            # boundary check still refuses an incomplete/wrapped slice.
            start_subint = int(toa_original_s / tsamp_s / nsblk)
        stop_subint = int(np.ceil(position_subint)) + half_samples // nsblk
        final_start = start_subint * nsblk
        final_stop = stop_subint * nsblk
        filename_subints = 2 * (half_samples // nsblk)
    elif mode == "centered":
        half_samples = int(np.ceil(float(window_ms) / 1000.0 / tsamp_s))
        center = int(np.round(toa_corrected_s / tsamp_s))
        final_start = center - half_samples
        final_stop = center + half_samples
        filename_subints = int(np.ceil((final_stop - final_start) / nsblk))
    else:
        raise ValueError("window_mode must be 'spcut' or 'centered'.")

    if final_stop <= final_start:
        raise ValueError("Calculated output window is empty.")
    return final_start, final_stop, half_samples, filename_subints


def _dedisperse_no_wrap(
    raw_window: np.ndarray,
    *,
    read_start_sample: int,
    final_start_sample: int,
    final_stop_sample: int,
    delay_bins: np.ndarray,
) -> np.ndarray:
    """Dedisperse all four products with real padding and no circular wrap."""
    nout = final_stop_sample - final_start_sample
    nchan = raw_window.shape[2]
    result = np.empty((nout, 4, nchan), dtype=np.float64)
    for ichan, delay in enumerate(delay_bins.astype(int)):
        source_start = final_start_sample + delay - read_start_sample
        source_stop = final_stop_sample + delay - read_start_sample
        if source_start < 0 or source_stop > raw_window.shape[0]:
            raise RuntimeError(
                f"Internal dedispersion padding error for channel {ichan}: "
                f"source [{source_start}, {source_stop}), available {raw_window.shape[0]}."
            )
        result[:, :, ichan] = raw_window[source_start:source_stop, :, ichan]
    return result


def _downsample_sum(
    data: np.ndarray,
    freq_MHz: np.ndarray,
    *,
    tdownsamp: int,
    fdownsamp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SPcut-compatible sum downsampling and mean channel frequencies."""
    if tdownsamp <= 0 or fdownsamp <= 0:
        raise ValueError("TDownsamp and FDownsamp must be positive.")
    ntime, npol, nchan = data.shape
    if ntime % tdownsamp != 0:
        raise ValueError(
            f"Output time samples {ntime} are not divisible by TDownsamp={tdownsamp}."
        )
    if nchan % fdownsamp != 0:
        raise ValueError(
            f"Output channels {nchan} are not divisible by FDownsamp={fdownsamp}."
        )
    freq_down = np.asarray(freq_MHz).reshape(nchan // fdownsamp, fdownsamp).mean(axis=1)
    freq_summed = data.reshape(ntime, npol, nchan // fdownsamp, fdownsamp).sum(axis=3)
    downsampled = freq_summed.reshape(
        ntime // tdownsamp, tdownsamp, npol, nchan // fdownsamp
    ).sum(axis=1)
    return downsampled, freq_down


def extract_fullpol_slice(
    fits_path: str | Path,
    *,
    toa_s: float = 0.0,
    window_ms: float = 20.0,
    startfreq: float = 1000.0,
    endfreq: float = 1500.0,
    tdownsamp: int = 1,
    fdownsamp: int = 1,
    dm: float = 527.7,
    baseband_std: float = 1.0,
    rfi_method: str = "fft",
    window_mode: str = "spcut",
    frequency_grid: str = "spcut",
    apply_scales: bool = True,
) -> FullPolSlice:
    """Extract, decode, dedisperse, downsample, and RFI-mask one pulse slice."""
    path = Path(fits_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    with fits.open(path, memmap=True) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError(f"{path} has no SUBINT binary table.")
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header
        table = hdul[1].data
        nsubint = int(hdr1["NAXIS2"])
        nsblk = int(hdr1["NSBLK"])
        npol = int(hdr1["NPOL"])
        nchan = int(hdr1.get("NCHAN", hdr0["OBSNCHAN"]))
        tsamp = float(hdr1["TBIN"])
        chan_bw = float(hdr1["CHAN_BW"])
        pol_type = str(hdr1.get("POL_TYPE", "")).strip().upper()
        if npol != 4:
            raise ValueError(f"Expected NPOL=4, found {npol}.")
        if pol_type and pol_type != "AABBCRCI":
            raise ValueError(f"Expected POL_TYPE=AABBCRCI, found {pol_type!r}.")

        freq_all = np.asarray(table["DAT_FREQ"][0], dtype=np.float64).reshape(-1)
        if freq_all.size != nchan:
            raise ValueError(f"DAT_FREQ has {freq_all.size} channels; expected {nchan}.")
        chan_indices, delay_freq = _select_channels(
            freq_all,
            startfreq=startfreq,
            endfreq=endfreq,
            chan_bw_MHz=chan_bw,
            fdownsamp=fdownsamp,
            frequency_grid=frequency_grid,
        )

        # Preserve SPcut.py's correction from the FITS last-channel reference
        # to the requested end-frequency reference.
        toa_corrected = float(toa_s) - DISPERSION_CONSTANT * float(dm) * (
            1.0 / float(freq_all[-1]) ** 2 - 1.0 / float(endfreq) ** 2
        ) / 1000.0
        final_start, final_stop, half_samples, filename_subints = _window_bounds(
            toa_corrected_s=toa_corrected,
            toa_original_s=float(toa_s),
            window_ms=window_ms,
            tsamp_s=tsamp,
            nsblk=nsblk,
            mode=window_mode,
        )
        ref_freq = float(delay_freq[-1])
        delays_s, delay_bins = _delay_bins(dm, delay_freq, ref_freq, tsamp)
        read_start = int(final_start + delay_bins.min())
        read_stop = int(final_stop + delay_bins.max())
        total_samples = nsubint * nsblk
        if read_start < 0 or read_stop > total_samples:
            need_before = max(0, -read_start)
            need_after = max(0, read_stop - total_samples)
            raise ValueError(
                "Requested dedispersion window crosses this FITS boundary. "
                "Pre-combine the required adjacent FITS files and retry. "
                f"Need {need_before} samples before and {need_after} samples after."
            )

        row_start = read_start // nsblk
        row_stop = int(np.ceil(read_stop / nsblk))
        storage_rows = np.asarray(table["DATA"][row_start:row_stop])
        storage = _normalize_data_rows(
            storage_rows, nsblk=nsblk, npol=npol, nchan=nchan
        )[:, :, :, chan_indices]
        storage = storage.astype(np.float64, copy=False)

        if apply_scales:
            if "DAT_SCL" not in table.names or "DAT_OFFS" not in table.names:
                raise ValueError("PSRFITS DATA decoding requires DAT_SCL and DAT_OFFS columns.")
            scales = _reshape_scale_column(
                table["DAT_SCL"][row_start:row_stop],
                nrows=row_stop - row_start,
                npol=npol,
                nchan=nchan,
                name="DAT_SCL",
            )[:, :, chan_indices]
            offsets = _reshape_scale_column(
                table["DAT_OFFS"][row_start:row_stop],
                nrows=row_stop - row_start,
                npol=npol,
                nchan=nchan,
                name="DAT_OFFS",
            )[:, :, chan_indices]
            # Decode in place: for a full-band DM~528 slice the dispersion
            # padding alone spans about 1.2 s, so a second float64 copy can
            # otherwise cost several GiB.
            storage *= scales[:, None, :, :]
            storage += offsets[:, None, :, :]
            decoded_rows = storage
        else:
            decoded_rows = storage

        decoded_flat = decoded_rows.reshape(-1, npol, chan_indices.size)
        local_start = read_start - row_start * nsblk
        local_stop = local_start + (read_stop - read_start)
        raw_window = decoded_flat[local_start:local_stop]
        start_mjd = _start_mjd(hdr0)
        source_name = str(hdr0.get("SRC_NAME", ""))

    dedispersed = _dedisperse_no_wrap(
        raw_window,
        read_start_sample=read_start,
        final_start_sample=final_start,
        final_stop_sample=final_stop,
        delay_bins=delay_bins,
    )
    freq_selected = freq_all[chan_indices]
    downsampled, freq_down = _downsample_sum(
        dedispersed,
        freq_selected,
        tdownsamp=tdownsamp,
        fdownsamp=fdownsamp,
    )

    if rfi_method == "none":
        rfi_mask = np.array([], dtype=int)
        pol_balance_scale = 1.0
    else:
        aa = raw_window[:, 0, :]
        bb = raw_window[:, 1, :]
        bb_mean = float(np.nanmean(bb))
        pol_balance_scale = float(np.nanmean(aa) / bb_mean) if bb_mean != 0 else 1.0
        intensity_proxy = (aa + pol_balance_scale * bb) / 2.0
        rfi_mask = _fastcal_compatible_rfi_mask(
            intensity_proxy,
            method=rfi_method,
            threshold=float(baseband_std),
            Fdownsamp=fdownsamp,
        )
        rfi_mask = np.asarray(rfi_mask, dtype=int)
        if rfi_mask.size:
            downsampled[:, :, rfi_mask] = np.nan

    raw_time = np.arange(final_start, final_stop, dtype=np.float64) * tsamp
    time_s = raw_time.reshape(-1, tdownsamp).mean(axis=1)
    time_from_toa_ms = (time_s - toa_corrected) * 1000.0
    delay_freq_down = delay_freq.reshape(-1, fdownsamp).mean(axis=1)
    pulse_mjd = start_mjd + toa_corrected / SECONDS_PER_DAY

    metadata = {
        "fits_path": str(path),
        "source_name": source_name,
        "input_pol_type": pol_type or "AABBCRCI",
        "output_polarization_basis": "AABBCRCI",
        "axis_order": ["time", "polarization", "frequency"],
        "polarization_labels": list(POLARIZATION_LABELS),
        "storage_values_decoded_with_DAT_SCL_DAT_OFFS": bool(apply_scales),
        "input_shape": [nsubint, nsblk, npol, nchan],
        "output_shape": list(downsampled.shape),
        "toa_s": float(toa_s),
        "toa_corrected_s": float(toa_corrected),
        "start_mjd": float(start_mjd),
        "pulse_mjd": float(pulse_mjd),
        "requested_half_window_ms": float(window_ms),
        "actual_output_start_from_toa_ms": float(time_from_toa_ms[0]),
        "actual_output_stop_from_toa_ms": float(time_from_toa_ms[-1]),
        "window_mode": window_mode,
        "half_window_samples": int(half_samples),
        "filename_subints": int(filename_subints),
        "final_start_sample": int(final_start),
        "final_stop_sample": int(final_stop),
        "read_start_sample": int(read_start),
        "read_stop_sample": int(read_stop),
        "tsamp_s": float(tsamp),
        "tdownsamp": int(tdownsamp),
        "fdownsamp": int(fdownsamp),
        "output_tsamp_s": float(tsamp * tdownsamp),
        "dm": float(dm),
        "dispersion_delay_span_s": float(delays_s.max() - delays_s.min()),
        "startfreq_MHz": float(startfreq),
        "endfreq_MHz": float(endfreq),
        "dedispersion_reference_MHz": float(ref_freq),
        "frequency_grid_mode": frequency_grid,
        "chan_start_index": int(chan_indices.min()),
        "chan_stop_index_exclusive": int(chan_indices.max() + 1),
        "raw_selected_channels": int(chan_indices.size),
        "output_channels": int(freq_down.size),
        "rfi_method": rfi_method,
        "rfi_initial_threshold": float(baseband_std),
        "rfi_mask_count": int(rfi_mask.size),
        "rfi_intensity_proxy": "(AA + scale*BB)/2",
        "rfi_pol_balance_scale": float(pol_balance_scale),
        "downsampling_operation": "sum (matching SPcut.py)",
        "dedispersion_wrap": False,
    }
    return FullPolSlice(
        data=downsampled,
        freq_MHz=freq_down,
        dedispersion_freq_MHz=delay_freq_down,
        time_s=time_s,
        time_from_toa_ms=time_from_toa_ms,
        chan_indices=chan_indices,
        delay_bins=delay_bins,
        rfi_mask=rfi_mask,
        metadata=metadata,
    )


def _file_number(path: Path) -> int:
    """Best-effort reproduction of SPcut's filename number token."""
    stem = path.stem
    if stem.startswith("combined"):
        match = re.search(r"_(\d+)to", stem)
        if match:
            return int(match.group(1))
    match = re.search(r"(\d{4})$", stem)
    return int(match.group(1)) if match else 0


def default_output_path(
    fits_path: str | Path,
    *,
    result: FullPolSlice,
    toa_s: float,
    dm: float,
    burst_id: str | None,
) -> Path:
    """Construct an SPcut-like filename, with an explicit full-pol suffix."""
    path = Path(fits_path)
    pulse_utc = Time(result.metadata["pulse_mjd"], format="mjd", scale="utc").to_datetime(
        timezone=timezone.utc
    )
    pulse_bj = pulse_utc.astimezone(BEIJING_TIMEZONE)
    date = pulse_bj.strftime("%Y%m%d")
    file_number = _file_number(path)
    burst = (burst_id or "0").zfill(5)
    return Path.cwd() / (
        f"{date}_{file_number:04d}_toa{round(float(toa_s), 4)}s_"
        f"subint{result.metadata['filename_subints']}_"
        f"Td{result.metadata['tdownsamp']}_Fd{result.metadata['fdownsamp']}_"
        f"DM{dm}_B{burst}_fullpol.npz"
    )


def save_fullpol_slice(
    output_path: str | Path,
    result: FullPolSlice,
    *,
    overwrite: bool = False,
) -> Path:
    """Save the slice and its complete data contract as a compressed NPZ."""
    output = Path(output_path).expanduser().resolve()
    if output.suffix.lower() != ".npz":
        output = output.with_suffix(".npz")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output}. Use --overwrite to replace it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        data=result.data,
        freq_MHz=result.freq_MHz,
        dedispersion_freq_MHz=result.dedispersion_freq_MHz,
        time_s=result.time_s,
        time_from_toa_ms=result.time_from_toa_ms,
        chan_indices=result.chan_indices,
        delay_bins=result.delay_bins,
        rfi_mask=result.rfi_mask,
        axis_order=np.asarray(("time", "polarization", "frequency")),
        polarization_labels=np.asarray(POLARIZATION_LABELS),
        polarization_basis=np.asarray("AABBCRCI"),
        metadata_json=json.dumps(_jsonable(result.metadata), ensure_ascii=False, indent=2),
    )
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    # Defaults below intentionally match pipeline/SPcut.py.
    parser.add_argument("-t", "--toa", dest="toa", type=float, default=0.0, help="TOA in seconds relative to this FITS (default: 0).")
    parser.add_argument("-w", "--window", dest="window", type=float, default=20.0, help="Requested half-window in ms (default: 20).")
    parser.add_argument("-sf", "--startfreq", dest="startfreq", type=float, default=1000.0, help="Lower frequency boundary in MHz (default: 1000).")
    parser.add_argument("-ef", "--endfreq", dest="endfreq", type=float, default=1500.0, help="Upper frequency boundary in MHz (default: 1500).")
    parser.add_argument("-td", dest="tdsamp", type=int, default=1, help="Time downsampling factor; sums samples (default: 1).")
    parser.add_argument("-fd", dest="fdsamp", type=int, default=1, help="Frequency downsampling factor; sums channels (default: 1).")
    parser.add_argument("-dm", "--dm", dest="dm", type=float, default=527.7, help="Dispersion measure (default: 527.7).")
    parser.add_argument("-ID", "--ID", dest="burst_id", type=str, default=None, help="Burst ID used in the default output filename.")
    parser.add_argument("-f", dest="fits_path", type=str, default="", help="Input four-polarization FITS.")
    parser.add_argument("-b", dest="baseband_std", type=float, default=1.0, help="Initial RFI threshold (default: 1).")
    parser.add_argument("-o", "--output", default=None, help="Output NPZ; default uses an SPcut-like filename in the current directory.")
    parser.add_argument("--rfi-method", choices=("fft", "threshold", "none"), default="fft", help="RFI mask method (default: fft, matching SPcut.py).")
    parser.add_argument("--window-mode", choices=("spcut", "centered"), default="spcut", help="spcut preserves legacy subint rounding; centered gives exactly +/- window around TOA.")
    parser.add_argument("--frequency-grid", choices=("spcut", "dat_freq"), default="spcut", help="Frequency selection/delay convention (default: spcut compatibility).")
    parser.add_argument("--storage-values", action="store_true", help="Do not apply DAT_SCL/DAT_OFFS; intended only for diagnostics.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output NPZ.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if not args.fits_path:
            raise ValueError("Input FITS is required; pass it with -f.")
        result = extract_fullpol_slice(
            args.fits_path,
            toa_s=args.toa,
            window_ms=args.window,
            startfreq=args.startfreq,
            endfreq=args.endfreq,
            tdownsamp=args.tdsamp,
            fdownsamp=args.fdsamp,
            dm=args.dm,
            baseband_std=args.baseband_std,
            rfi_method=args.rfi_method,
            window_mode=args.window_mode,
            frequency_grid=args.frequency_grid,
            apply_scales=not args.storage_values,
        )
        output = (
            Path(args.output)
            if args.output is not None
            else default_output_path(
                args.fits_path,
                result=result,
                toa_s=args.toa,
                dm=args.dm,
                burst_id=args.burst_id,
            )
        )
        output = save_fullpol_slice(output, result, overwrite=args.overwrite)
        print("Full-polarization slice complete")
        print(f"Output: {output}")
        print(f"Shape: {result.data.shape} [time, polarization, frequency]")
        print("Basis: AABBCRCI (decoded, not polarization-calibrated)")
        print(f"Frequency: {result.freq_MHz.min():.6f}-{result.freq_MHz.max():.6f} MHz")
        print(f"Time resolution: {result.metadata['output_tsamp_s'] * 1e6:.6f} us")
        print(f"RFI mask: {result.rfi_mask.size}/{result.data.shape[2]} channels")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
