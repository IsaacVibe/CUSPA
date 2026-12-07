#!/usr/bin/env python3
"""
Fold full-polarization FAST noise diode data.

This module is intentionally standalone: it does not modify FASTcal.py.  FAST
full-polarization input is treated as raw AABBCRCI correlation products and is
converted to solved IQUV by default.  The default pulsar convention is
``V=-2CI``; callers can explicitly select the alternate sign convention.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from astropy.io import fits


POL_DIR = Path(__file__).resolve().parent
CAL_DIR = POL_DIR.parent / "cal"
# DeRFI.py is maintained in the neighbouring calibration directory.
if str(CAL_DIR) not in sys.path:
    sys.path.append(str(CAL_DIR))

try:
    from DeRFI import channel_zap_fft as _channel_zap_fft
except Exception as exc:  # pragma: no cover - depends on local installation
    _channel_zap_fft = None
    _DERFI_IMPORT_ERROR = exc
else:
    _DERFI_IMPORT_ERROR = None


RFIMaskFunction = Callable[..., np.ndarray]


def _normalize_pol_basis(value: str) -> str:
    """Normalize supported four-product polarization basis names."""
    basis = value.upper().replace("_", "").replace("-", "").replace(" ", "")
    if basis in {"AABBCRCI", "CORR", "RAW", "XXYYREIM"}:
        return "AABBCRCI"
    if basis == "IQUV":
        return "IQUV"
    raise ValueError("Polarization basis must be 'AABBCRCI' (raw correlations) or 'IQUV'.")


def convert_polarization_products(
    data: np.ndarray | np.ma.MaskedArray,
    *,
    input_basis: str = "AABBCRCI",
    output_basis: str = "IQUV",
    v_sign: float = 1.0, #Pulsar convention; +1 for IAU convention
) -> np.ma.MaskedArray:
    """Convert the polarization axis between raw correlations and Stokes.

    The polarization axis must be the penultimate axis.  For linear receptors,
    ``AABBCRCI -> IQUV`` uses ``I=AA+BB``, ``Q=AA-BB``, ``U=2CR`` and
    ``V=v_sign*2CI``.  The default ``v_sign=-1`` gives the requested pulsar
    convention ``V=-2CI``; set ``v_sign=+1`` for the alternate convention.
    """
    source = _normalize_pol_basis(input_basis)
    target = _normalize_pol_basis(output_basis)
    array = np.ma.asarray(data)
    if array.ndim < 2 or array.shape[-2] != 4:
        raise ValueError(
            f"Expected a four-product penultimate polarization axis, got {array.shape}."
        )
    if float(v_sign) not in {-1.0, 1.0}:
        raise ValueError("v_sign must be +1 or -1.")
    if source == target:
        return np.ma.array(array, copy=True)

    result = np.ma.empty(array.shape, dtype=np.result_type(array.dtype, np.float64))
    if source == "AABBCRCI" and target == "IQUV":
        aa, bb, cr, ci = (array[..., index, :] for index in range(4))
        result[..., 0, :] = aa + bb
        result[..., 1, :] = aa - bb
        result[..., 2, :] = 2.0 * cr
        result[..., 3, :] = float(v_sign) * 2.0 * ci
    else:
        stokes_i, stokes_q, stokes_u, stokes_v = (
            array[..., index, :] for index in range(4)
        )
        result[..., 0, :] = 0.5 * (stokes_i + stokes_q)
        result[..., 1, :] = 0.5 * (stokes_i - stokes_q)
        result[..., 2, :] = 0.5 * stokes_u
        result[..., 3, :] = 0.5 * float(v_sign) * stokes_v
    return result


def _fastcal_compatible_rfi_mask(
    data: np.ndarray,
    method: str = "fft",
    threshold: float = 1.0,
    Fdownsamp: int = 1,
    saveopt: bool = False,
    savepath: str | Path = "RFI_mask.txt",
) -> np.ndarray:
    """
    RFI masker matching ``FASTcal.RFI_mask``.

    The FFT branch calls ``DeRFI.channel_zap_fft`` directly, avoiding unrelated
    FASTcal dependencies while preserving its threshold-halving loop.
    """
    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError(f"RFI_mask expects 2-D [time, channel] data, got {array.shape}.")
    if Fdownsamp <= 0:
        raise ValueError("Fdownsamp must be positive.")

    nchan = array.shape[1] // Fdownsamp
    if nchan <= 0:
        raise ValueError("RFI_mask received no usable frequency channels.")
    rfi_zap = 100.0

    if method == "threshold":
        baseline = np.sum(array, axis=0)
        peak = np.max(baseline)
        if not np.isfinite(peak) or peak == 0:
            mask_down = np.array([], dtype=int)
        else:
            bandpass = baseline / peak
            mask_down = np.array([], dtype=int)
            spread = np.std(bandpass)
            if np.isfinite(spread) and spread > 0:
                while rfi_zap > 25:
                    threshold += 0.1
                    mask = np.argwhere(
                        bandpass >= threshold * spread + np.mean(bandpass)
                    )
                    mask_down = np.unique(mask // Fdownsamp).astype(int)
                    rfi_zap = len(mask_down) / nchan * 100.0
    elif method == "fft":
        if _channel_zap_fft is None:  # pragma: no cover - depends on local installation
            raise ImportError(
                f"Could not import DeRFI.channel_zap_fft: {_DERFI_IMPORT_ERROR}"
            )

        mask_down = np.array([], dtype=int)
        while rfi_zap > 25 and threshold > 0:
            mask = np.argwhere(_channel_zap_fft(array.T, threshold).mask).flatten()
            mask_down = np.unique(mask // Fdownsamp).astype(int)
            threshold /= 2
            rfi_zap = len(mask_down) / nchan * 100.0
    else:
        raise ValueError(f"Invalid RFI method {method!r}; use 'threshold' or 'fft'.")

    if saveopt:
        np.savetxt(savepath, mask_down, fmt="%d")
    return mask_down


def _resolve_rfi_mask(
    rfi_mask_func: RFIMaskFunction | None = None,
    *,
    method: str = "fft",
) -> tuple[RFIMaskFunction, str]:
    """Return an injectable RFI masker and a provenance label."""
    if rfi_mask_func is not None:
        return rfi_mask_func, "caller-supplied"
    backend = "DeRFI.channel_zap_fft" if method == "fft" else "FASTcal-compatible threshold"
    return _fastcal_compatible_rfi_mask, backend


def _read_fits_metadata(fits_path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Read DATA and minimal metadata from a FAST PSRFITS-like file."""
    with fits.open(fits_path, memmap=True) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header
        raw_data = hdul[1].data["DATA"]

        nsubint = int(hdr1.get("NAXIS2", raw_data.shape[0]))
        nsblk = int(hdr1["NSBLK"])
        nchan = int(hdr0.get("OBSNCHAN", hdr1.get("NCHAN", 0)))
        npol = int(hdr1.get("NPOL", hdr0.get("NPOL", 4)))
        tsamp = float(hdr1["TBIN"])

        freq = None
        if "DAT_FREQ" in hdul[1].data.names:
            freq_data = np.asarray(hdul[1].data["DAT_FREQ"])
            if freq_data.ndim == 1:
                freq = freq_data
            else:
                freq = freq_data[0]
        if freq is None:
            obsfreq = float(hdr0.get("OBSFREQ", np.nan))
            obsbw = float(hdr0.get("OBSBW", np.nan))
            if np.isfinite(obsfreq) and np.isfinite(obsbw) and nchan > 0:
                freq = np.linspace(obsfreq - obsbw / 2, obsfreq + obsbw / 2, nchan)
            else:
                freq = np.arange(nchan, dtype=float)

    info = {
        "nsubint": nsubint,
        "nsblk": nsblk,
        "npol": npol,
        "nchan": nchan,
        "tsamp_s": tsamp,
        "raw_data_shape": tuple(int(x) for x in raw_data.shape),
    }
    return raw_data, np.asarray(freq), info


def _read_fits_scale_columns(
    fits_path: str | Path,
    *,
    nsubint: int,
    npol: int,
    nchan: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read per-row DAT_SCL/DAT_OFFS as [subint,pol,channel].

    PSRFITS storage values must be decoded as ``DATA*DAT_SCL+DAT_OFFS``.
    Missing columns are represented by identity scale/zero offset for legacy
    files, and the returned flag records whether both columns were present.
    """
    expected = nsubint * npol * nchan
    with fits.open(fits_path, memmap=True) as hdul:
        table = hdul[1].data
        names = set(table.names or ())
        has_both = {"DAT_SCL", "DAT_OFFS"}.issubset(names)
        if "DAT_SCL" in names:
            scale = np.asarray(table["DAT_SCL"])
            if scale.size != expected:
                raise ValueError(
                    f"DAT_SCL has {scale.size} values; expected {expected}."
                )
            scale = scale.reshape(nsubint, npol, nchan).copy()
        else:
            scale = np.ones((nsubint, npol, nchan), dtype=np.float32)
        if "DAT_OFFS" in names:
            offset = np.asarray(table["DAT_OFFS"])
            if offset.size != expected:
                raise ValueError(
                    f"DAT_OFFS has {offset.size} values; expected {expected}."
                )
            offset = offset.reshape(nsubint, npol, nchan).copy()
        else:
            offset = np.zeros((nsubint, npol, nchan), dtype=np.float32)
    return scale, offset, has_both


def _as_fullpol_view(raw_data: np.ndarray, *, nsblk: int, npol: int, nchan: int) -> np.ndarray:
    """
    Normalize FITS DATA to a view shaped [nsubint, nsblk, npol, nchan].

    FAST/PSRFITS files may store DATA either with explicit trailing dimensions
    or as a flattened row.  This function only reshapes/squeezes; it does not
    interpret the polarization products.
    """
    data = np.asarray(raw_data)
    if data.ndim > 0 and data.shape[-1] == 1:
        data = np.squeeze(data, axis=-1)

    if data.ndim == 4 and data.shape[1:] == (nsblk, npol, nchan):
        return data

    if data.ndim == 3:
        if data.shape[1:] == (nsblk, npol * nchan):
            return data.reshape(data.shape[0], nsblk, npol, nchan)
        if data.shape[1:] == (nsblk * npol, nchan):
            return data.reshape(data.shape[0], nsblk, npol, nchan)

    if data.ndim == 2 and data.shape[1] == nsblk * npol * nchan:
        return data.reshape(data.shape[0], nsblk, npol, nchan)

    expected = (
        f"[nsubint, {nsblk}, {npol}, {nchan}, 1] or a flattened equivalent"
    )
    raise ValueError(f"Unsupported DATA shape {data.shape}; expected {expected}.")


def _calculate_cutoff(
    *,
    nsubint: int,
    nsblk: int,
    tsamp_s: float,
    duration_noise: float,
    period_noise: float,
    noise_cutoff: int | None,
    drop_last_period: bool,
) -> dict[str, Any]:
    """Calculate the subint cutoff and period bookkeeping."""
    samples_per_period = int(round(period_noise / tsamp_s))
    if samples_per_period <= 0:
        raise ValueError("samples_per_period must be positive.")

    if not np.isclose(samples_per_period * tsamp_s, period_noise, rtol=0, atol=tsamp_s / 2):
        raise ValueError(
            "period_noise is not close to an integer number of samples: "
            f"period={period_noise}, tsamp={tsamp_s}, rounded samples={samples_per_period}"
        )

    if samples_per_period % nsblk != 0:
        raise ValueError(
            f"samples_per_period={samples_per_period} is not divisible by nsblk={nsblk}; "
            "this first implementation expects period boundaries to align with subints."
        )

    subints_per_period = samples_per_period // nsblk
    nominal_cycles = int(np.floor(duration_noise / period_noise))
    cycles_to_use = nominal_cycles - 1 if drop_last_period else nominal_cycles
    cycles_to_use = max(cycles_to_use, 0)
    auto_cutoff = cycles_to_use * subints_per_period
    requested_cutoff = int(noise_cutoff) if noise_cutoff is not None else auto_cutoff
    nsub_cutoff = min(max(requested_cutoff, 0), nsubint)

    return {
        "samples_per_period": samples_per_period,
        "subints_per_period": subints_per_period,
        "nominal_cycles": nominal_cycles,
        "cycles_to_use_requested": cycles_to_use,
        "auto_nsub_cutoff": auto_cutoff,
        "nsub_cutoff": nsub_cutoff,
        "cutoff_was_manual": noise_cutoff is not None,
    }


def _fold_cycles(
    data: np.ndarray,
    *,
    nsub_cutoff: int,
    samples_per_period: int,
    dat_scl: np.ndarray | None = None,
    dat_offs: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Fold [nsubint, nsblk, npol, nchan] data by integer noise periods."""
    limited = data[:nsub_cutoff]
    nsub, nsblk, npol, nchan = limited.shape
    if samples_per_period % nsblk != 0:
        raise ValueError(
            f"samples_per_period={samples_per_period} must be divisible by nsblk={nsblk}."
        )
    subints_per_period = samples_per_period // nsblk
    usable_subints = (nsub // subints_per_period) * subints_per_period
    usable_samples = usable_subints * nsblk
    n_cycles = usable_subints // subints_per_period
    if n_cycles <= 0:
        raise ValueError(
            "No complete noise diode period remains after cutoff. "
            f"nsub_cutoff={nsub_cutoff}, samples_per_period={samples_per_period}"
        )

    # Raw FAST samples are 8-bit.  A float64 accumulator exactly represents
    # the integer sum of hundreds of cycles and avoids allocating a ~512 MiB
    # float64 temporary for every 4096-sample cycle at full bandwidth.
    # A FITS binary-table DATA column contains gaps between SUBINT rows for
    # the other table columns.  Reshaping across the SUBINT axis therefore
    # materializes a contiguous copy of the entire input (about 19 GiB here),
    # which can dominate runtime and trigger swapping.  Accumulate in the
    # native [subint, sample, pol, channel] layout and reshape only the small
    # folded result.
    folded_by_subint = np.zeros(
        (subints_per_period, nsblk, npol, nchan), dtype=np.float64
    )
    if (dat_scl is None) != (dat_offs is None):
        raise ValueError("dat_scl and dat_offs must be supplied together")
    if dat_scl is None:
        for icyc in range(n_cycles):
            start = icyc * subints_per_period
            stop = start + subints_per_period
            np.add(
                folded_by_subint,
                limited[start:stop],
                out=folded_by_subint,
                casting="unsafe",
            )
    else:
        scale = np.asarray(dat_scl)[:usable_subints]
        offset = np.asarray(dat_offs)[:usable_subints]
        if scale.shape != (usable_subints, npol, nchan):
            raise ValueError(f"Unexpected DAT_SCL shape {scale.shape}")
        if offset.shape != scale.shape:
            raise ValueError(f"Unexpected DAT_OFFS shape {offset.shape}")
        # Decode one SUBINT at a time.  This limits the float64 temporary to
        # ~128 MiB for the real 1024x4x4096 FAST layout instead of decoding the
        # complete ~20 GiB observation in memory.
        decoded = np.empty((nsblk, npol, nchan), dtype=np.float64)
        for irow in range(usable_subints):
            np.multiply(limited[irow], scale[irow][None, :, :], out=decoded)
            decoded += offset[irow][None, :, :]
            folded_by_subint[irow % subints_per_period] += decoded
    folded_by_subint /= np.float64(n_cycles)
    folded = folded_by_subint.reshape(samples_per_period, npol, nchan)
    return folded, n_cycles, usable_samples


def _remove_contaminated_subints(
    data: np.ndarray,
    contaminated_range: tuple[int, int] | None,
    *,
    nsblk: int,
) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Apply the sample-to-subint excision convention used by FASTcal.noise_fold_V2."""
    if contaminated_range is None:
        return data, None

    sample_start, sample_stop = (int(value) for value in contaminated_range)
    if sample_start < 0 or sample_stop < sample_start:
        raise ValueError(
            "contaminated_range must be non-negative sample indices with stop >= start."
        )
    subint_start = sample_start // nsblk
    subint_stop = sample_stop // nsblk
    if subint_start >= data.shape[0]:
        return data, (subint_start, subint_stop)
    cleaned = np.concatenate(
        (data[:subint_start], data[min(subint_stop, data.shape[0]) :]), axis=0
    )
    return cleaned, (subint_start, subint_stop)


def inspect_noise_tail(
    fits_path: str | Path,
    tail: int = 10,
    length: int = 10,
    pol_index: int = 0,
    savefig: str | Path | None = None,
) -> dict[str, Any]:
    """
    Plot a tail section of the full-polarization noise data for cutoff checking.

    The plot is only written when ``savefig`` is provided.  The displayed image
    is [frequency, time] for a single raw polarization product.
    """
    data_raw, freq, meta = _read_fits_metadata(fits_path)
    data = _as_fullpol_view(
        data_raw,
        nsblk=meta["nsblk"],
        npol=meta["npol"],
        nchan=meta["nchan"],
    )

    if not 0 <= pol_index < meta["npol"]:
        raise ValueError(f"pol_index={pol_index} outside [0, {meta['npol']}).")

    nsub = data.shape[0]
    start = max(nsub - int(tail), 0)
    stop = min(start + int(length), nsub)
    tail_data = data[start:stop, :, pol_index, :].reshape(-1, meta["nchan"])

    if savefig is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(dpi=200, figsize=(10, 5))
        plt.imshow(tail_data.T, cmap="hot", origin="lower", aspect="auto")
        plt.title(f"Noise tail check: subint {start}:{stop}, pol {pol_index}")
        plt.xlabel("Time sample within selected subints")
        plt.ylabel("Frequency channel")
        plt.colorbar(label="Raw correlated product")
        plt.tight_layout()
        plt.savefig(savefig)
        plt.close()

    return {
        "fits_path": str(fits_path),
        "tail_start_subint": int(start),
        "tail_stop_subint": int(stop),
        "tail_shape": tuple(int(x) for x in tail_data.shape),
        "freq_MHz_min": float(np.nanmin(freq)),
        "freq_MHz_max": float(np.nanmax(freq)),
        **meta,
    }


def inspect_noise_cutoff(
    fits_path: str | Path,
    *,
    duration_noise: float = 60.0,
    period_noise: float = 0.201326592,
    noise_cutoff: int | None = None,
    drop_last_period: bool = False,
    before: int = 12,
    after: int = 12,
    max_time_bins: int = 4096,
    input_basis: str = "AABBCRCI",
    v_sign: float = -1.0,
    savefig: str | Path | None = None,
):
    """Plot Stokes-I subints around a candidate noise cutoff.

    This is the full-polarization counterpart of ``FASTcal.check_noise``.  The
    candidate is calculated with the same duration/period bookkeeping used by
    the fold unless ``noise_cutoff`` is supplied manually.  Raw AA and BB are
    solved to Stokes I before plotting.
    """
    import matplotlib.pyplot as plt

    raw_data, freq, meta = _read_fits_metadata(fits_path)
    data = _as_fullpol_view(
        raw_data,
        nsblk=meta["nsblk"],
        npol=meta["npol"],
        nchan=meta["nchan"],
    )
    cutoff = _calculate_cutoff(
        nsubint=data.shape[0],
        nsblk=meta["nsblk"],
        tsamp_s=meta["tsamp_s"],
        duration_noise=duration_noise,
        period_noise=period_noise,
        noise_cutoff=noise_cutoff,
        drop_last_period=drop_last_period,
    )
    candidate = int(cutoff["nsub_cutoff"])
    start = max(candidate - int(before), 0)
    stop = min(candidate + int(after), data.shape[0])
    if stop <= start:
        raise ValueError("The requested cutoff inspection window is empty.")

    if _normalize_pol_basis(input_basis) != "AABBCRCI":
        raise ValueError("Cutoff inspection expects raw AABBCRCI FITS input.")
    if max_time_bins <= 0:
        raise ValueError("max_time_bins must be positive.")
    selected = data[start:stop].reshape(-1, meta["npol"], meta["nchan"])
    time_rebin = max(1, int(np.ceil(selected.shape[0] / max_time_bins)))
    plotted_bins = int(np.ceil(selected.shape[0] / time_rebin))
    intensity = np.empty((plotted_bins, meta["nchan"]), dtype=np.float64)
    chunk_bins = 128
    for bin_start in range(0, plotted_bins, chunk_bins):
        bin_stop = min(bin_start + chunk_bins, plotted_bins)
        sample_start = bin_start * time_rebin
        sample_stop = min(bin_stop * time_rebin, selected.shape[0])
        raw_i = selected[sample_start:sample_stop, 0, :].astype(np.float64)
        raw_i += selected[sample_start:sample_stop, 1, :]
        for local_bin, output_bin in enumerate(range(bin_start, bin_stop)):
            local_start = local_bin * time_rebin
            local_stop = min(local_start + time_rebin, raw_i.shape[0])
            intensity[output_bin] = raw_i[local_start:local_stop].mean(axis=0)
    extent = (float(start), float(stop), float(freq[0]), float(freq[-1]))
    fig, ax = plt.subplots(figsize=(11, 5), dpi=180, constrained_layout=True)
    image = ax.imshow(
        intensity.T,
        cmap="hot",
        origin="lower",
        aspect="auto",
        extent=extent,
    )
    ax.axvline(candidate, color="cyan", lw=1.2, label=f"Noise_cutoff={candidate}")
    ax.set_title("Pre-fold cutoff check — Stokes I = AA + BB")
    ax.set_xlabel("Original SUBINT index (pre-fold)")
    ax.set_ylabel("Frequency (MHz)")
    ax.legend(loc="upper right")
    fig.colorbar(image, ax=ax, pad=0.02, label="Unfolded Stokes-I intensity (counts)")
    if savefig is not None:
        fig.savefig(savefig, bbox_inches="tight")

    info = {
        **meta,
        **cutoff,
        "inspection_start_subint": int(start),
        "inspection_stop_subint": int(stop),
        "inspection_shape": tuple(int(value) for value in intensity.shape),
        "inspection_raw_time_samples": int(selected.shape[0]),
        "inspection_time_rebin": int(time_rebin),
        "input_pol_basis": _normalize_pol_basis(input_basis),
        "display_quantity": "Stokes I = AA + BB",
    }
    return fig, ax, info


def fold_fullpol_noise(
    fits_path: str | Path,
    duration_noise: float = 60.0,
    period_noise: float = 0.201326592,
    duty_cycle: float = 0.5,
    noise_phase: int | None = None,
    noise_cutoff: int | None = None,
    contaminated_range: tuple[int, int] | None = None,
    drop_last_period: bool = True,
    rfi_method: str = "fft",
    mask_combine: str = "intersection",
    input_basis: str = "AABBCRCI",
    output_basis: str = "IQUV",
    v_sign: float = -1.0,
    pol_labels: str | Sequence[str] | None = None,
    apply_scales: bool = True,
    save_npz: str | Path | None = None,
    savefig: str | Path | None = None,
    rfi_mask_func: RFIMaskFunction | None = None,
) -> tuple[np.ma.MaskedArray, np.ndarray, dict[str, Any]]:
    """
    Fold full-polarization noise diode data into [phase, pol, chan].

    Raw AABBCRCI products are folded and converted to ``output_basis``;
    the default returned/saved order is solved IQUV.
    """
    function_started = time.perf_counter()
    stage_started = function_started
    timing_s: dict[str, float] = {}
    data_raw, freq, meta = _read_fits_metadata(fits_path)
    data = _as_fullpol_view(
        data_raw,
        nsblk=meta["nsblk"],
        npol=meta["npol"],
        nchan=meta["nchan"],
    )
    if meta["npol"] != 4:
        raise ValueError(f"Expected 4 polarization products, found {meta['npol']}.")
    timing_s["fits_open_and_view"] = time.perf_counter() - stage_started

    cutoff = _calculate_cutoff(
        nsubint=data.shape[0],
        nsblk=meta["nsblk"],
        tsamp_s=meta["tsamp_s"],
        duration_noise=duration_noise,
        period_noise=period_noise,
        noise_cutoff=noise_cutoff,
        drop_last_period=drop_last_period,
    )

    limited = data[: cutoff["nsub_cutoff"]]
    cleaned, contaminated_subints = _remove_contaminated_subints(
        limited, contaminated_range, nsblk=meta["nsblk"]
    )
    scale_columns_present = False
    cleaned_scl = cleaned_offs = None
    if apply_scales:
        dat_scl, dat_offs, scale_columns_present = _read_fits_scale_columns(
            fits_path,
            nsubint=meta["nsubint"],
            npol=meta["npol"],
            nchan=meta["nchan"],
        )
        limited_scl = dat_scl[: cutoff["nsub_cutoff"]]
        limited_offs = dat_offs[: cutoff["nsub_cutoff"]]
        cleaned_scl, _ = _remove_contaminated_subints(
            limited_scl, contaminated_range, nsblk=meta["nsblk"]
        )
        cleaned_offs, _ = _remove_contaminated_subints(
            limited_offs, contaminated_range, nsblk=meta["nsblk"]
        )
    stage_started = time.perf_counter()
    folded_raw, n_cycles, usable_samples = _fold_cycles(
        cleaned,
        nsub_cutoff=cleaned.shape[0],
        samples_per_period=cutoff["samples_per_period"],
        dat_scl=cleaned_scl,
        dat_offs=cleaned_offs,
    )
    timing_s["cycle_accumulation"] = time.perf_counter() - stage_started

    phase_split = int(
        noise_phase
        if noise_phase is not None
        else round(cutoff["samples_per_period"] * duty_cycle)
    )
    if not 0 < phase_split < cutoff["samples_per_period"]:
        raise ValueError(
            f"duty_cycle={duty_cycle} gives invalid noise_phase={phase_split} "
            f"for samples_per_period={cutoff['samples_per_period']}."
        )

    stage_started = time.perf_counter()
    normalized_output_basis = _normalize_pol_basis(output_basis)
    folded_output = convert_polarization_products(
        folded_raw,
        input_basis=input_basis,
        output_basis=output_basis,
        v_sign=v_sign,
    )
    # FASTcal masks the polarization-combined total intensity.  Construct
    # Stokes I explicitly from the raw correlations regardless of the chosen
    # output basis, rather than treating AA as total intensity.
    if normalized_output_basis == "IQUV":
        folded_stokes = folded_output
    else:
        folded_stokes = convert_polarization_products(
            folded_raw,
            input_basis=input_basis,
            output_basis="IQUV",
            v_sign=v_sign,
        )
    rfi_reference = folded_stokes[:, 0, :]
    timing_s["polarization_conversion"] = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    rfi_masker, rfi_backend = _resolve_rfi_mask(rfi_mask_func, method=rfi_method)
    mask_on = np.asarray(
        rfi_masker(rfi_reference[:phase_split, :], method=rfi_method), dtype=int
    )
    mask_off = np.asarray(
        rfi_masker(rfi_reference[phase_split:, :], method=rfi_method), dtype=int
    )
    on_set = set(mask_on.tolist())
    off_set = set(mask_off.tolist())
    if mask_combine == "intersection":
        combined = on_set & off_set
    elif mask_combine == "union":
        combined = on_set | off_set
    else:
        raise ValueError("mask_combine must be 'intersection' or 'union'.")
    mask = np.array(sorted(combined), dtype=int)
    timing_s["rfi_mask"] = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    # Only the mask needs to be new.  Copying the ~256 MiB folded data here
    # needlessly doubled memory traffic and peak resident memory.
    folded_masked = np.ma.array(folded_output, copy=False)
    if mask.size:
        folded_masked[:, :, mask] = np.ma.masked

    timing_s["apply_mask"] = time.perf_counter() - stage_started
    if pol_labels is None:
        labels = tuple(normalized_output_basis) if normalized_output_basis == "IQUV" else (
            "AA",
            "BB",
            "CR",
            "CI",
        )
    else:
        labels = _normalize_pol_labels(pol_labels)
    info = {
        "fits_path": str(fits_path),
        "raw_shape": tuple(int(x) for x in data.shape),
        "folded_shape": tuple(int(x) for x in folded_masked.shape),
        "tsamp_s": meta["tsamp_s"],
        "duration_noise_s": float(duration_noise),
        "period_noise_s": float(period_noise),
        "duty_cycle": float(duty_cycle),
        "noise_phase": int(phase_split),
        "noise_phase_was_explicit": noise_phase is not None,
        "n_cycles_used": int(n_cycles),
        "nsub_after_contamination_removal": int(cleaned.shape[0]),
        "contaminated_range_samples": contaminated_range,
        "contaminated_range_subints": contaminated_subints,
        "usable_samples": int(usable_samples),
        "drop_last_period": bool(drop_last_period),
        "rfi_method": str(rfi_method),
        "rfi_backend": rfi_backend,
        "derfi_import_error": None if _DERFI_IMPORT_ERROR is None else repr(_DERFI_IMPORT_ERROR),
        "mask_combine": str(mask_combine),
        "mask_on_count": int(mask_on.size),
        "mask_off_count": int(mask_off.size),
        "mask_count": int(mask.size),
        "mask_fraction": float(mask.size / meta["nchan"]),
        "input_pol_basis": _normalize_pol_basis(input_basis),
        "storage_values_decoded_with_DAT_SCL_DAT_OFFS": bool(apply_scales),
        "scale_columns_present": bool(scale_columns_present),
        "output_pol_basis": normalized_output_basis,
        "stokes_v_sign": float(v_sign),
        "polarization_transform": (
            "I=AA+BB; Q=AA-BB; U=2*CR; V=v_sign*2*CI"
            if _normalize_pol_basis(input_basis) == "AABBCRCI"
            and normalized_output_basis == "IQUV"
            else "identity or inverse coherency/Stokes transform"
        ),
        "rfi_reference": "Stokes I = AA + BB",
        "display_pol_labels": labels,
        "timing_s": timing_s,
        **meta,
        **cutoff,
    }

    if savefig is not None:
        stage_started = time.perf_counter()
        _plot_folded_noise(
            folded_masked,
            noise_phase=phase_split,
            savefig=savefig,
            freq_MHz=freq,
            pol_labels=labels,
        )
        timing_s["four_panel_plot"] = time.perf_counter() - stage_started

    if save_npz is not None:
        stage_started = time.perf_counter()
        save_npz = Path(save_npz)
        info["npz_path"] = str(save_npz)
        np.savez_compressed(
            save_npz,
            folded_noise=folded_masked.filled(np.nan),
            mask=mask,
            mask_on=np.unique(mask_on),
            mask_off=np.unique(mask_off),
            freq_MHz=freq,
            axis_order=np.asarray(("phase", "polarization", "frequency")),
            polarization_labels=np.asarray(labels),
            polarization_basis=np.asarray(normalized_output_basis),
            info_json=json.dumps(_jsonable(info), ensure_ascii=False, indent=2),
        )
        timing_s["npz_write"] = time.perf_counter() - stage_started

    timing_s["fold_function_total"] = time.perf_counter() - function_started
    return folded_masked, mask, info


def noise_fold_V2(
    data_noise_combined: str | Path,
    Duration_noise: float,
    contaminated_range: tuple[int, int] | None = None,
    Noise_phase: int = 2048,
    Noise_cutoff: int | None = None,
    P_noise: float = 0.201326592,
    duty_cycle_noise: float = 0.5,
    Tdsamp: int = 8,
    Fdsamp: int = 8,
    *,
    pol_index: int | None = 0,
    input_basis: str = "AABBCRCI",
    output_basis: str = "IQUV",
    v_sign: float = -1.0,
    pol_labels: str | Sequence[str] | None = None,
    rfi_method: str = "fft",
    mask_combine: str = "intersection",
    save_npz: str | Path | None = None,
    savefig: str | Path | None = None,
    rfi_mask_func: RFIMaskFunction | None = None,
    apply_scales: bool = True,
) -> tuple[np.ma.MaskedArray, np.ndarray]:
    """
    FASTcal ``noise_fold_V2`` adapter with optional full-polarization output.

    The positional arguments and the two-item return convention match
    FASTcal.  With the default ``pol_index=0`` the folded result is the same
    two-dimensional ``[phase, channel]`` view expected by existing FASTcal
    consumers.  With the default ``output_basis='IQUV'``, product 0 is solved
    Stokes I (= AA + BB), not raw AA.  Set ``pol_index=None`` to return all
    four solved products as ``[phase, 4, channel]``.  ``Tdsamp`` and
    ``Fdsamp`` are retained only for call compatibility because
    FASTcal.noise_fold_V2 does not use them.
    """
    del Tdsamp, Fdsamp
    folded, mask, _ = fold_fullpol_noise(
        data_noise_combined,
        duration_noise=Duration_noise,
        period_noise=P_noise,
        duty_cycle=duty_cycle_noise,
        noise_phase=Noise_phase,
        noise_cutoff=Noise_cutoff,
        contaminated_range=contaminated_range,
        drop_last_period=False,
        rfi_method=rfi_method,
        mask_combine=mask_combine,
        input_basis=input_basis,
        output_basis=output_basis,
        v_sign=v_sign,
        pol_labels=pol_labels,
        apply_scales=apply_scales,
        save_npz=save_npz,
        savefig=savefig,
        rfi_mask_func=rfi_mask_func,
    )
    if pol_index is None:
        return folded, mask
    if not 0 <= int(pol_index) < folded.shape[1]:
        raise ValueError(f"pol_index={pol_index} outside [0, {folded.shape[1]}).")
    return folded[:, int(pol_index), :], mask


# Descriptive alias retained for callers that want to make the adapter role
# explicit; ``noise_fold_V2`` itself enables a drop-in import-name change.
noise_fold_V2_compatible = noise_fold_V2


def _normalize_pol_labels(pol_labels: str | Sequence[str]) -> tuple[str, str, str, str]:
    """Normalize compact ``IQUV`` or a four-item label sequence."""
    if isinstance(pol_labels, str):
        labels = tuple(pol_labels) if len(pol_labels) == 4 else tuple(
            part.strip() for part in pol_labels.split(",")
        )
    else:
        labels = tuple(str(value) for value in pol_labels)
    if len(labels) != 4 or any(not label for label in labels):
        raise ValueError("pol_labels must be 'IQUV' or a sequence of exactly four labels.")
    return labels  # type: ignore[return-value]


def combine_folded_intensity(
    folded: np.ndarray | np.ma.MaskedArray,
    *,
    polarization_basis: str = "IQUV",
    intensity_weights: Sequence[float] | None = None,
) -> np.ma.MaskedArray:
    """Return a FASTcal-style ``[phase, channel]`` intensity view.

    ``IQUV`` selects the first product.  ``AABBCRCI``/``CORR`` sums the two
    parallel hands.  Explicit four-element ``intensity_weights`` override the
    basis, which is useful when the backend product convention is known.
    """
    data = np.ma.asarray(folded)
    if data.ndim == 2:
        return data
    if data.ndim != 3 or data.shape[1] != 4:
        raise ValueError(f"Expected [phase,4,channel] or [phase,channel], got {data.shape}.")

    if intensity_weights is None:
        basis = polarization_basis.upper().replace("_", "").replace("-", "")
        if basis == "IQUV":
            return np.ma.asarray(data[:, 0, :])
        elif basis in {"AABBCRCI", "CORR", "RAW", "XXYYREIM"}:
            return np.ma.asarray(data[:, 0, :] + data[:, 1, :])
        else:
            raise ValueError(
                "Unknown polarization_basis; use 'IQUV', 'AABBCRCI'/'CORR', "
                "or provide intensity_weights."
            )
    else:
        weights = np.asarray(intensity_weights, dtype=float)
        if weights.shape != (4,):
            raise ValueError("intensity_weights must contain exactly four values.")
    return np.ma.sum(data * weights[None, :, None], axis=1)


def plot_folded_products(
    folded: np.ndarray | np.ma.MaskedArray,
    *,
    freq_MHz: np.ndarray | None = None,
    noise_phase: int | None = None,
    pol_labels: str | Sequence[str] = "IQUV",
    max_phase_bins: int = 1024,
    max_frequency_bins: int = 1024,
    savefig: str | Path | None = None,
):
    """Plot the four folded products as a 2-by-2 dynamic-spectrum figure."""
    import matplotlib.pyplot as plt

    data = np.ma.asarray(folded)
    if data.ndim != 3 or data.shape[1] != 4:
        raise ValueError(f"Expected folded shape [phase,4,channel], got {data.shape}.")
    labels = _normalize_pol_labels(pol_labels)
    phase_stride = max(1, int(np.ceil(data.shape[0] / max_phase_bins)))
    frequency_stride = max(1, int(np.ceil(data.shape[2] / max_frequency_bins)))
    extent = None
    ylabel = "Frequency channel"
    if freq_MHz is not None:
        freq = np.asarray(freq_MHz)
        if freq.shape != (data.shape[2],):
            raise ValueError("freq_MHz length does not match folded channel count.")
        extent = (0, data.shape[0], float(freq[0]), float(freq[-1]))
        ylabel = "Frequency (MHz)"

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=180, constrained_layout=True)
    fig.suptitle("Post-fold IQUV noise-diode template", fontsize=14)
    for ipol, (label, ax) in enumerate(zip(labels, axes.flat)):
        image = ax.imshow(
            data[::phase_stride, ipol, ::frequency_stride].T,
            cmap="hot",
            origin="lower",
            aspect="auto",
            extent=extent,
        )
        if noise_phase is not None:
            ax.axvline(noise_phase, color="cyan", lw=0.9, alpha=0.9)
        ax.set_title(f"Stokes {label}" if label in {"I", "Q", "U", "V"} else label)
        ax.set_xlabel("Folded noise phase bin (post-fold)")
        ax.set_ylabel(ylabel)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    if savefig is not None:
        fig.savefig(savefig, bbox_inches="tight")
    return fig, axes


def plot_folded_intensity(
    folded: np.ndarray | np.ma.MaskedArray,
    *,
    freq_MHz: np.ndarray | None = None,
    noise_phase: int | None = None,
    polarization_basis: str = "IQUV",
    intensity_weights: Sequence[float] | None = None,
    max_phase_bins: int = 1024,
    max_frequency_bins: int = 1024,
    savefig: str | Path | None = None,
):
    """Plot the polarization-combined FASTcal-style intensity image."""
    import matplotlib.pyplot as plt

    intensity = combine_folded_intensity(
        folded,
        polarization_basis=polarization_basis,
        intensity_weights=intensity_weights,
    )
    extent = None
    phase_stride = max(1, int(np.ceil(intensity.shape[0] / max_phase_bins)))
    frequency_stride = max(1, int(np.ceil(intensity.shape[1] / max_frequency_bins)))
    ylabel = "Frequency channel"
    if freq_MHz is not None:
        freq = np.asarray(freq_MHz)
        if freq.shape != (intensity.shape[1],):
            raise ValueError("freq_MHz length does not match folded channel count.")
        extent = (0, intensity.shape[0], float(freq[0]), float(freq[-1]))
        ylabel = "Frequency (MHz)"
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180, constrained_layout=True)
    image = ax.imshow(
        intensity[::phase_stride, ::frequency_stride].T,
        cmap="hot",
        origin="lower",
        aspect="auto",
        extent=extent,
    )
    if noise_phase is not None:
        ax.axvline(noise_phase, color="cyan", lw=0.9, alpha=0.9)
    ax.set_title(f"Post-fold template — Stokes I ({polarization_basis})")
    ax.set_xlabel("Folded noise phase bin (post-fold)")
    ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=ax, pad=0.02, label="Cycle-averaged Stokes-I intensity (counts)")
    if savefig is not None:
        fig.savefig(savefig, bbox_inches="tight")
    return fig, ax, intensity


def _plot_folded_noise(
    folded: np.ma.MaskedArray,
    *,
    noise_phase: int,
    savefig: str | Path,
    freq_MHz: np.ndarray | None = None,
    pol_labels: str | Sequence[str] = "IQUV",
) -> None:
    """Backward-compatible private saver for the public 2-by-2 plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, _ = plot_folded_products(
        folded,
        freq_MHz=freq_MHz,
        noise_phase=noise_phase,
        pol_labels=pol_labels,
        savefig=savefig,
    )
    plt.close(fig)


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/tuples to JSON-friendly objects."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits_path", help="Pre-concatenated full-polarization noise diode FITS file.")
    parser.add_argument("--duration-noise", type=float, default=60.0, help="Nominal injected noise duration in seconds.")
    parser.add_argument("--period-noise", type=float, default=0.201326592, help="Noise diode period in seconds.")
    parser.add_argument("--duty-cycle", type=float, default=0.5, help="Noise ON duty cycle.")
    parser.add_argument(
        "--input-basis",
        default="AABBCRCI",
        choices=["AABBCRCI", "IQUV"],
        help="Polarization basis stored in the FITS DATA column.",
    )
    parser.add_argument(
        "--output-basis",
        default="IQUV",
        choices=["IQUV", "AABBCRCI"],
        help="Returned/saved polarization basis; IQUV performs the coherency-to-Stokes solve.",
    )
    parser.add_argument(
        "--v-sign",
        type=float,
        default=-1.0,
        choices=[-1.0, 1.0],
        help="Stokes-V sign multiplier (default: -1, so V=-2*CI).",
    )
    parser.add_argument(
        "--storage-values",
        action="store_true",
        help="Do not apply DAT_SCL/DAT_OFFS; diagnostics only.",
    )
    cutoff_group = parser.add_mutually_exclusive_group()
    cutoff_group.add_argument(
        "--noise-cutoff", type=int, default=None, help="Manual cutoff as an absolute subint index."
    )
    cutoff_group.add_argument(
        "--tail",
        type=int,
        default=None,
        help="Trailing subints after the noise injection; cutoff is NSUBINT - tail.",
    )
    parser.add_argument(
        "--drop-last-period",
        action="store_true",
        help="Drop one nominal period from the automatic duration-based cutoff.",
    )
    parser.add_argument(
        "--rfi-method",
        default="fft",
        choices=["fft", "threshold"],
        help="RFI method; fft calls ../cal/DeRFI.py channel_zap_fft directly.",
    )
    parser.add_argument(
        "--mask-combine",
        default="intersection",
        choices=["intersection", "union"],
        help="Combine the FASTcal-compatible ON/OFF masks by intersection (legacy default) or union.",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--save-npz",
        dest="output",
        default=None,
        help="Output NPZ path (default: <input>_noise_fold_<basis>.npz).",
    )
    parser.add_argument(
        "--tail-fig", default=None, help="Cutoff-check PNG (default: <output stem>_tail.png)."
    )
    parser.add_argument(
        "--fullpol-fig", default=None, help="Four-panel PNG (default: <output stem>_4panel.png)."
    )
    parser.add_argument(
        "--intensity-fig", default=None, help="Stokes-I PNG (default: <output stem>_intensity.png)."
    )
    parser.add_argument("--tail-before", type=int, default=12, help="Subints shown before the cutoff.")
    parser.add_argument("--tail-after", type=int, default=24, help="Subints shown after the cutoff.")
    parser.add_argument(
        "--tail-time-bins",
        type=int,
        default=4096,
        help="Maximum displayed time bins in the pre-fold tail PNG.",
    )
    parser.add_argument(
        "--inspect-tail", action="store_true", help="Save only the cutoff/tail PNG; do not fold."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    command_started = time.perf_counter()
    try:
        input_path = Path(args.fits_path)
        output_npz = (
            Path(args.output)
            if args.output is not None
            else input_path.with_name(
                f"{input_path.stem}_noise_fold_{args.output_basis.upper()}.npz"
            )
        )
        if output_npz.suffix.lower() != ".npz":
            output_npz = output_npz.with_suffix(".npz")
        output_stem = output_npz.with_suffix("")
        tail_png = Path(args.tail_fig) if args.tail_fig else output_stem.with_name(output_stem.name + "_tail.png")
        fullpol_png = (
            Path(args.fullpol_fig)
            if args.fullpol_fig
            else output_stem.with_name(output_stem.name + "_4panel.png")
        )
        intensity_png = (
            Path(args.intensity_fig)
            if args.intensity_fig
            else output_stem.with_name(output_stem.name + "_intensity.png")
        )

        cutoff_value = args.noise_cutoff
        if args.tail is not None:
            if args.tail < 0:
                raise ValueError("--tail must be non-negative.")
            _, _, tail_meta = _read_fits_metadata(input_path)
            cutoff_value = int(tail_meta["nsubint"]) - args.tail
            if cutoff_value <= 0:
                raise ValueError(
                    f"--tail={args.tail} leaves no data in a file with {tail_meta['nsubint']} subints."
                )

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        print("Inspecting noise cutoff...", flush=True)
        tail_started = time.perf_counter()
        cutoff_fig, _, cutoff_info = inspect_noise_cutoff(
            input_path,
            duration_noise=args.duration_noise,
            period_noise=args.period_noise,
            noise_cutoff=cutoff_value,
            drop_last_period=args.drop_last_period,
            before=args.tail_before,
            after=args.tail_after,
            max_time_bins=args.tail_time_bins,
            input_basis=args.input_basis,
            v_sign=args.v_sign,
            savefig=tail_png,
        )
        plt.close(cutoff_fig)
        tail_elapsed = time.perf_counter() - tail_started
        cutoff_value = int(cutoff_info["nsub_cutoff"])
        if args.inspect_tail:
            print("Tail inspection complete")
            print(f"Noise cutoff: {cutoff_value}")
            print(f"Figure: {tail_png}")
            print(f"Timing: tail={tail_elapsed:.2f}s, total={time.perf_counter() - command_started:.2f}s")
            return 0

        print(f"Folding {cutoff_value} subints...", flush=True)
        folded, mask, info = fold_fullpol_noise(
            args.fits_path,
            duration_noise=args.duration_noise,
            period_noise=args.period_noise,
            duty_cycle=args.duty_cycle,
            input_basis=args.input_basis,
            output_basis=args.output_basis,
            v_sign=args.v_sign,
            apply_scales=not args.storage_values,
            noise_cutoff=cutoff_value,
            drop_last_period=args.drop_last_period,
            rfi_method=args.rfi_method,
            mask_combine=args.mask_combine,
            save_npz=output_npz,
            savefig=fullpol_png,
        )
        if folded.ndim != 3 or folded.shape[1] != 4:
            raise RuntimeError(f"Unexpected folded shape: {folded.shape}; expected [phase,4,nchan].")
        metadata_reload_started = time.perf_counter()
        with np.load(output_npz, allow_pickle=False) as saved:
            freq_MHz = saved["freq_MHz"].copy()
        metadata_reload_elapsed = time.perf_counter() - metadata_reload_started
        intensity_started = time.perf_counter()
        intensity_fig, _, _ = plot_folded_intensity(
            folded,
            freq_MHz=freq_MHz,
            noise_phase=info["noise_phase"],
            polarization_basis=info["output_pol_basis"],
            savefig=intensity_png,
        )
        plt.close(intensity_fig)
        intensity_elapsed = time.perf_counter() - intensity_started

        print("Noise fold complete")
        print(f"Output: {output_npz}")
        print(f"Shape: {folded.shape} [phase, polarization, frequency]")
        print(f"Basis: {info['input_pol_basis']} -> {info['output_pol_basis']}")
        print(f"Cycles: {info['n_cycles_used']}")
        print(f"Noise phase split: {info['noise_phase']}")
        print(f"Noise cutoff: {cutoff_value}")
        print(f"RFI backend: {info['rfi_backend']}")
        print(
            f"RFI masks: ON={info['mask_on_count']}, OFF={info['mask_off_count']}, "
            f"combined={mask.size}/{folded.shape[2]}"
        )
        print(f"Tail figure: {tail_png}")
        print(f"Four-panel figure: {fullpol_png}")
        print(f"Intensity figure: {intensity_png}")
        timings = info["timing_s"]
        print("Timing (seconds):")
        print(
            "  tail={tail:.2f}, FITS-open={fits:.2f}, fold={fold:.2f}, "
            "IQUV={iquv:.2f}, RFI={rfi:.2f}".format(
                tail=tail_elapsed,
                fits=timings.get("fits_open_and_view", float("nan")),
                fold=timings.get("cycle_accumulation", float("nan")),
                iquv=timings.get("polarization_conversion", float("nan")),
                rfi=timings.get("rfi_mask", float("nan")),
            )
        )
        print(
            "  mask={mask_time:.2f}, 4-panel={panel:.2f}, NPZ={npz:.2f}, "
            "NPZ-metadata={metadata:.2f}, intensity-plot={intensity:.2f}, total={total:.2f}".format(
                mask_time=timings.get("apply_mask", float("nan")),
                panel=timings.get("four_panel_plot", float("nan")),
                npz=timings.get("npz_write", float("nan")),
                metadata=metadata_reload_elapsed,
                intensity=intensity_elapsed,
                total=time.perf_counter() - command_started,
            )
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
