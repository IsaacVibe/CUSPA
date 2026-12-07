#!/usr/bin/env python3
"""Independent FRB polarization calibration and RM measurement.

This module deliberately does not import ``fastpol.py`` or ``pulse_polcal.py``.
It consumes the decoded AABBCRCI slices written by ``SPcut_pol.py`` and can
measure RM either directly from the raw correlation products or after applying
a differential gain/cross-hand phase solution from a folded noise-diode NPZ.

The RM convention is the IAU linear-polarization convention

    P = Q + i U = L exp(2 i chi)
    chi(lambda^2) = chi_0 + RM (lambda^2 - lambda_0^2)

so trial de-rotation multiplies P by
``exp(-2j * RM * (lambda^2 - lambda_0^2))``.

FAST full-polarization production analyses use ``Q_sky = -Q_instrument`` and
``U_sky = +2 Re(C')``.  Stokes V follows the pulsar/PSRCHIVE convention,
opposite to IAU circular polarization: ``V = -2 Im(C') = -2 CI'``.  The
low-level Q/U mapping choices remain available for convention diagnostics,
but the command-line default is therefore ``q_flip``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


C_M_S = 299_792_458.0


@dataclass(frozen=True)
class SliceData:
    correlations: np.ndarray  # [time, AA/BB/CR/CI, frequency]
    freq_MHz: np.ndarray
    time_ms: np.ndarray
    rfi_mask: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class NoiseSolution:
    dAA: np.ndarray
    dBB: np.ndarray
    dCR: np.ndarray
    dCI: np.ndarray
    phase_rad: np.ndarray
    coherence: np.ndarray
    valid: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class RMResult:
    rm_rad_m2: float
    peak_score: float
    rm_grid_rad_m2: np.ndarray
    score: np.ndarray
    lambda0_sq_m2: float
    n_time: int
    n_chan: int
    method: str
    convention: str


def _json_scalar(value: np.ndarray) -> dict:
    return json.loads(str(value))


def load_fullpol_slice(path: str | Path) -> SliceData:
    """Load and validate one decoded SPcut_pol AABBCRCI slice."""
    with np.load(path, allow_pickle=False) as npz:
        required = {"data", "freq_MHz", "time_from_toa_ms"}
        missing = required.difference(npz.files)
        if missing:
            raise ValueError(f"Slice is missing arrays: {sorted(missing)}")
        data = np.asarray(npz["data"], dtype=np.float64)
        freq = np.asarray(npz["freq_MHz"], dtype=np.float64)
        time_ms = np.asarray(npz["time_from_toa_ms"], dtype=np.float64)
        rfi_mask = (
            np.asarray(npz["rfi_mask"], dtype=int)
            if "rfi_mask" in npz
            else np.array([], dtype=int)
        )
        basis = str(npz["polarization_basis"]) if "polarization_basis" in npz else ""
        labels = (
            tuple(str(item) for item in npz["polarization_labels"])
            if "polarization_labels" in npz
            else ()
        )
        metadata = _json_scalar(npz["metadata_json"]) if "metadata_json" in npz else {}

    if data.ndim != 3 or data.shape[1] != 4:
        raise ValueError(f"Expected [time,4,frequency], got {data.shape}")
    if data.shape[0] != time_ms.size or data.shape[2] != freq.size:
        raise ValueError("Slice axes do not match data shape")
    if basis.upper() != "AABBCRCI" or labels != ("AA", "BB", "CR", "CI"):
        raise ValueError(f"Expected decoded AABBCRCI, got basis={basis!r}, labels={labels!r}")
    return SliceData(data, freq, time_ms, rfi_mask, metadata)


def time_ranges_mask(values: np.ndarray, ranges: Sequence[tuple[float, float]]) -> np.ndarray:
    """Return the union of inclusive numeric ranges."""
    mask = np.zeros(values.shape, dtype=bool)
    for lo, hi in ranges:
        if hi < lo:
            raise ValueError(f"Invalid range {lo}:{hi}")
        mask |= (values >= lo) & (values <= hi)
    return mask


def subtract_offpulse(
    correlations: np.ndarray,
    off_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a separate off-pulse mean from every product and channel."""
    if off_mask.shape != (correlations.shape[0],) or not np.any(off_mask):
        raise ValueError("off_mask must select at least one time sample")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmean(correlations[off_mask], axis=0)
    return correlations - baseline[None, :, :], baseline


def _noise_as_correlations(
    folded: np.ndarray,
    basis: str,
    v_sign: float,
) -> np.ndarray:
    """Return noise template in AA,BB,CR,CI order without external helpers."""
    basis = basis.upper()
    if basis == "AABBCRCI":
        return folded
    if basis != "IQUV":
        raise ValueError(f"Unsupported noise polarization basis {basis!r}")
    corr = np.empty_like(folded, dtype=np.float64)
    corr[:, 0, :] = 0.5 * (folded[:, 0, :] + folded[:, 1, :])
    corr[:, 1, :] = 0.5 * (folded[:, 0, :] - folded[:, 1, :])
    corr[:, 2, :] = 0.5 * folded[:, 2, :]
    corr[:, 3, :] = 0.5 * folded[:, 3, :] / float(v_sign)
    return corr


def _match_frequencies(
    science_MHz: np.ndarray,
    noise_MHz: np.ndarray,
) -> np.ndarray:
    """Match science channels to noise channels by value, not array index."""
    if noise_MHz.ndim != 1 or science_MHz.ndim != 1:
        raise ValueError("Frequency axes must be one-dimensional")
    order = np.argsort(noise_MHz)
    sorted_freq = noise_MHz[order]
    insertion = np.searchsorted(sorted_freq, science_MHz)
    insertion = np.clip(insertion, 1, sorted_freq.size - 1)
    left = insertion - 1
    right = insertion
    choose_right = np.abs(sorted_freq[right] - science_MHz) < np.abs(
        sorted_freq[left] - science_MHz
    )
    nearest = np.where(choose_right, right, left)
    indices = order[nearest]
    if science_MHz.size > 1:
        tolerance = 0.25 * float(np.nanmedian(np.abs(np.diff(science_MHz))))
    else:
        tolerance = 1e-6
    mismatch = np.abs(noise_MHz[indices] - science_MHz)
    if np.any(mismatch > max(tolerance, 1e-5)):
        raise ValueError(
            "Science/noise frequency grids do not match; "
            f"maximum nearest-channel difference is {mismatch.max():.6g} MHz"
        )
    return indices


def solve_noise_diode(
    path: str | Path,
    science_freq_MHz: np.ndarray,
    *,
    coherence_min: float = 0.7,
) -> NoiseSolution:
    """Solve differential gains and cross-hand phase from noise ON minus OFF."""
    with np.load(path, allow_pickle=False) as npz:
        folded = np.asarray(npz["folded_noise"], dtype=np.float64)
        freq = np.asarray(npz["freq_MHz"], dtype=np.float64)
        inherited_mask = (
            np.asarray(npz["mask"], dtype=int) if "mask" in npz else np.array([], dtype=int)
        )
        info = _json_scalar(npz["info_json"]) if "info_json" in npz else {}
        basis = str(npz["polarization_basis"]) if "polarization_basis" in npz else str(
            info.get("output_pol_basis", "AABBCRCI")
        )

    if folded.ndim != 3 or folded.shape[1] != 4 or folded.shape[2] != freq.size:
        raise ValueError(f"Expected folded noise [phase,4,frequency], got {folded.shape}")
    phase_split = int(info.get("noise_phase", folded.shape[0] // 2))
    if not 0 < phase_split < folded.shape[0]:
        raise ValueError(f"Invalid noise phase split {phase_split}")
    v_sign = float(info.get("stokes_v_sign", 1.0))
    correlations = _noise_as_correlations(folded, basis, v_sign)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        delta_full = np.nanmean(correlations[:phase_split], axis=0) - np.nanmean(
            correlations[phase_split:], axis=0
        )
    indices = _match_frequencies(science_freq_MHz, freq)
    dAA, dBB, dCR, dCI = (delta_full[index, indices] for index in range(4))
    phase = np.arctan2(dCI, dCR)
    coherence = np.hypot(dCR, dCI) / np.sqrt(np.abs(dAA * dBB))
    inherited = np.isin(indices, inherited_mask)
    valid = (
        ~inherited
        & np.isfinite(dAA)
        & np.isfinite(dBB)
        & np.isfinite(dCR)
        & np.isfinite(dCI)
        & np.isfinite(phase)
        & np.isfinite(coherence)
        & (dAA > 0)
        & (dBB > 0)
        & (coherence >= float(coherence_min))
    )
    metadata = {
        "path": str(path),
        "stored_basis": basis,
        "stored_v_sign": v_sign,
        "noise_phase": phase_split,
        "coherence_min": float(coherence_min),
        "valid_channels": int(np.count_nonzero(valid)),
        "frequency_matching": "nearest value with quarter-channel tolerance",
    }
    return NoiseSolution(dAA, dBB, dCR, dCI, phase, coherence, valid, metadata)


def correlations_to_stokes(
    correlations: np.ndarray,
    *,
    noise: NoiseSolution | None = None,
    calibration: str = "none",
    calibrator_u_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert baseline-subtracted correlations to IQUV.

    ``none`` uses the raw products, ``gain`` corrects only differential gains,
    and ``full`` additionally removes the noise-diode cross-hand phase.
    """
    if correlations.ndim != 3 or correlations.shape[1] != 4:
        raise ValueError(f"Expected [time,4,frequency], got {correlations.shape}")
    if calibration not in {"none", "gain", "full"}:
        raise ValueError("calibration must be none, gain, or full")
    if float(calibrator_u_sign) not in {-1.0, 1.0}:
        raise ValueError("calibrator_u_sign must be +1 or -1")
    if calibration != "full" and float(calibrator_u_sign) != 1.0:
        raise ValueError("calibrator_u_sign is meaningful only for full calibration")
    aa, bb, cr, ci = (correlations[:, index, :] for index in range(4))
    valid = np.all(np.isfinite(correlations), axis=(0, 1))

    if calibration != "none":
        if noise is None:
            raise ValueError(f"calibration={calibration!r} requires a noise solution")
        aa = aa / noise.dAA[None, :]
        bb = bb / noise.dBB[None, :]
        cross = (cr + 1j * ci) / np.sqrt(noise.dAA * noise.dBB)[None, :]
        if calibration == "full":
            cross *= np.exp(-1j * noise.phase_rad)[None, :]
            # A linearly polarized injected CAL is constrained to either +U
            # or -U.  Folded CAL data determine its measured phase but cannot
            # determine this absolute sign without trustworthy metadata or an
            # external polarized reference source.
            cross *= float(calibrator_u_sign)
        cr = np.real(cross)
        ci = np.imag(cross)
        valid &= noise.valid

    stokes = np.empty_like(correlations, dtype=np.float64)
    stokes[:, 0, :] = aa + bb
    stokes[:, 1, :] = aa - bb
    stokes[:, 2, :] = 2.0 * cr
    # Pulsar/PSRCHIVE Stokes-V convention (opposite to the IAU V convention).
    stokes[:, 3, :] = -2.0 * ci
    stokes[:, :, ~valid] = np.nan
    return stokes, valid


def apply_linear_mapping(stokes: np.ndarray, mapping: str) -> np.ndarray:
    """Apply an explicit instrument-to-sky Q/U diagnostic mapping."""
    result = np.array(stokes, copy=True)
    if mapping == "native":
        return result
    if mapping == "conjugate":
        result[:, 2, :] *= -1.0
    elif mapping == "q_flip":
        result[:, 1, :] *= -1.0
    elif mapping == "negate_qu":
        result[:, 1:3, :] *= -1.0
    else:
        raise ValueError("mapping must be native, conjugate, q_flip, or negate_qu")
    return result


def derotate_linear_polarization(
    stokes: np.ndarray,
    freq_MHz: np.ndarray,
    rm_rad_m2: float,
    *,
    lambda0_sq_m2: float | None = None,
) -> np.ndarray:
    """Return a copy with Q/U de-rotated using the IAU RM convention.

    I and V are unchanged.  Keeping the reference wavelength explicit avoids
    large absolute phases while leaving all polarization amplitudes invariant.
    """
    if stokes.ndim != 3 or stokes.shape[1] != 4:
        raise ValueError(f"Expected [time,4,frequency], got {stokes.shape}")
    freq = np.asarray(freq_MHz, dtype=float)
    if freq.shape != (stokes.shape[2],):
        raise ValueError("freq_MHz does not match the Stokes frequency axis")
    lambda_sq = (C_M_S / (freq * 1e6)) ** 2
    finite = np.isfinite(lambda_sq)
    if lambda0_sq_m2 is None:
        lambda0_sq_m2 = float(np.mean(lambda_sq[finite]))
    phasor = np.exp(-2j * float(rm_rad_m2) * (lambda_sq - lambda0_sq_m2))
    result = np.array(stokes, copy=True, dtype=np.float64)
    linear = (stokes[:, 1, :] + 1j * stokes[:, 2, :]) * phasor[None, :]
    result[:, 1, :] = np.real(linear)
    result[:, 2, :] = np.imag(linear)
    return result


def _rm_scores(
    polarization: np.ndarray,
    lambda_sq_m2: np.ndarray,
    rm_grid: np.ndarray,
    *,
    method: str,
    chunk_size: int = 128,
) -> tuple[np.ndarray, float]:
    finite = np.all(np.isfinite(polarization), axis=0)
    finite &= np.isfinite(lambda_sq_m2)
    p = polarization[:, finite]
    lam2 = lambda_sq_m2[finite]
    if p.shape[1] < 2:
        raise ValueError("Fewer than two valid frequency channels remain")
    lambda0 = float(np.mean(lam2))
    delta_lam2 = lam2 - lambda0
    scores = np.empty(rm_grid.size, dtype=np.float64)
    if method == "integrated":
        p_by_channel = np.sum(p, axis=0)
    elif method != "time_resolved":
        raise ValueError("method must be time_resolved or integrated")

    for start in range(0, rm_grid.size, chunk_size):
        stop = min(start + chunk_size, rm_grid.size)
        phasor = np.exp(-2j * rm_grid[start:stop, None] * delta_lam2[None, :])
        if method == "time_resolved":
            coherent_time = np.einsum("rc,tc->rt", phasor, p, optimize=True)
            scores[start:stop] = np.sum(np.abs(coherent_time), axis=1)
        else:
            scores[start:stop] = np.abs(phasor @ p_by_channel)
    return scores, lambda0


def measure_rm(
    stokes: np.ndarray,
    freq_MHz: np.ndarray,
    on_mask: np.ndarray,
    *,
    rm_min: float,
    rm_max: float,
    rm_step: float = 1.0,
    method: str = "time_resolved",
) -> RMResult:
    """Measure RM with an IAU-signed de-rotation kernel and local refinement."""
    if rm_max <= rm_min or rm_step <= 0:
        raise ValueError("Invalid RM search interval or step")
    if on_mask.shape != (stokes.shape[0],) or not np.any(on_mask):
        raise ValueError("on_mask must select at least one time sample")
    p = stokes[on_mask, 1, :] + 1j * stokes[on_mask, 2, :]
    lambda_sq = (C_M_S / (freq_MHz * 1e6)) ** 2
    rm_grid = np.arange(rm_min, rm_max + 0.5 * rm_step, rm_step, dtype=np.float64)
    scores, lambda0 = _rm_scores(p, lambda_sq, rm_grid, method=method)
    peak_index = int(np.nanargmax(scores))
    left = rm_grid[max(0, peak_index - 1)]
    right = rm_grid[min(rm_grid.size - 1, peak_index + 1)]

    if right > left and 0 < peak_index < rm_grid.size - 1:
        def objective(value: float) -> float:
            local, _ = _rm_scores(
                p, lambda_sq, np.asarray([value], dtype=float), method=method
            )
            return -float(local[0])

        refined = minimize_scalar(objective, bounds=(left, right), method="bounded")
        rm_best = float(refined.x)
        peak_score = float(-refined.fun)
    else:
        rm_best = float(rm_grid[peak_index])
        peak_score = float(scores[peak_index])
    n_chan = int(np.count_nonzero(np.all(np.isfinite(p), axis=0)))
    return RMResult(
        rm_best,
        peak_score,
        rm_grid,
        scores,
        lambda0,
        int(np.count_nonzero(on_mask)),
        n_chan,
        method,
        "IAU: P=Q+iU; P_derot=P*exp[-2i RM (lambda^2-lambda0^2)]",
    )


def analyse_slice(
    slice_path: str | Path,
    *,
    on_ranges_ms: Sequence[tuple[float, float]],
    off_ranges_ms: Sequence[tuple[float, float]],
    band_MHz: tuple[float, float],
    rm_range: tuple[float, float],
    rm_step: float,
    calibration: str,
    calibrator_u_sign: float,
    mapping: str,
    noise_path: str | Path | None,
    method: str,
    coherence_min: float,
) -> dict:
    """Run one reproducible slice analysis and return JSON-serializable results."""
    sliced = load_fullpol_slice(slice_path)
    on_mask = time_ranges_mask(sliced.time_ms, on_ranges_ms)
    off_mask = time_ranges_mask(sliced.time_ms, off_ranges_ms)
    if np.any(on_mask & off_mask):
        raise ValueError("On-pulse and off-pulse windows overlap")
    # The decoded slices can be several hundred MB at native resolution.  RM
    # fitting only needs the selected on-pulse samples, so estimate the
    # channel-by-channel baseline from the off-pulse samples and materialize a
    # baseline-subtracted copy of the on-pulse region only.  This is
    # algebraically identical to centering the complete slice first.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmean(sliced.correlations[off_mask], axis=0)
    centered_on = sliced.correlations[on_mask] - baseline[None, :, :]
    noise = None
    if calibration != "none":
        if noise_path is None:
            raise ValueError("A noise NPZ is required for gain/full calibration")
        noise = solve_noise_diode(
            noise_path, sliced.freq_MHz, coherence_min=coherence_min
        )
    stokes, valid = correlations_to_stokes(
        centered_on,
        noise=noise,
        calibration=calibration,
        calibrator_u_sign=calibrator_u_sign,
    )
    stokes = apply_linear_mapping(stokes, mapping)
    lo, hi = sorted(band_MHz)
    in_band = (sliced.freq_MHz >= lo) & (sliced.freq_MHz <= hi)
    stokes[:, :, ~in_band] = np.nan
    result = measure_rm(
        stokes,
        sliced.freq_MHz,
        np.ones(stokes.shape[0], dtype=bool),
        rm_min=rm_range[0],
        rm_max=rm_range[1],
        rm_step=rm_step,
        method=method,
    )
    return {
        "slice": str(slice_path),
        "noise": None if noise_path is None else str(noise_path),
        "on_ranges_ms": [list(item) for item in on_ranges_ms],
        "off_ranges_ms": [list(item) for item in off_ranges_ms],
        "band_MHz": [lo, hi],
        "calibration": calibration,
        "calibrator_u_sign": float(calibrator_u_sign),
        "linear_mapping": mapping,
        "stokes_v_convention": "pulsar/PSRCHIVE: V=-2CI'",
        "rm_rad_m2": result.rm_rad_m2,
        "peak_score": result.peak_score,
        "rm_method": result.method,
        "rm_convention": result.convention,
        "lambda0_sq_m2": result.lambda0_sq_m2,
        "on_time_samples": result.n_time,
        "used_channels": result.n_chan,
        "finite_channels_before_band_selection": int(np.count_nonzero(valid)),
        "off_time_samples": int(np.count_nonzero(off_mask)),
        "off_baseline_median_AABBCRCI": [
            float(np.nanmedian(baseline[index])) for index in range(4)
        ],
        "noise_solution": None if noise is None else noise.metadata,
    }


def _parse_range(text: str) -> tuple[float, float]:
    parts = text.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Ranges must be LO:HI")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Ranges must be numeric LO:HI") from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slice", help="SPcut_pol AABBCRCI NPZ")
    parser.add_argument("--on-ms", type=_parse_range, action="append", required=True)
    parser.add_argument("--off-ms", type=_parse_range, action="append", required=True)
    parser.add_argument("--band-mhz", type=_parse_range, default=(1000.0, 1500.0))
    parser.add_argument("--rm", type=_parse_range, default=(-2000.0, 2000.0))
    parser.add_argument("--rm-step", type=float, default=1.0)
    parser.add_argument("--calibration", choices=("none", "gain", "full"), default="none")
    parser.add_argument(
        "--calibrator-u-sign",
        type=float,
        choices=(-1.0, 1.0),
        default=1.0,
        help="Assumed intrinsic sign of the linear noise diode after phase calibration",
    )
    parser.add_argument("--noise", help="Folded noise-diode NPZ")
    parser.add_argument(
        "--mapping",
        choices=("native", "conjugate", "q_flip", "negate_qu"),
        default="q_flip",
        help="Instrument-to-sky mapping; production FAST convention is q_flip",
    )
    parser.add_argument(
        "--method", choices=("time_resolved", "integrated"), default="time_resolved"
    )
    parser.add_argument("--coherence-min", type=float, default=0.7)
    parser.add_argument("--output", help="Optional JSON output path")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = analyse_slice(
        args.slice,
        on_ranges_ms=args.on_ms,
        off_ranges_ms=args.off_ms,
        band_MHz=args.band_mhz,
        rm_range=args.rm,
        rm_step=args.rm_step,
        calibration=args.calibration,
        calibrator_u_sign=args.calibrator_u_sign,
        mapping=args.mapping,
        noise_path=args.noise,
        method=args.method,
        coherence_min=args.coherence_min,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
