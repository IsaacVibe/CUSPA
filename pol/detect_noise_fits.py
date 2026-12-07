#!/usr/bin/env python3
"""Discover broadband square-wave CAL injection in dated FAST FITS folders.

Examples:
  python3 detect_noise_fits.py /data/source
  python3 detect_noise_fits.py /data/source --date 20260107
  python3 detect_noise_fits.py /data/source --period-min 0.01 --period-max 2

Final periods and ON boundaries are integers in the ORIGINAL sampling grid.
This program writes a calibration inventory and diagnostic PNGs, not folded
NPZs.  A broadband periodic interferer indistinguishable from injected CAL
still requires external confirmation; the catalogue records signal evidence.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable, Sequence
import warnings

import numpy as np
from astropy.io import fits
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks, periodogram
from scipy.fft import next_fast_len

from view_noise_fits import (
    _decode_intensity_row, _factor, _frequency_grid, _intensity_products,
    _time_segments,
)


@dataclass(frozen=True)
class DetectionConfig:
    period_min_s: float = 0.01
    period_max_s: float = 2.0
    tdownsamp: int = 32
    fdownsamp: int = 32
    minimum_cycles: int = 8
    minimum_snr: float = 8.0
    minimum_subband_snr: float = 5.0
    minimum_subbands: int = 3
    minimum_delta_bic: float = 10.0
    max_phase_drift_cycles: float = 0.02
    duty_min: float = 0.1
    duty_max: float = 0.9
    bootstrap_trials: int = 200
    random_seed: int = 20261027

    def __post_init__(self):
        if not 0 < self.period_min_s < self.period_max_s or not np.isfinite(self.period_max_s):
            raise ValueError("Require 0 < period_min_s < period_max_s")
        _factor(self.tdownsamp, "tdownsamp")
        _factor(self.fdownsamp, "fdownsamp")
        if self.minimum_cycles < 3 or not 1 <= self.minimum_subbands <= 4:
            raise ValueError("Need at least three cycles and one to four subbands")
        if not 0 < self.duty_min < self.duty_max < 1:
            raise ValueError("Invalid duty-cycle interval")
        thresholds = (self.minimum_snr, self.minimum_subband_snr, self.minimum_delta_bic,
                      self.max_phase_drift_cycles)
        if any(not np.isfinite(value) or value <= 0 for value in thresholds) or self.bootstrap_trials < 2:
            raise ValueError("Detection thresholds must be positive; bootstrap_trials >= 2")
        for value in (self.minimum_cycles, self.minimum_subbands, self.bootstrap_trials):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError("Cycle, subband, and bootstrap counts must be integers")


@dataclass
class ProfileData:
    profiles: np.ndarray  # native samples × [full band, four subbands]
    segments: list[tuple[int, int, float]]  # storage indices [start,stop), start time (s)
    metadata: dict[str, Any]


def _start_mjd(primary, first_offset: float) -> float:
    if "STT_IMJD" not in primary or "STT_SMJD" not in primary:
        return np.nan
    return float(primary["STT_IMJD"]) + (
        float(primary["STT_SMJD"]) + float(primary.get("STT_OFFS", 0)) + first_offset
    ) / 86400


def read_noise_profiles(
    fits_path: str | Path, *, config: DetectionConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ProfileData:
    """Stream the whole file into five compact native-resolution profiles.

    Frequency block means followed by a median suppress narrowband RFI.
    No temporal averaging is applied until the coarse period search.
    """
    config = config or DetectionConfig()
    path = Path(fits_path).expanduser().resolve()
    with fits.open(path, memmap=True) as hdul:
        subint = hdul["SUBINT"] if "SUBINT" in hdul else hdul[1]
        table, h, primary = subint.data, subint.header, hdul[0].header
        if table is None or not len(table) or "DATA" not in table.names:
            raise ValueError("Need a nonempty SUBINT table with DATA")
        ns, npol = int(h["NSBLK"]), int(h["NPOL"])
        nc = int(h.get("NCHAN", primary.get("OBSNCHAN", 0)))
        dt = float(h["TBIN"])
        if min(ns, npol, nc) <= 0 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid FITS dimensions or TBIN")
        if int(h.get("NBITS", 8)) not in {8, 16, 32, 64}:
            raise ValueError("Packed samples must be unpacked before detection")
        selected, _, basis = _intensity_products(h, npol)
        freq, order, _, width = _frequency_grid(table, primary, h, nc)
        time_segments, first_offset = _time_segments(table, ns, dt)
        # Keep at least 32 coarse frequency bins where the input permits it.
        fd = min(config.fdownsamp, max(1, nc // 32))
        frequency_starts = np.arange(0, nc, fd)
        bands = np.array_split(np.arange(frequency_starts.size), 4)
        if len(table) * ns * 5 * 4 > 512 * 1024**2:
            raise ValueError("Native five-profile buffers exceed 512 MiB; split this unusually long FITS")
        profiles = np.empty((len(table) * ns, 5), dtype=np.float32)
        scale_present = {"DAT_SCL", "DAT_OFFS"}.issubset(table.names)
        if not scale_present:
            warnings.warn("Missing scaling column(s): identity scale/zero offset used where absent", RuntimeWarning)
        for row in range(len(table)):
            if "DAT_FREQ" in table.names and not np.allclose(
                np.asarray(table["DAT_FREQ"][row]).reshape(-1), freq,
                rtol=0, atol=max(width * .01, 1e-6),
            ):
                raise ValueError(f"Frequency grid changes in SUBINT {row}")
            intensity, valid = _decode_intensity_row(
                table, row, nsblk=ns, npol=npol, nchan=nc, selected=selected, order=order,
            )
            intensity[~valid] = 0
            sums = np.add.reduceat(intensity, frequency_starts, axis=1)
            counts = np.add.reduceat(valid.astype(np.int32), frequency_starts, axis=1)
            np.divide(sums, counts, out=sums, where=counts > 0)
            sums[counts == 0] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                block = profiles[row * ns:(row + 1) * ns]
                block[:, 0] = np.nanmedian(sums, axis=1)
                for j, channels in enumerate(bands):
                    block[:, j + 1] = np.nanmedian(sums[:, channels], axis=1) if channels.size else np.nan
            if progress is not None and (row == len(table) - 1 or row % max(1, len(table) // 20) == 0):
                progress(row + 1, len(table))
        metadata = {
            "fits_path": str(path), "tsamp_s": dt, "nsubint": len(table), "nsblk": ns,
            "nchan": nc, "npol": npol, "pol_type": basis,
            "fullpol_available": npol == 4 and basis in {"AABBCRCI", "IQUV"},
            "scale_columns_present": scale_present, "frequency_downsample": fd,
            "freq_low_MHz": float(np.min(freq)), "freq_high_MHz": float(np.max(freq)),
            "first_sample_mjd": _start_mjd(primary, first_offset),
            "observation_mjd": _start_mjd(primary, 0),
            "beam": str(primary.get("IBEAM", primary.get("BEAM_ID", ""))),
            "source": str(primary.get("SRC_NAME", "")),
            "time_gap_count": len(time_segments) - 1,
        }
    return ProfileData(profiles, [(a * ns, b * ns, t) for a, b, t in time_segments], metadata)


def _mad(values):
    values = np.asarray(values)
    return float(1.4826 * np.nanmedian(np.abs(values - np.nanmedian(values))))


def _block_profiles(profiles, td):
    starts = np.arange(0, len(profiles), td)
    counts = np.add.reduceat(np.isfinite(profiles).astype(int), starts, axis=0)
    sums = np.add.reduceat(np.nan_to_num(profiles, nan=0), starts, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sums / counts
    sizes = np.minimum(td, len(profiles) - starts)
    return starts + (sizes - 1) / 2, mean


def _square_fit(n, y, period, config):
    """Circular box fit: one positive high plateau and one low plateau."""
    nb = 64
    phase = np.floor(np.remainder(n, period) / period * nb).astype(int) % nb
    sums = np.bincount(phase, weights=y, minlength=nb)
    counts = np.bincount(phase, minlength=nb)
    prefix = np.r_[0., np.cumsum(np.tile(sums, 2))]
    cprefix = np.r_[0., np.cumsum(np.tile(counts, 2))]
    left = np.arange(nb)[:, None]
    lengths = np.arange(max(1, int(np.ceil(config.duty_min * nb))),
                        min(nb - 1, int(np.floor(config.duty_max * nb))) + 1)[None, :]
    on_sum = prefix[left + lengths] - prefix[left]
    on_count = cprefix[left + lengths] - cprefix[left]
    off_count = len(y) - on_count
    with np.errstate(divide="ignore", invalid="ignore"):
        difference = on_sum / on_count - (np.sum(y) - on_sum) / off_count
        score = difference**2 * on_count * off_count / len(y)
    score[(difference <= 0) | (on_count < 3) | (off_count < 3) | ~np.isfinite(score)] = 0
    a, b = np.unravel_index(np.argmax(score), score.shape)
    total = float(np.sum((y - np.mean(y))**2))
    return {"period": float(period), "phase": float(a / nb * period),
            "duty": float(lengths[0, b] / nb), "score": float(score[a, b]),
            "power": float(score[a, b] / total) if total > 0 else 0.}


def _search_seeds(profiles, dt, config):
    td = min(config.tdownsamp, max(1, int(config.period_min_s / (16 * dt))))
    n, coarse = _block_profiles(profiles, td)
    y = coarse[:, 0]
    if len(y) < 32 or np.mean(np.isfinite(y)) < .95:
        return [], td
    y = np.interp(n, n[np.isfinite(y)], y[np.isfinite(y)])
    window = max(32, int(math.ceil(8 * config.period_max_s / (dt * td))))
    if len(y) <= window:
        windows = [(0, len(y))]
    else:
        starts = list(range(0, len(y) - window + 1, window // 2)) + [len(y) - window]
        windows = [(0, len(y))] + [(start, start + window) for start in sorted(set(starts))]
    seeds = []
    for left, right in windows:
        xx, yy = n[left:right], y[left:right].copy()
        if not np.isfinite(np.std(yy)) or np.std(yy) == 0:
            continue
        spread = _mad(yy)
        if spread > 0:
            yy = np.clip(yy, np.median(yy) - 8 * spread, np.median(yy) + 8 * spread)
        xx_normalized = (xx - xx.mean()) / max(np.ptp(xx), 1)
        trend = np.column_stack((np.ones(len(xx)), xx_normalized))
        yy -= trend @ np.linalg.lstsq(trend, yy, rcond=None)[0]
        ff, pp = periodogram(yy, fs=1 / (dt * td), detrend=False,
                             nfft=next_fast_len(len(yy) * 8))
        span_s = (xx[-1] - xx[0] + td) * dt
        effective_max = min(config.period_max_s, span_s / 3)
        use = (ff >= 1 / effective_max) & (ff <= 1 / config.period_min_s)
        frequency, power = ff[use], pp[use]
        if power.size < 3:
            continue
        peaks = np.unique(np.r_[find_peaks(power)[0], np.argmax(power)])
        floor = max(float(np.median(power)), np.finfo(float).tiny)
        peaks = [j for j in sorted(peaks, key=lambda j: power[j], reverse=True)[:8]
                 if power[j] / floor >= 8]
        periods = []
        for j in peaks:
            for multiplier in (1., .5, 2., 3., 1 / 3):
                p = multiplier / frequency[j]
                if not config.period_min_s <= p <= effective_max:
                    continue
                if not any(abs(p - old) < .2 * p**2 / span_s for old in periods):
                    periods.append(p)
        fits0 = [_square_fit(xx, yy, p / dt, config) for p in periods]
        fits0.sort(key=lambda fit: fit["score"], reverse=True)
        refined = []
        for guess in fits0[:3]:
            p = guess["period"]
            width = 1.2 * p**2 / max(np.ptp(xx), 1)
            lo = max(config.period_min_s / dt, p - width)
            hi = min(effective_max / dt, p + width)
            grid = np.linspace(lo, hi, 25)
            fits1 = [_square_fit(xx, yy, trial, config) for trial in grid]
            peak = int(np.argmax([fit["score"] for fit in fits1]))
            best = fits1[peak]
            if 0 < peak < len(grid) - 1:
                local = minimize_scalar(lambda trial: -_square_fit(xx, yy, trial, config)["score"],
                                        bounds=(grid[peak - 1], grid[peak + 1]), method="bounded")
                fit = _square_fit(xx, yy, local.x, config)
                if fit["score"] > best["score"]:
                    best = fit
            refined.append(best)
        if refined:
            best = max(refined, key=lambda fit: fit["score"])
            if best["power"] >= .01:
                seeds.append({**best, "search_left": float(xx[0]), "search_right": float(xx[-1])})
    # The same injection is normally found in several overlapping windows.
    unique = []
    for seed in sorted(seeds, key=lambda fit: fit["power"], reverse=True):
        if not any(abs(seed["period"] / old["period"] - 1) < .005
                   and abs(((seed["phase"] - old["phase"] + seed["period"] / 2)
                            % seed["period"]) - seed["period"] / 2) < .1 * seed["period"]
                   for old in unique):
            unique.append(seed)
    return unique[:12], td


def _cycle_runs(profile, seed):
    """Find consecutive cycles with a positive, significant ON/OFF step."""
    period, phase, duty = seed["period"], seed["phase"], seed["duty"]
    first = int(np.ceil(-phase / period))
    last = int(np.floor((len(profile) - phase) / period))
    cycles = np.arange(first, last)
    active = np.zeros(len(cycles), dtype=bool)
    for j, k in enumerate(cycles):
        a, b = int(np.ceil(phase + k * period)), int(np.floor(phase + (k + 1) * period))
        split = int(round(phase + (k + duty) * period))
        guard = max(1, int(.03 * period))
        on = profile[a + guard:split - guard]
        off = profile[split + guard:b - guard]
        on, off = on[np.isfinite(on)], off[np.isfinite(off)]
        if min(len(on), len(off)) < 3:
            continue
        delta = np.median(on) - np.median(off)
        noise = _mad(np.r_[on - np.median(on), off - np.median(off)])
        error = max(noise, np.finfo(float).eps) * np.sqrt(1 / len(on) + 1 / len(off))
        active[j] = delta > 3 * error
    if len(active) > 2:
        active[1:-1] |= active[:-2] & active[2:]
    runs = []
    positions = np.flatnonzero(active)
    if positions.size:
        for group in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1):
            if group.size >= 3:
                runs.append(cycles[group])
    return runs


def _edge_positions(profile, predicted, period, sign):
    """Locate native-resolution steps using differences of short local means."""
    finite = np.isfinite(profile)
    cumulative = np.r_[0., np.cumsum(np.where(finite, profile, 0))]
    counts = np.r_[0, np.cumsum(finite)]
    width = max(1, int(round(.005 * period)))
    output, keep = [], []
    for i, centre in enumerate(predicted):
        a = max(width, int(np.floor(centre - .12 * period)))
        b = min(len(profile) - width, int(np.ceil(centre + .12 * period)))
        if b <= a:
            continue
        x = np.arange(a, b + 1)
        nl, nr = counts[x] - counts[x - width], counts[x + width] - counts[x]
        with np.errstate(divide="ignore", invalid="ignore"):
            step = (cumulative[x + width] - cumulative[x]) / nr - (cumulative[x] - cumulative[x - width]) / nl
        step[(nl < width) | (nr < width) | ~np.isfinite(step)] = np.nan
        if not np.any(np.isfinite(step)):
            continue
        output.append(int(x[np.nanargmax(sign * step)]))
        keep.append(i)
    return np.asarray(output), np.asarray(keep, dtype=int)


def _refine_edges(profile, seed, cycles, dt, config):
    rising, keep = _edge_positions(profile, seed["phase"] + cycles * seed["period"], seed["period"], 1)
    k = cycles[keep].astype(float)
    if len(k) < 3:
        return None
    good = np.ones(len(k), dtype=bool)
    for _ in range(4):
        slope, intercept = np.polyfit(k[good], rising[good], 1)
        residual = rising - (slope * k + intercept)
        new = np.abs(residual - np.median(residual[good])) <= max(2., 4 * _mad(residual[good]))
        if new.sum() < 3 or np.array_equal(good, new):
            break
        good = new
    k, rising = k[good], rising[good]
    slope, intercept = np.polyfit(k, rising, 1)
    period = int(round(slope))
    if period < 2 or not config.period_min_s <= period * dt <= config.period_max_s:
        return None
    phase = int(round(np.median(rising - period * k))) % period
    falling, fall_keep = _edge_positions(profile, rising + seed["duty"] * slope, slope, -1)
    on_length = int(round(np.median(falling - rising[fall_keep]))) if len(falling) else int(round(seed["duty"] * period))
    on_length = min(period - 1, max(1, on_length))
    residual = rising - (slope * k + intercept)
    rng = np.random.default_rng(config.random_seed)
    slopes = []
    for _ in range(config.bootstrap_trials):
        draw = rng.integers(0, len(k), len(k))
        if np.ptp(k[draw]) > 0:
            slopes.append(np.polyfit(k[draw], rising[draw], 1)[0])
    quantization_floor = 1 / np.sqrt(12 * np.sum((k - np.mean(k))**2))
    error = max(float(np.std(slopes, ddof=1)) if len(slopes) > 1 else 0., quantization_floor)
    drift = abs(slope - period) * np.ptp(k) / period
    phase_residual = ((rising - phase + period / 2) % period) - period / 2
    half = max(1, len(phase_residual) // 2)
    drift = max(drift, abs(np.median(phase_residual[:half]) - np.median(phase_residual[-half:])) / period)
    return {
        "period_samples": period, "period_s": period * dt,
        "period_fit_s": slope * dt, "period_fit_error_s": error * dt,
        "on_samples": on_length, "on_epoch_sample": phase,
        "duty_cycle": on_length / period, "phase_drift_cycles": float(drift),
        "edge_rms_samples": float(np.sqrt(np.mean(residual**2))),
        "edge_count": len(k),
    }


def _model_statistics(n, values, period, epoch, on_length):
    finite = np.isfinite(values)
    n, values = n[finite], np.asarray(values)[finite]
    if len(values) < 12:
        return None
    x = (n - np.mean(n)) / max(np.ptp(n), 1)
    state = ((n - epoch) % period < on_length).astype(float)
    if min(state.sum(), len(state) - state.sum()) < 3:
        return None
    trend = np.column_stack((np.ones(len(n)), x))
    square = np.column_stack((trend, state))
    sine = np.column_stack((trend, np.sin(2 * np.pi * n / period), np.cos(2 * np.pi * n / period)))
    fit = np.linalg.lstsq(square, values, rcond=None)[0]
    rss_square = float(np.sum((values - square @ fit)**2))
    rss_trend = float(np.sum((values - trend @ np.linalg.lstsq(trend, values, rcond=None)[0])**2))
    rss_sine = float(np.sum((values - sine @ np.linalg.lstsq(sine, values, rcond=None)[0])**2))
    floor = max(rss_trend * 1e-12, np.finfo(float).tiny)
    # Count searched period/phase/duty as fitted parameters in the BIC penalty.
    bic_square = len(n) * np.log(max(rss_square, floor) / len(n)) + 6 * np.log(len(n))
    bic_trend = len(n) * np.log(max(rss_trend, floor) / len(n)) + 2 * np.log(len(n))
    bic_sine = len(n) * np.log(max(rss_sine, floor) / len(n)) + 5 * np.log(len(n))
    covariance = np.linalg.pinv(square.T @ square) * max(rss_square, floor) / (len(n) - 3)
    snr = float(fit[2] / np.sqrt(covariance[2, 2])) if covariance[2, 2] > 0 else 0.
    return {"step_snr": snr, "delta_bic_trend": float(bic_trend - bic_square),
            "delta_bic_sine": float(bic_sine - bic_square),
            "square_explained_fraction": 1 - rss_square / max(rss_trend, floor)}


def detect_profiles(profiles: np.ndarray, tsamp_s: float, *, config: DetectionConfig | None = None):
    """Detect within ONE continuous run; sample indices are local to this run.

    Input columns are full band followed by four disjoint frequency subbands.
    Returns candidate/detected intervals; an empty list means no such evidence.
    """
    config = config or DetectionConfig()
    profiles = np.asarray(profiles)
    if profiles.ndim != 2 or profiles.shape[1] != 5:
        raise ValueError("profiles must have shape [native time, 5]")
    if not np.isfinite(tsamp_s) or tsamp_s <= 0:
        raise ValueError("tsamp_s must be finite and positive")
    seeds, td = _search_seeds(profiles, tsamp_s, config)
    results = []
    for seed in seeds:
        for cycles in _cycle_runs(profiles[:, 0], seed):
            refined = _refine_edges(profiles[:, 0], seed, cycles, tsamp_s, config)
            if refined is None:
                continue
            period, epoch = refined["period_samples"], refined["on_epoch_sample"]
            approximate_start = seed["phase"] + cycles[0] * seed["period"]
            approximate_stop = seed["phase"] + (cycles[-1] + 1) * seed["period"]
            first = max(0, int(np.ceil((approximate_start - epoch) / period - .15)))
            # Epoch is in [0,period); k can only be >=0 for complete cycles.
            start = epoch + first * period
            stop = min(len(profiles), epoch + int(np.floor((approximate_stop - epoch) / period + .15)) * period)
            stop = start + ((stop - start) // period) * period
            if stop - start < 3 * period:
                continue
            n = np.arange(start, stop)
            metrics = _model_statistics(n, profiles[start:stop, 0], period, epoch, refined["on_samples"])
            if metrics is None or metrics["step_snr"] < config.minimum_snr or metrics["delta_bic_trend"] < config.minimum_delta_bic:
                continue
            # A sinusoid clearly preferred over a box is interference evidence,
            # not a tentative CAL detection.
            if metrics["delta_bic_sine"] < 0:
                continue
            subbands = [_model_statistics(n, profiles[start:stop, b], period, epoch, refined["on_samples"])
                        for b in range(1, 5)]
            band_snrs = [m["step_snr"] if m is not None else np.nan for m in subbands]
            supported = sum(np.isfinite(snr) and snr >= config.minimum_subband_snr for snr in band_snrs)
            reasons = []
            if (stop - start) // period < config.minimum_cycles:
                reasons.append("TOO_FEW_CYCLES")
            if supported < config.minimum_subbands:
                reasons.append("SUBBAND_INCONSISTENCY")
            if metrics["delta_bic_sine"] < config.minimum_delta_bic:
                reasons.append("SQUARE_SINE_AMBIGUITY")
            if refined["phase_drift_cycles"] > config.max_phase_drift_cycles:
                reasons.append("INTEGER_PERIOD_PHASE_DRIFT")
            if refined["edge_rms_samples"] / period > config.max_phase_drift_cycles:
                reasons.append("EDGE_PHASE_SCATTER")
            if not config.duty_min <= refined["duty_cycle"] <= config.duty_max:
                reasons.append("DUTY_OUTSIDE_RANGE")
            record = {
                **refined, **metrics, "status": "CANDIDATE" if reasons else "DETECTED",
                "reason": ";".join(reasons), "start_sample": start, "stop_sample": stop,
                "n_cycles": (stop - start) // period, "subbands_supported": supported,
                "detection_tdownsamp": td,
                **{f"subband_snr_{i + 1}": value for i, value in enumerate(band_snrs)},
            }
            results.append(record)
    # Suppress repeated overlapping-window solutions and harmonic aliases by
    # retaining the box that best explains the data in an overlapping interval.
    selected = []
    for row in sorted(results, key=lambda r: (r["square_explained_fraction"], r["n_cycles"]), reverse=True):
        overlapping = []
        for old in selected:
            overlap = max(0, min(row["stop_sample"], old["stop_sample"]) - max(row["start_sample"], old["start_sample"]))
            if overlap > .5 * min(row["stop_sample"] - row["start_sample"], old["stop_sample"] - old["start_sample"]):
                overlapping.append(old)
        if overlapping:
            old = overlapping[0]
            ratio = row["period_samples"] / old["period_samples"]
            harmonic = abs(ratio - round(ratio)) < .02 or abs(1 / ratio - round(1 / ratio)) < .02
            if not harmonic and row["square_explained_fraction"] >= .95 * old["square_explained_fraction"]:
                old["status"] = row["status"] = "CANDIDATE"
                old["reason"] += ";PERIOD_AMBIGUITY"
                row["reason"] += ";PERIOD_AMBIGUITY"
                selected.append(row)
            continue
        selected.append(row)
    return sorted(selected, key=lambda r: (r["start_sample"], r["period_samples"]))


@dataclass
class NoiseFileResult:
    rows: list[dict[str, Any]]
    data: ProfileData


def _runs(mask):
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    return [(int(group[0]), int(group[-1]) + 1)
            for group in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)]


def detect_noise_in_fits(
    fits_path: str | Path, *, config: DetectionConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> NoiseFileResult:
    """Read one complete FITS and return evidence without writing any files.

    Catalogue sample coordinates index the stored DATA time axis.  Every
    interval stays within one continuous acquisition run, so the integer
    modulo rule applies locally even when the FITS contains time gaps.
    """
    config = config or DetectionConfig()
    data = read_noise_profiles(fits_path, config=config, progress=progress)
    dt = data.metadata["tsamp_s"]
    base = {
        **data.metadata, "date": Path(data.metadata["fits_path"]).parent.name,
        "search_period_min_s": config.period_min_s, "search_period_max_s": config.period_max_s,
    }
    rows, longest = [], 0
    for first, stop, start_s in data.segments:
        for a, b in _runs(np.isfinite(data.profiles[first:stop, 0])):
            longest = max(longest, b - a)
            if (b - a) * dt < 3 * config.period_min_s:
                continue
            offset = first + a
            for detected in detect_profiles(data.profiles[offset:first + b], dt, config=config):
                local_start, local_stop = detected["start_sample"], detected["stop_sample"]
                rows.append({
                    **base, **detected,
                    "has_noise": detected["status"] == "DETECTED" if detected["status"] == "DETECTED" else None,
                    "start_sample": offset + local_start, "stop_sample": offset + local_stop,
                    "on_epoch_sample": offset + detected["on_epoch_sample"],
                    "start_s": start_s + (a + local_start) * dt,
                    "stop_s": start_s + (a + local_stop) * dt,
                    "continuous_start_sample": first, "continuous_stop_sample": stop,
                    "search_coverage_complete": (b - a) * dt >= 3 * config.period_max_s,
                })
    if not rows:
        complete = longest * dt >= 3 * config.period_max_s
        rows = [{
            **base, "status": "NO_DETECTION" if complete else "INSUFFICIENT_DATA",
            "has_noise": False if complete else None,
            "reason": "NO_SQUARE_WAVE_EVIDENCE" if complete else "TOO_SHORT_FOR_FULL_SEARCH_RANGE",
            "search_coverage_complete": complete,
        }]
    return NoiseFileResult(rows, data)


def plot_detection(result: NoiseFileResult, output_path: str | Path) -> Path:
    """Save the full timeline, a local box, a phase fold, and subband folds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    profiles, dt = result.data.profiles, result.data.metadata["tsamp_s"]
    candidates = [row for row in result.rows if "period_samples" in row]
    chosen = max(candidates, key=lambda row: row["step_snr"]) if candidates else None
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=160, constrained_layout=True)
    for first, stop, start_s in result.data.segments:
        td = max(1, int(np.ceil((stop - first) / 4000)))
        n, averaged = _block_profiles(profiles[first:stop], td)
        axes[0, 0].plot(start_s + n * dt, averaged[:, 0], color="0.3", lw=.6)
    for row in candidates:
        axes[0, 0].axvspan(row["start_s"], row["stop_s"], alpha=.25,
                          color="green" if row["status"] == "DETECTED" else "orange")
    axes[0, 0].set(xlabel="Time from first file sample (s)", ylabel="Robust I (arbitrary units)",
                   title="Entire file; shaded CAL evidence intervals")
    if chosen is not None:
        period, epoch, on = (chosen[k] for k in ("period_samples", "on_epoch_sample", "on_samples"))
        start, stop = chosen["start_sample"], chosen["stop_sample"]
        local_stop = min(stop, start + 4 * period)
        n = np.arange(start, local_stop)
        state = (n - epoch) % period < on
        values = profiles[start:local_stop, 0]
        low, high = np.nanmedian(values[~state]), np.nanmedian(values[state])
        stride = max(1, len(n) // 3000)
        axes[0, 1].plot((n[::stride] - start) * dt, values[::stride], color="0.4", lw=.6)
        axes[0, 1].plot((n - start) * dt, np.where(state, high, low), color="tab:red", lw=1)
        axes[0, 1].set(xlabel="Time from selected interval start (s)", ylabel="Robust I",
                       title=f"{period} native samples; ON={on}; epoch={epoch}")
        nb = min(128, period)
        n = np.arange(start, stop)
        phase = ((n - epoch) % period * nb // period).astype(int)
        phase_x = (np.arange(nb) + .5) / nb
        for band in range(5):
            values = profiles[start:stop, band]
            good = np.isfinite(values)
            sums = np.bincount(phase[good], weights=values[good], minlength=nb)
            count = np.bincount(phase[good], minlength=nb)
            with np.errstate(divide="ignore", invalid="ignore"):
                folded = sums / count
            if band == 0:
                axes[1, 0].plot(phase_x, folded, color="black")
            else:
                scale = np.nanmax(folded) - np.nanmin(folded)
                if scale > 0:
                    axes[1, 1].plot(phase_x, (folded - np.nanmin(folded)) / scale,
                                   label=f"Band {band}; SNR={chosen[f'subband_snr_{band}']:.1f}")
        for axis in axes[1]:
            axis.axvline(on / period, ls="--", color="0.5", lw=.8)
            axis.set_xlabel("Phase from native-grid ON epoch (cycles)")
        axes[1, 0].set(ylabel="Robust I", title="Integer-period folded profile")
        axes[1, 1].set(ylabel="Normalized amplitude", title="Disjoint subband consistency")
        axes[1, 1].legend(fontsize=8)
        title = (
            f"{Path(chosen['fits_path']).name}: {chosen['status']}\n"
            f"P={chosen['period_s']:.12f} s; duty={100 * chosen['duty_cycle']:.1f}%; "
            f"cycles={chosen['n_cycles']}; drift={chosen['phase_drift_cycles']:.4f} cycles"
        )
    else:
        for axis in (axes[0, 1], axes[1, 0], axes[1, 1]):
            axis.set_axis_off()
        axes[0, 1].text(.1, .5, result.rows[0]["reason"], transform=axes[0, 1].transAxes)
        title = f"{Path(result.data.metadata['fits_path']).name}: {result.rows[0]['status']}"
    fig.suptitle(title, fontsize=11)
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(destination, format="png")
    finally:
        plt.close(fig)
    return destination


SEGMENT_FIELDS = [
    "date", "fits_path", "status", "has_noise", "reason", "observation_mjd", "first_sample_mjd",
    "source", "beam", "pol_type", "npol", "fullpol_available", "scale_columns_present",
    "tsamp_s", "nsubint", "nsblk", "nchan", "freq_low_MHz", "freq_high_MHz", "time_gap_count",
    "period_samples", "period_s", "period_fit_s", "period_fit_error_s", "on_samples", "on_epoch_sample",
    "duty_cycle", "start_sample", "stop_sample", "start_s", "stop_s",
    "continuous_start_sample", "continuous_stop_sample", "n_cycles", "step_snr",
    "delta_bic_trend", "delta_bic_sine", "square_explained_fraction", "phase_drift_cycles",
    "edge_rms_samples", "edge_count", "subbands_supported",
    "subband_snr_1", "subband_snr_2", "subband_snr_3", "subband_snr_4",
    "detection_tdownsamp", "frequency_downsample", "search_period_min_s", "search_period_max_s",
    "search_coverage_complete", "diagnostic_png",
]
INVENTORY_FIELDS = [
    "date", "status", "has_noise", "files_checked", "detected_files", "detected_segments",
    "candidate_segments", "error_files", "insufficient_files", "fits_paths", "periods_s",
]


def _date_name(name):
    if not re.fullmatch(r"\d{8}", name):
        return False
    try:
        datetime.strptime(name, "%Y%m%d")
        return True
    except ValueError:
        return False


def _file_sort_key(path):
    try:
        with fits.open(path, memmap=True) as hdul:
            sub = hdul["SUBINT"] if "SUBINT" in hdul else hdul[1]
            duration = int(sub.header["NSBLK"]) * float(sub.header["TBIN"])
            offset = float(sub.data["OFFS_SUB"][0]) - duration / 2 if "OFFS_SUB" in sub.columns.names else 0.
            mjd = _start_mjd(hdul[0].header, offset)
            return (mjd if np.isfinite(mjd) else np.inf, path.name)
    except Exception:
        return (np.inf, path.name)


def _inventory_row(date, rows):
    detected = [row for row in rows if row["status"] == "DETECTED"]
    uncertain = any(row["status"] in {"CANDIDATE", "ERROR", "INSUFFICIENT_DATA", "NO_FITS"} for row in rows)
    status = "DETECTED" if detected else ("UNKNOWN" if uncertain else "NO_DETECTION")
    return {
        "date": date, "status": status,
        "has_noise": True if detected else (None if uncertain else False),
        "files_checked": len({row["fits_path"] for row in rows if row.get("fits_path")}),
        "detected_files": len({row["fits_path"] for row in detected}),
        "detected_segments": len(detected),
        "candidate_segments": sum(row["status"] == "CANDIDATE" for row in rows),
        "error_files": sum(row["status"] == "ERROR" for row in rows),
        "insufficient_files": len({row.get("fits_path") for row in rows if row["status"] == "INSUFFICIENT_DATA"}),
        "fits_paths": ";".join(sorted({row["fits_path"] for row in detected})),
        "periods_s": ";".join(f"{value:.12f}" for value in sorted({row["period_s"] for row in detected})),
    }


def _csv_value(key, value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        if "mjd" in key:
            return f"{value:.11f}"
        if key in {"period_s", "period_fit_s", "period_fit_error_s", "tsamp_s",
                   "search_period_min_s", "search_period_max_s"}:
            return f"{value:.12f}"
        return f"{value:.9f}"
    return str(value)


def _update_catalogue(path, fields, rows, dates):
    previous = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != fields:
                raise ValueError(f"Existing catalogue schema differs: {path}")
            previous = [row for row in reader if row["date"] not in dates]
    combined = previous + [{key: _csv_value(key, row.get(key)) for key in fields} for row in rows]
    def sort_key(row):
        try:
            mjd = float(row.get("first_sample_mjd") or "inf")
            sample = int(row.get("start_sample") or 0)
        except (ValueError, TypeError):
            mjd, sample = np.inf, 0
        return (row["date"], mjd, row.get("fits_path", ""), sample)
    combined.sort(key=sort_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(combined)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def scan_noise_folders(
    root: str | Path, *, date: str | None = None, config: DetectionConfig | None = None,
    output_dir: str | Path | None = None, plot_all: bool = False, verbose: bool = False,
) -> dict[str, Any]:
    """Scan date directories and replace only selected dates in both catalogues."""
    config = config or DetectionConfig()
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    if date is not None and not _date_name(date):
        raise ValueError("--date must be a valid YYYYMMDD date")
    if _date_name(root.name):
        if date is not None and date != root.name:
            raise ValueError("--date disagrees with the supplied date directory")
        folders, parent = [root], root.parent
    else:
        parent = root
        folders = [root / date] if date is not None else sorted(p for p in root.iterdir() if p.is_dir() and _date_name(p.name))
    if not folders or any(not folder.is_dir() for folder in folders):
        raise ValueError("No matching date directories exist")
    output = Path(output_dir).expanduser().resolve() if output_dir is not None else parent / "noise_detection"
    segment_rows, inventory_rows = [], []
    for folder in folders:
        paths = sorted((path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".fits"), key=_file_sort_key)
        date_rows = []
        if not paths:
            date_rows.append({"date": folder.name, "fits_path": "", "status": "NO_FITS", "has_noise": None,
                              "reason": "NO_FITS_FILES"})
        for number, path in enumerate(paths, 1):
            if verbose:
                print(f"[{folder.name} {number}/{len(paths)}] {path.name}", flush=True)
            last_quarter = [-1]
            def progress(done, total):
                quarter = int(done * 4 / total)
                if verbose and quarter != last_quarter[0]:
                    print(f"  reading SUBINT {done}/{total}", flush=True)
                    last_quarter[0] = quarter
            try:
                result = detect_noise_in_fits(path, config=config, progress=progress)
                for row in result.rows:
                    row["date"] = folder.name
                if plot_all or any(row["status"] in {"DETECTED", "CANDIDATE"} for row in result.rows):
                    try:
                        figure = plot_detection(result, output / folder.name / f"{path.stem}_noise_detection.png")
                        for row in result.rows:
                            row["diagnostic_png"] = str(figure)
                    except Exception as exc:
                        for row in result.rows:
                            row["reason"] = (row.get("reason", "") + f";PLOT_FAILED: {exc}").lstrip(";")
                date_rows.extend(result.rows)
                if verbose:
                    print("  " + "; ".join(
                        f"{row['status']}" + (f" P={row['period_s']:.12f}s ({row['period_samples']} samples)" if "period_s" in row else "")
                        for row in result.rows), flush=True)
                del result
            except Exception as exc:
                date_rows.append({"date": folder.name, "fits_path": str(path), "status": "ERROR",
                                  "has_noise": None, "reason": f"{type(exc).__name__}: {exc}"})
                if verbose:
                    print(f"  ERROR: {exc}", flush=True)
        segment_rows.extend(date_rows)
        inventory_rows.append(_inventory_row(folder.name, date_rows))
    dates = {folder.name for folder in folders}
    _update_catalogue(output / "noise_segments.csv", SEGMENT_FIELDS, segment_rows, dates)
    _update_catalogue(output / "noise_inventory.csv", INVENTORY_FIELDS, inventory_rows, dates)
    return {"inventory": inventory_rows, "segments": segment_rows,
            "inventory_csv": str(output / "noise_inventory.csv"),
            "segments_csv": str(output / "noise_segments.csv")}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Parent of YYYYMMDD folders, or one date folder")
    parser.add_argument("--date", help="Process only this YYYYMMDD folder")
    parser.add_argument("--period-min", type=float, default=.01, help="Shortest period (seconds)")
    parser.add_argument("--period-max", type=float, default=2., help="Longest period (seconds)")
    parser.add_argument("--tdownsamp", type=int, default=32, help="Maximum coarse time factor, 1--32")
    parser.add_argument("--fdownsamp", type=int, default=32, help="Maximum frequency block factor, 1--32")
    parser.add_argument("--minimum-cycles", type=int, default=8)
    parser.add_argument("--minimum-snr", type=float, default=8.)
    parser.add_argument("--minimum-subband-snr", type=float, default=5.)
    parser.add_argument("--minimum-subbands", type=int, default=3)
    parser.add_argument("--delta-bic", type=float, default=10.)
    parser.add_argument("--phase-drift-max", type=float, default=.02, help="Maximum accumulated drift in cycles")
    parser.add_argument("--bootstrap-trials", type=int, default=200)
    parser.add_argument("-o", "--output-dir", type=Path)
    parser.add_argument("--plot-all", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = DetectionConfig(
            period_min_s=args.period_min, period_max_s=args.period_max,
            tdownsamp=args.tdownsamp, fdownsamp=args.fdownsamp,
            minimum_cycles=args.minimum_cycles, minimum_snr=args.minimum_snr,
            minimum_subband_snr=args.minimum_subband_snr, minimum_subbands=args.minimum_subbands,
            minimum_delta_bic=args.delta_bic, max_phase_drift_cycles=args.phase_drift_max,
            bootstrap_trials=args.bootstrap_trials,
        )
        result = scan_noise_folders(args.root, date=args.date, config=config, output_dir=args.output_dir,
                                    plot_all=args.plot_all, verbose=not args.quiet)
        print(f"Saved: {result['inventory_csv']}\nSaved: {result['segments_csv']}")
        return int(any(row["status"] == "ERROR" for row in result["segments"]))
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
