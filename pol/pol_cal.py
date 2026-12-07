#!/usr/bin/env python3
"""Measure FRB polarization from SPcut_pol NPZ slices without a noise diode.

This entry point assumes an ideal, equally scaled linear-feed receiver: no
differential gain, cross-hand phase, or leakage correction is inferred.  It
never reads Tcal, Gain, Tsys, observing logs, or a noise-diode calibration.
The existing pulse/band/RM/plot helpers are reused for consistency.

Production mapping: I=AA+BB, Q=-(AA-BB), U=2CR, V=-2CI (pulsar V).
PA is referred to the instrument frame at the fitted band's mean lambda^2;
an absolute sky PA requires a separately known feed/sky angle correction.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from frb_rm_pipeline import (
    SliceData,
    apply_linear_mapping,
    correlations_to_stokes,
    derotate_linear_polarization,
    load_fullpol_slice,
)
from frb_pol_flux_pipeline import (
    AnalysisConfig,
    _FASTCAL_POL_SUFFIX,
    _adaptive_rm,
    _band_estimates,
    _compact_polarization_fields,
    _detect_components,
    _downsample_stokes,
    _fallback_band_estimates,
    _format_catalogue_number,
    _mc_rm_uncertainty,
    _polarization_summary,
    _profile_zoom_limits,
    _save_polarization_profile_figure,
    _wide_component_row,
)


@dataclass(frozen=True)
class PolarizationConfig:
    """Polarization-only settings; no diode or absolute-flux parameters."""

    detect_tdownsamp: int = 8
    detect_fdownsamp: int = 8
    offpulse_fraction: float = 0.20
    minimum_off_samples: int = 32
    band_percentiles: tuple[float, float] = (0.05, 0.95)
    rm_range: tuple[float, float] = (-2000.0, 2000.0)
    rm_step: float = 1.0
    rm_mc_trials: int = 1000
    random_seed: int = 20260908
    profile_band_method: str = "cdf_w90"
    profile_zoom_padding_fraction: float = 0.25
    output_dir: str | Path | None = None
    save_figures: bool = True
    save_csv: bool = True

    def __post_init__(self) -> None:
        # Reuse the shared settings validation without constructing any
        # calibration context or opening calibration files.
        AnalysisConfig(**vars(self))
        if self.rm_step <= 0 or self.rm_range[0] >= self.rm_range[1]:
            raise ValueError("RM step must be positive and the interval increasing")
        if self.minimum_off_samples < 2:
            raise ValueError("minimum_off_samples must be at least two")
        if int(self.detect_tdownsamp) != self.detect_tdownsamp or int(self.detect_fdownsamp) != self.detect_fdownsamp:
            raise ValueError("Downsampling factors must be integers")


@dataclass
class PolarizationRun:
    """Full-precision measurements and profiles, including the ALL union.

    ``rows`` contains one entry per component and band.  ``profiles`` uses
    (component_id, band_method) keys.  Fractions here are ratios, not percent.
    """

    slice_path: str
    rows: list[dict[str, Any]]
    profiles: dict[tuple[str, str], dict[str, np.ndarray]] = field(default_factory=dict)
    output_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    receiver_assumption: str = "ideal receiver; no instrumental polarization correction"


def _validated_slice(path: Path) -> SliceData:
    """Sort axes together with the data before invoking ascending-axis helpers."""
    sliced = load_fullpol_slice(path)
    for name, values in (("frequency", sliced.freq_MHz), ("time", sliced.time_ms)):
        if values.size < 2 or not np.all(np.isfinite(values)):
            raise ValueError(f"Need at least two finite {name} samples")
        differences = np.diff(np.sort(values))
        if np.any(differences <= 0) or not np.allclose(
            differences, np.median(differences), rtol=1e-3, atol=1e-7
        ):
            raise ValueError(f"{name} axis must contain unique, uniformly spaced samples")
    time_order = np.argsort(sliced.time_ms)
    freq_order = np.argsort(sliced.freq_MHz)
    bad = np.asarray(sliced.rfi_mask, dtype=int)
    if np.any((bad < 0) | (bad >= sliced.freq_MHz.size)):
        raise ValueError("RFI mask contains an out-of-range channel index")
    return SliceData(
        correlations=sliced.correlations[time_order][:, :, freq_order],
        freq_MHz=sliced.freq_MHz[freq_order],
        time_ms=sliced.time_ms[time_order],
        rfi_mask=np.flatnonzero(np.isin(freq_order, bad)),
        metadata=sliced.metadata,
    )


def _profiles(
    stokes: np.ndarray, sliced: SliceData, band: np.ndarray,
    on: np.ndarray, off: np.ndarray, rm: float, summary: dict[str, Any],
    tdownsamp: int,
) -> dict[str, np.ndarray]:
    """Return native Stokes/L and downsampled PA with off-noise error bars."""
    corrected = derotate_linear_polarization(stokes[:, :, band], sliced.freq_MHz[band], rm)
    summed = np.sum(corrected, axis=2)
    n = summed.shape[0] // tdownsamp * tdownsamp
    down = summed[:n].reshape(-1, tdownsamp, 4).mean(axis=1)
    off_down = off[:n].reshape(-1, tdownsamp).all(axis=1)
    on_down = on[:n].reshape(-1, tdownsamp).any(axis=1)
    q, u = down[:, 1], down[:, 2]
    pa = 0.5 * np.degrees(np.arctan2(u, q))
    error = np.full(q.shape, np.nan)
    if np.count_nonzero(off_down) >= 2:
        covariance = np.cov(down[off_down, 1:3], rowvar=False, ddof=1)
        power = q**2 + u**2
        with np.errstate(divide="ignore", invalid="ignore"):
            variance = 0.25 * (
                u**2 * covariance[0, 0] + q**2 * covariance[1, 1]
                - 2 * q * u * covariance[0, 1]
            ) / power**2
            error = np.degrees(np.sqrt(np.maximum(variance, 0)))
            snr = np.sqrt(power / (0.5 * np.trace(covariance)))
        pa_valid = on_down & np.isfinite(error) & (snr >= 3.0)
    else:
        pa_valid = np.zeros(q.shape, dtype=bool)
    return {
        "time_ms": sliced.time_ms.copy(),
        "I": summed[:, 0], "Q": summed[:, 1],
        "U": summed[:, 2], "V": summed[:, 3],
        "L": summary["l_profile_arb"],
        "on_mask": on.copy(), "off_mask": off.copy(),
        "pa_time_ms": sliced.time_ms[:n].reshape(-1, tdownsamp).mean(axis=1),
        "pa_deg": pa, "pa_err_deg": error, "pa_valid": pa_valid,
        "normalization": np.asarray(summary["profile_norm"]),
    }


def _figure_summary(row: dict[str, Any]) -> str:
    """Format the displayed band's statistics, with ratios converted to %."""
    def value_error(value: float, error: float, scale: float = 1.0) -> str:
        if not np.isfinite(value):
            return "N/A"
        text = f"{scale * value:.1f}"
        return text + (f" ± {scale * error:.1f}" if np.isfinite(error) else " (error N/A)")

    rm = f"{row['rm_rad_m2']:.1f}"
    low, high = row["rm_err_low_rad_m2"], row["rm_err_high_rad_m2"]
    if np.isfinite(low) and np.isfinite(high):
        rm += f" (-{low:.1f}, +{high:.1f})"
    else:
        rm += " (error N/A)"
    linear = value_error(row["linear_fraction"], row["linear_fraction_err"], 100.0)
    circular = value_error(row["circular_fraction"], row["circular_fraction_err"], 100.0)
    pa = value_error(row["pa_mean_deg"], row["pa_mean_err_deg"])
    reference = 299.792458 / math.sqrt(row["lambda0_sq_m2"])
    return (
        f"{row['component_id']} | {row['band_method']} | "
        f"{row['band_low_MHz']:.1f}–{row['band_high_MHz']:.1f} MHz | ideal receiver\n"
        f"RM = {rm} rad m$^{{-2}}$; PA = {pa}°\n"
        f"L/I = ({linear})%; V/I = ({circular})%\n"
        f"PA reference: {reference:.1f} MHz (instrument frame)"
    )


def analyse_polarization_slice(
    slice_path: str | Path, *, config: PolarizationConfig | None = None,
) -> PolarizationRun:
    """Measure polarization using only one dedispersed AABBCRCI NPZ.

    No flux-calibration context is accepted or created.  The five bands are
    Gaussian/CDF W90/W50 and fixed 1000--1500 MHz (clipped to input coverage).
    RM centres use native resolution; RM MC uses the configured downsampling.
    ``config=None`` calculates in memory without writing files.
    """
    config = config or PolarizationConfig()
    path = Path(slice_path).expanduser().resolve()
    sliced = _validated_slice(path)
    if config.detect_tdownsamp > sliced.time_ms.size or config.detect_fdownsamp > sliced.freq_MHz.size:
        raise ValueError("Downsampling factors exceed the slice dimensions")
    # Missing samples invalidate a channel, rather than being silently filled.
    valid = np.all(np.isfinite(sliced.correlations), axis=(0, 1))
    valid[sliced.rfi_mask] = False
    if np.count_nonzero(valid) < 8:
        raise ValueError("Fewer than eight valid channels remain")
    raw_i = sliced.correlations[:, 0] + sliced.correlations[:, 1]
    pulse, components, off, side = _detect_components(
        sliced, raw_i, np.flatnonzero(~valid), config, path,
    )
    notices: list[str] = []
    try:
        bands = _band_estimates(pulse, components, config)
    except Exception as exc:
        bands = _fallback_band_estimates(pulse, components, config)
        notices.append(f"SPANALYSIS_BAND_FALLBACK: {exc}")
    # Subtract each correlation's own off-pulse baseline, not the I baseline
    # from all four products.  No division by a noise-diode response occurs.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        baseline = np.nanmean(sliced.correlations[off], axis=0)
    stokes, finite = correlations_to_stokes(
        sliced.correlations - baseline[None], calibration="none",
    )
    stokes = apply_linear_mapping(stokes, "q_flip")
    valid &= finite
    stokes[:, :, ~valid] = np.nan
    down, freq_down, time_down = _downsample_stokes(
        stokes, sliced.freq_MHz, sliced.time_ms,
        config.detect_tdownsamp, config.detect_fdownsamp,
    )
    trimmed = time_down.size * config.detect_tdownsamp
    # A downsampled noise sample must be entirely off-pulse.
    off_down = off[:trimmed].reshape(-1, config.detect_tdownsamp).all(axis=1)
    rows: list[dict[str, Any]] = []
    profiles: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    meta = sliced.metadata
    pulse_mjd = float(meta.get("pulse_mjd", np.nan))
    toa = float(meta.get("toa_corrected_s", meta.get("toa_s", 0.0)))
    if not np.isfinite(pulse_mjd):
        pulse_mjd = float(meta.get("start_mjd", np.nan)) + toa / 86400.0
    for component in components:
        on_down = component.native_mask[:trimmed].reshape(-1, config.detect_tdownsamp).any(axis=1)
        for estimate in bands[component.component_id]:
            low = max(estimate.low_MHz, float(sliced.freq_MHz[0]))
            high = min(estimate.high_MHz, float(sliced.freq_MHz[-1]))
            band = valid & (sliced.freq_MHz >= low) & (sliced.freq_MHz <= high)
            if np.count_nonzero(band) < 2:
                notices.append(f"BAND_UNAVAILABLE: {component.component_id}/{estimate.method}")
                continue
            rm = _adaptive_rm(stokes[:, :, band], sliced.freq_MHz[band], component.native_mask, config)
            mc_band = replace(estimate, low_MHz=low, high_MHz=high)
            err_low, err_high, _ = _mc_rm_uncertainty(
                down, freq_down, on_down, off_down, time_down,
                component.width_err_ms, mc_band, rm.rm_rad_m2, config,
            )
            # A downsampled MC interval need not bracket the native-resolution
            # optimum.  Preserve the actual bounds for inspection, but never
            # present a negative distance as an ordinary error bar.
            mc_low, mc_high = rm.rm_rad_m2 - err_low, rm.rm_rad_m2 + err_high
            if np.isfinite(err_low + err_high) and min(err_low, err_high) < 0:
                notices.append(f"RM_MC_INTERVAL_EXCLUDES_NATIVE: {component.component_id}/{estimate.method}")
                err_low = err_high = np.nan
            elif config.rm_mc_trials and not np.isfinite(err_low + err_high):
                notices.append(f"RM_MC_INSUFFICIENT: {component.component_id}/{estimate.method}")
            pol = _polarization_summary(
                stokes, sliced.freq_MHz, component.native_mask, off, band, rm.rm_rad_m2,
            )
            rows.append({
                "date": path.name.split("_")[0],
                "file_number": path.name.split("_")[1] if "_" in path.name else "",
                "raw_toa_s": float(meta.get("toa_s", np.nan)),
                "corrected_toa_s": toa, "dm_pc_cm3": float(meta.get("dm", np.nan)),
                "component_id": component.component_id, "component_label": component.label,
                "component_start_ms": component.start_ms, "component_stop_ms": component.stop_ms,
                "component_peak_ms": component.peak_ms,
                "component_width_ms": component.stop_ms - component.start_ms,
                "component_width_err_ms": component.width_err_ms,
                "component_mjd": pulse_mjd + component.peak_ms / 86400000.0,
                "snr_peak": component.snr_peak, "snr_burst": component.snr_burst,
                "band_method": estimate.method, "band_low_MHz": low, "band_high_MHz": high,
                "band_low_err_MHz": estimate.low_err_MHz,
                "band_high_err_MHz": estimate.high_err_MHz,
                "band_note": estimate.note, "offpulse_side": side,
                "rm_rad_m2": rm.rm_rad_m2, "rm_err_low_rad_m2": err_low,
                "rm_err_high_rad_m2": err_high,
                "rm_mc_interval_low_rad_m2": mc_low,
                "rm_mc_interval_high_rad_m2": mc_high,
                "lambda0_sq_m2": rm.lambda0_sq_m2,
                "rm_method": "time-resolved coherent derotation",
                "stokes_mapping": "q_flip_v_pulsar",
                "linear_fraction": pol["l_over_i"], "linear_fraction_err": pol["l_over_i_err"],
                "circular_fraction": pol["v_over_i"], "circular_fraction_err": pol["v_over_i_err"],
                "pa_mean_deg": pol["pa_mean_deg"], "pa_mean_err_deg": pol["pa_mean_err_deg"],
                "polarization_snr_i": pol["polarization_snr_i"],
                "rm_native_channels": rm.n_chan,
            })
            profiles[component.component_id, estimate.method] = _profiles(
                stokes, sliced, band, component.native_mask, off, rm.rm_rad_m2, pol,
                config.detect_tdownsamp,
            )
    if not rows:
        raise ValueError("No component has a measurable polarization band")
    for component in components:
        group = [row for row in rows if row["component_id"] == component.component_id]
        values = [row["rm_rad_m2"] for row in group if np.isfinite(row["rm_rad_m2"])]
        for row in group:
            row.update({
                "rm_band_choice_min_rad_m2": min(values) if values else np.nan,
                "rm_band_choice_max_rad_m2": max(values) if values else np.nan,
                "rm_band_choice_span_rad_m2": float(np.ptp(values)) if values else np.nan,
            })
    run = PolarizationRun(str(path), rows, profiles, warnings=sorted(set(notices)))
    if config.output_dir is not None:
        output_dir = Path(config.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if config.save_csv:
            destination = output_dir / f"{path.stem}.csv"
            write_polarization_csv(run, destination)
            run.output_files.append(str(destination))
        if config.save_figures:
            # The union window includes every identified pulse in one shared-x
            # three-panel figure; the displayed envelope is padded by 25%/side.
            component = next(item for item in components if item.component_id == "ALL")
            group = [row for row in rows if row["component_id"] == "ALL"]
            if not group:
                raise ValueError("No usable ALL band for the polarization figure")
            chosen = next((row for row in group if row["band_method"] == config.profile_band_method), group[0])
            destination = output_dir / f"{path.stem}.png"
            _save_polarization_profile_figure(
                sliced, raw_i, stokes, valid, off, component,
                {**chosen, "band_method": f"{chosen['band_method']}; ideal receiver"},
                destination, pa_tdownsamp=config.detect_tdownsamp,
                dynamic_fdownsamp=config.detect_fdownsamp,
                x_limits_ms=_profile_zoom_limits(
                    sliced.time_ms, components, padding_fraction=config.profile_zoom_padding_fraction,
                ),
                summary_text=_figure_summary(chosen),
            )
            run.output_files.append(str(destination))
    return run


def write_polarization_csv(run: PolarizationRun, output_csv: str | Path) -> Path:
    """Write one wide row per physical pulse; ALL stays available in memory.

    Keep the established polarization names, but omit all flux-calibration
    columns.  Fractions/errors become percentages with two decimal places.
    """
    fields = [
        "date", "MJD_topo", "filenum", "raw_ToA", "DM", "BurstNum", "splitToA",
        "PulseWidth", "PulseWidth_err", "snr_peak", "snr_burst",
    ]
    for suffix in _FASTCAL_POL_SUFFIX.values():
        fields.extend([f"LowFreq_{suffix}", f"UppFreq_{suffix}", f"PA_ref_freq_{suffix}"])
    fields += _compact_polarization_fields()
    destination = Path(output_csv).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in run.rows:
        if row["component_id"] != "ALL":
            groups.setdefault(row["component_id"], []).append(row)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group in groups.values():
            row = _wide_component_row(group)
            for item in group:
                suffix = _FASTCAL_POL_SUFFIX[item["band_method"]]
                row[f"LowFreq_{suffix}"] = item["band_low_MHz"]
                row[f"UppFreq_{suffix}"] = item["band_high_MHz"]
                row[f"PA_ref_freq_{suffix}"] = 299.792458 / math.sqrt(item["lambda0_sq_m2"])
            formatted: dict[str, Any] = {}
            for key in fields:
                value = row.get(key)
                if key in {"date", "filenum", "RM_method", "stokes_mapping"}:
                    formatted[key] = "" if value is None else value
                elif key == "BurstNum":
                    formatted[key] = int(value)
                else:
                    digits = 11 if key == "MJD_topo" else (4 if key in {"raw_ToA", "splitToA"} else 2)
                    formatted[key] = _format_catalogue_number(
                        value, digits, scale=100.0 if key.startswith(("Lfrac_", "Vfrac_")) else 1.0,
                    )
            writer.writerow(formatted)
    return destination


# Editable defaults used when no NPZ paths are supplied on the command line.
POL_DIR = Path(__file__).resolve().parent
SLICE_PATHS = [
    POL_DIR / "20240308_0075_toa4.0594s_subint2_Td1_Fd1_DM529.0_B00001_fullpol.npz",
]
OUTPUT_DIR = POL_DIR / "pol_only_output"
CONFIG = PolarizationConfig(output_dir=OUTPUT_DIR, rm_mc_trials=1000)


def _build_parser() -> argparse.ArgumentParser:
    """Expose science inputs without requiring edits to the library source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slices", nargs="*", type=Path, metavar="NPZ",
                        help="One or more SPcut_pol full-polarization slices")
    parser.add_argument("--npz", nargs="+", type=Path, dest="npz_paths", metavar="NPZ",
                        help="Alternative to positional NPZ paths")
    parser.add_argument("-o", "--output-dir", type=Path,
                        help="Directory for same-stem PNG and CSV outputs")
    parser.add_argument("--csv", type=Path, metavar="PATH",
                        help="Custom CSV filename (one input slice only)")
    parser.add_argument("--mc-trials", type=int,
                        help="RM Monte Carlo trials; 0 skips uncertainty estimation (default: 1000)")
    parser.add_argument("--band-method", choices=tuple(_FASTCAL_POL_SUFFIX),
                        help="Band used for the figure (default: cdf_w90); all five are saved in CSV")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Analyse selected paths, write measurements, and continue after failures."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.slices and args.npz_paths:
        parser.error("Use positional NPZ paths or --npz, not both")
    paths = args.npz_paths or args.slices or SLICE_PATHS
    if args.csv is not None and len(paths) != 1:
        parser.error("--csv requires exactly one NPZ input")
    for path in paths:
        if path.suffix.lower() != ".npz" or not path.is_file():
            parser.error(f"NPZ input does not exist or is not a .npz file: {path}")
    overrides: dict[str, Any] = {
        "output_dir": args.output_dir or CONFIG.output_dir or OUTPUT_DIR,
        "save_csv": args.csv is None,
    }
    if args.mc_trials is not None:
        overrides["rm_mc_trials"] = args.mc_trials
    if args.band_method is not None:
        overrides["profile_band_method"] = args.band_method
    try:
        config = replace(CONFIG, **overrides)
    except ValueError as exc:
        parser.error(str(exc))
    failures = 0
    for path in paths:
        try:
            run = analyse_polarization_slice(path, config=config)
            if args.csv is not None:
                destination = write_polarization_csv(run, args.csv)
                run.output_files.append(str(destination))
            for row in run.rows:
                print(
                    f"{row['component_id']} {row['band_method']}: "
                    f"RM={row['rm_rad_m2']:.2f} "
                    f"(-{row['rm_err_low_rad_m2']:.2f}, +{row['rm_err_high_rad_m2']:.2f}); "
                    f"L/I={100 * row['linear_fraction']:.2f}%; "
                    f"V/I={100 * row['circular_fraction']:.2f}%; "
                    f"PA={row['pa_mean_deg']:.2f} deg",
                    flush=True,
                )
            for note in run.warnings:
                print(f"Warning: {note}", flush=True)
            for output in run.output_files:
                print(f"Saved: {output}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"Failed: {path}: {exc}", file=sys.stderr, flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
