#!/usr/bin/env python3
"""Run the FAST FRB full-polarization and flux-calibration workflow.

This is the non-interactive counterpart of ``frb_pol_flux_analysis.ipynb``.
There are no command-line arguments and no ``input()`` prompts.  Edit only the
constants in the CONFIGURATION section, then run this file directly or with
Python.  Batch and single-slice correction modes can be enabled independently.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *, desc: str = "Progress", unit: str = "item"):
        """Small text fallback when the optional tqdm package is unavailable."""
        total = len(iterable) if hasattr(iterable, "__len__") else None
        for index, item in enumerate(iterable, start=1):
            suffix = f"/{total}" if total is not None else ""
            print(f"{desc}: {index}{suffix} {unit}", flush=True)
            yield item

    tqdm.write = print  # type: ignore[attr-defined]

from frb_pol_flux_pipeline import (
    AnalysisConfig,
    CalibrationContext,
    IndexedSlice,
    analyse_fullpol_slice,
    append_fullpol_catalogue,
    discover_indexed_slices,
    load_calibration_cache,
    prepare_calibration,
    save_calibration_cache,
    write_fullpol_catalogue,
)


# =============================================================================
# CONFIGURATION -- edit values here; the program has no runtime input interface
# =============================================================================

POL_DIR = Path(__file__).resolve().parent

# Normal batch layout: YYYYMMDD/*.npz plus pulse_YYYYMMDD.txt.
SRC_NAME = "FRB20251229A"
DATE = "20260107"
SOURCE_DIR = POL_DIR.parent / "data" / SRC_NAME  # Replace for your observation archive.
CAL_DIR = SOURCE_DIR / "cal"
DATA_DIR = SOURCE_DIR / DATE
NPZ_PATTERN = "*_fullpol.npz"
PULSE_TABLE = DATA_DIR / f"pulse_{DATA_DIR.name}.txt"
OUTPUT_DIR = DATA_DIR / "fullpol_output"
BATCH_CSV = DATA_DIR / f"FASTcal_fullpol_{SRC_NAME}_{DATE}.csv"

# Noise-diode, Tcal, gain, and observing metadata.
NOISE_NPZ = DATA_DIR / "combined_fullpol_noise_fold_IQUV.npz"
TCAL_PATH = CAL_DIR / "T_noise_W_high_01a.dat"
TCAL_FREQ_PATH = CAL_DIR / "freq.dat"
TCAL_FRACTIONAL_ERROR = 0.0
GAIN_PARAMS_PATH = CAL_DIR / "fast_params.json"
SOURCE_RA = "20:41:23.9"
SOURCE_DEC = "+16:01:31"
BEAM = "M01"
OBS_INFO_PATH = SOURCE_DIR / "obs_info.json"
OBS_MODE = "Tracking"
NOISE_DURATION_S = 60.0  # Example injection duration, not the observation length.

# Reusing a cache is safe only when all diode/Tcal/source settings are unchanged.
CALIBRATION_CACHE = OUTPUT_DIR / "noise_tcal_tsys_cache.npz"
USE_CALIBRATION_CACHE = False

# Analysis settings.  Use 20--100 MC trials for a workflow check and 1000 for a
# final measurement.  The reported RM centre is still measured at native
# time/frequency resolution.
DETECT_TDOWNSAMP = 8
DETECT_FDOWNSAMP = 8
OFFPULSE_FRACTION = 0.20
BAND_PERCENTILES = (0.05, 0.95)
RM_RANGE = (-2000.0, 2000.0)
RM_STEP = 1.0
RM_MC_TRIALS = 1000
COHERENCE_MIN = 0.7
RANDOM_SEED = 20260908
PROFILE_BAND_METHOD = "cdf_w90"
PROFILE_ZOOM_PADDING_FRACTION = 0.25

# Enable the chronological directory batch and/or one exceptional-slice check.
RUN_BATCH = True
RUN_SINGLE_CORRECTION = False

SPECIAL_NPZ = (
    DATA_DIR
    / "20260107_0194_toa0.315s_subint2_Td1_Fd1_"
    "DM192.91_B00001_fullpol.npz"
)
SPECIAL_OUTPUT_DIR = DATA_DIR / "corrections"


def _require_paths(paths: list[Path]) -> None:
    """Fail before calibration if any configured input path is missing."""
    missing = [path for path in paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Missing configured input path(s):\n{formatted}")


def _analysis_config(output_dir: Path) -> AnalysisConfig:
    """Build the single source of truth for batch and correction settings."""
    return AnalysisConfig(
        detect_tdownsamp=DETECT_TDOWNSAMP,
        detect_fdownsamp=DETECT_FDOWNSAMP,
        offpulse_fraction=OFFPULSE_FRACTION,
        band_percentiles=BAND_PERCENTILES,
        rm_range=RM_RANGE,
        rm_step=RM_STEP,
        rm_mc_trials=RM_MC_TRIALS,
        coherence_min=COHERENCE_MIN,
        stokes_mapping="q_flip",
        random_seed=RANDOM_SEED,
        profile_band_method=PROFILE_BAND_METHOD,
        profile_zoom_padding_fraction=PROFILE_ZOOM_PADDING_FRACTION,
        output_dir=output_dir,
        save_figures=True,
        # The driver controls the batch catalogue and correction CSV explicitly.
        save_csv=False,
    )


def _prepare_calibration() -> CalibrationContext:
    """Load or solve the common diode/Tcal/Tsys calibration context."""
    if USE_CALIBRATION_CACHE and CALIBRATION_CACHE.exists():
        calibration = load_calibration_cache(
            CALIBRATION_CACHE,
            obs_info_path=OBS_INFO_PATH,
        )
        print(f"Loaded calibration cache: {CALIBRATION_CACHE}")
    else:
        calibration = prepare_calibration(
            noise_npz=NOISE_NPZ,
            tcal_path=TCAL_PATH,
            tcal_freq_path=TCAL_FREQ_PATH,
            tcal_fractional_error=TCAL_FRACTIONAL_ERROR,
            gain_params_path=GAIN_PARAMS_PATH,
            source_ra=SOURCE_RA,
            source_dec=SOURCE_DEC,
            beam=BEAM,
            obs_info_path=OBS_INFO_PATH,
            obs_mode=OBS_MODE,
            coherence_min=COHERENCE_MIN,
            noise_duration_s=NOISE_DURATION_S,
        )
        save_calibration_cache(calibration, CALIBRATION_CACHE)
        print(f"Saved calibration cache: {CALIBRATION_CACHE}")

    valid = calibration.valid
    print(
        "Calibration channels: "
        f"{np.count_nonzero(valid)}/{valid.size}; "
        f"median Tcal={np.nanmedian(calibration.tcal_K[valid]):.2f} K; "
        f"median Tsys OFF={np.nanmedian(calibration.tsys_off_K[valid]):.2f} K; "
        f"median Tsys ON={np.nanmedian(calibration.tsys_on_K[valid]):.2f} K"
    )
    return calibration


def _save_calibration_figure(calibration: CalibrationContext) -> Path:
    """Save the notebook's Tcal/Tsys overview as a non-interactive PNG."""
    output = OUTPUT_DIR / "calibration_Tcal_Tsys.png"
    fig, axis = plt.subplots(figsize=(11, 4))
    axis.plot(
        calibration.noise_freq_MHz,
        calibration.tcal_K,
        label="Tcal",
        linewidth=0.8,
    )
    axis.plot(
        calibration.noise_freq_MHz,
        calibration.tsys_off_K,
        label="Tsys OFF",
        linewidth=0.8,
    )
    axis.plot(
        calibration.noise_freq_MHz,
        calibration.tsys_on_K,
        label="Tsys ON",
        linewidth=0.8,
    )
    axis.set(xlabel="Frequency (MHz)", ylabel="Temperature (K)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved calibration figure: {output}")
    return output


def _discover_batch_inputs() -> list[IndexedSlice]:
    """Validate and sort all directory inputs before expensive calibration."""
    indexed_slices = discover_indexed_slices(
        DATA_DIR,
        pattern=NPZ_PATTERN,
        pulse_table=PULSE_TABLE,
    )
    print(f"Validated {len(indexed_slices)} one-to-one NPZ/table pairs:")
    for order, item in enumerate(indexed_slices, start=1):
        pulse = item.pulse
        print(
            f"  {order:03d}  filenum={pulse.file_number}  "
            f"toa={pulse.toa_in_file_s:.4f} s  "
            f"MJD={pulse.mjd_topo:.11f}  {item.path.name}"
        )
    print(f"Append catalogue: {BATCH_CSV}")
    return indexed_slices


def _run_batch(
    calibration: CalibrationContext,
    config: AnalysisConfig,
    indexed_slices: list[IndexedSlice],
) -> list[dict[str, str | float]]:
    """Analyse and append every prevalidated directory slice in order."""

    failures: list[dict[str, str | float]] = []
    for item in tqdm(indexed_slices, desc="Full-pol calibration", unit="burst"):
        try:
            run = analyse_fullpol_slice(
                item.path,
                calibration=calibration,
                config=config,
            )
            appended = append_fullpol_catalogue([run], BATCH_CSV)
            tqdm.write(
                f"OK  {item.path.name}: appended "
                f"{appended['appended_rows']} row(s)"
            )
            for warning in run.warnings:
                tqdm.write(f"  WARNING: {warning}")
        except Exception as exc:  # Keep later independent bursts runnable.
            failure = {
                "npz": str(item.path),
                "filenum": item.pulse.file_number,
                "toa_in_file_s": item.pulse.toa_in_file_s,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(failure)
            tqdm.write(f"FAILED  {item.path.name}: {failure['error']}")

    print(
        f"Batch completed: {len(indexed_slices) - len(failures)}/"
        f"{len(indexed_slices)} slices succeeded"
    )
    return failures


def _run_single_correction(
    calibration: CalibrationContext,
    base_config: AnalysisConfig,
) -> Path:
    """Analyse one exceptional NPZ without modifying the batch catalogue."""
    _require_paths([SPECIAL_NPZ])
    SPECIAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    special_config = replace(
        base_config,
        output_dir=SPECIAL_OUTPUT_DIR,
        save_csv=False,
    )
    run = analyse_fullpol_slice(
        SPECIAL_NPZ,
        calibration=calibration,
        config=special_config,
    )
    correction_csv = SPECIAL_OUTPUT_DIR / f"{SPECIAL_NPZ.stem}_corr.csv"
    written = write_fullpol_catalogue([run], correction_csv)
    print(
        f"Correction catalogue: {written['output_csv']} "
        f"({written['rows']} row(s))"
    )
    for output in run.output_files:
        print(f"Correction product: {output}")
    for warning in run.warnings:
        print(f"WARNING: {warning}")
    return correction_csv


def main() -> int:
    """Execute the enabled non-interactive workflows."""
    if not RUN_BATCH and not RUN_SINGLE_CORRECTION:
        raise RuntimeError(
            "Both RUN_BATCH and RUN_SINGLE_CORRECTION are False; nothing to do"
        )

    common_inputs = [
        NOISE_NPZ,
        TCAL_PATH,
        TCAL_FREQ_PATH,
        GAIN_PARAMS_PATH,
        OBS_INFO_PATH,
    ]
    if RUN_BATCH:
        common_inputs.extend([DATA_DIR, PULSE_TABLE])
    _require_paths(common_inputs)

    indexed_slices = _discover_batch_inputs() if RUN_BATCH else []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    calibration = _prepare_calibration()
    _save_calibration_figure(calibration)
    batch_config = _analysis_config(OUTPUT_DIR)

    failures: list[dict[str, str | float]] = []
    if RUN_BATCH:
        failures = _run_batch(calibration, batch_config, indexed_slices)
    if RUN_SINGLE_CORRECTION:
        _run_single_correction(calibration, batch_config)

    # Return a non-zero status after finishing independent slices if any failed.
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
