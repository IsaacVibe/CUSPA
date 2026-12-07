#!/usr/bin/env python3
"""End-to-end FAST FRB polarization, RM, pulse finding, and Stokes-I flux calibration.

The science input is the dedispersed AABBCRCI NPZ written by ``SPcut_pol.py``.
Pulse finding and spectral-window estimation reuse the implementation in
``../pipeline/SPanalysis_V2.py`` through an in-memory adapter.  No temporary
``.npy`` pulse file is created.

Production polarization convention
----------------------------------
The noise diode removes differential gain and cross-hand phase.  The final
instrument-to-sky mapping is then applied exactly once::

    Q_sky = -Q_instrument; U_sky = +2 Re(C'); V_pulsar = -2 Im(C')

RM and PA use the IAU linear-polarization convention ``P=Q+iU`` and
de-rotation by ``exp[-2i RM (lambda^2-lambda0^2)]``.  Stokes V instead uses
the pulsar/PSRCHIVE sign convention, so the calibrated correlation product is
``V=-2CI'``.  Absolute flux calibration is applied only to Stokes I; Q/U/V
remain in common polarimetric arbitrary units.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from frb_rm_pipeline import (
    C_M_S,
    NoiseSolution,
    SliceData,
    _noise_as_correlations,
    apply_linear_mapping,
    correlations_to_stokes,
    derotate_linear_polarization,
    load_fullpol_slice,
    measure_rm,
)


POL_DIR = Path(__file__).resolve().parent
BABYSTEP_DIR = POL_DIR.parent
PIPELINE_DIR = BABYSTEP_DIR / "pipeline"
CAL_DIR = BABYSTEP_DIR / "cal"
DISPERSION_CONSTANT = 4_148_808.0  # ms MHz^2 pc^-1 cm^3
GAIN_REFERENCE_FREQ_MHZ = np.arange(1050.0, 1450.1, 50.0)
PIPELINE_VERSION = "2026.09.09.5"
FULLBAND_LIMITS_MHZ = (1000.0, 1500.0)


def _load_spanalysis_module():
    """Load the requested pipeline copy without colliding with cal/SPanalysis."""
    module_name = "_frb_pipeline_spanalysis_v2"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = PIPELINE_DIR / "SPanalysis_V2.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


SPANALYSIS = _load_spanalysis_module()


@dataclass(frozen=True)
class AnalysisConfig:
    """User-facing controls for detection, RM measurement, and output products."""

    detect_tdownsamp: int = 8
    detect_fdownsamp: int = 8
    offpulse_fraction: float = 0.20
    band_percentiles: tuple[float, float] = (0.05, 0.95)
    rm_range: tuple[float, float] = (-2000.0, 2000.0)
    rm_step: float = 1.0
    rm_mc_trials: int = 1000
    coherence_min: float = 0.7
    stokes_mapping: str = "q_flip"
    random_seed: int = 20260908
    noise_duration_s: float = 60.0
    minimum_off_samples: int = 32
    profile_band_method: str = "cdf_w90"
    # The zoomed profile spans the full toa_split component envelope plus this
    # fraction of the envelope width on each side (0.25 -> 150% total width).
    profile_zoom_padding_fraction: float = 0.25
    output_dir: str | Path | None = None
    save_figures: bool = True
    save_csv: bool = True

    def __post_init__(self) -> None:
        if self.detect_tdownsamp <= 0 or self.detect_fdownsamp <= 0:
            raise ValueError("Downsampling factors must be positive")
        if not 0 < self.offpulse_fraction <= 0.5:
            raise ValueError("offpulse_fraction must lie in (0, 0.5]")
        if self.stokes_mapping != "q_flip":
            raise ValueError("Production analysis requires stokes_mapping='q_flip'")
        low, high = self.band_percentiles
        if not 0 <= low < high <= 1:
            raise ValueError("Invalid band percentiles")
        if self.rm_mc_trials < 0:
            raise ValueError("rm_mc_trials cannot be negative")
        if self.profile_band_method not in {
            "gaussian_w90",
            "cdf_w90",
            "gaussian_w50",
            "cdf_w50",
            "fullband",
        }:
            raise ValueError("profile_band_method must name one of the five bands")
        if self.profile_zoom_padding_fraction < 0:
            raise ValueError("profile_zoom_padding_fraction cannot be negative")


@dataclass(frozen=True)
class CalibrationContext:
    noise_path: str
    noise_freq_MHz: np.ndarray
    noise_solution: NoiseSolution
    noise_i_on: np.ndarray
    noise_i_on_std: np.ndarray
    noise_i_off: np.ndarray
    noise_i_off_std: np.ndarray
    tcal_K: np.ndarray
    tcal_fractional_error: float
    tsys_on_K: np.ndarray
    tsys_on_err_K: np.ndarray
    tsys_off_K: np.ndarray
    tsys_off_err_K: np.ndarray
    valid: np.ndarray
    noise_phase: int
    samples_per_period: int
    noise_tsamp_s: float
    noise_duration_s: float
    gain_params_path: str
    source_ra: str | float
    source_dec: str | float
    beam: str
    obs_info: dict[str, Any]
    obs_mode: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ComponentWindow:
    component_id: str
    native_mask: np.ndarray
    downsample_indices: np.ndarray
    start_ms: float
    stop_ms: float
    peak_ms: float
    width_err_ms: float
    snr_peak: float
    snr_burst: float
    label: str


@dataclass(frozen=True)
class BandEstimate:
    method: str
    low_MHz: float
    high_MHz: float
    low_err_MHz: float
    high_err_MHz: float
    note: str
    bootstrap_edges_MHz: np.ndarray | None = field(
        default=None, repr=False, compare=False
    )
    gaussian_mu_MHz: float = np.nan
    gaussian_mu_err_MHz: float = np.nan
    gaussian_sigma_MHz: float = np.nan
    gaussian_sigma_err_MHz: float = np.nan
    snr_efficiency: float = np.nan
    freq_peak_MHz: float = np.nan


def _ensure_fullband_estimates(
    estimates: dict[str, list[BandEstimate]],
    components: Sequence[ComponentWindow],
) -> dict[str, list[BandEstimate]]:
    """Add the fixed 1000--1500 MHz measurement alongside fitted bands."""
    low, high = FULLBAND_LIMITS_MHZ
    for component in components:
        component_estimates = estimates.setdefault(component.component_id, [])
        if any(item.method == "fullband" for item in component_estimates):
            continue
        component_estimates.append(
            BandEstimate(
                method="fullband",
                low_MHz=low,
                high_MHz=high,
                low_err_MHz=0.0,
                high_err_MHz=0.0,
                note="FULLBAND_FIXED_1000_1500_MHZ",
            )
        )
    return estimates


@dataclass
class AnalysisRun:
    slice_path: str
    rows: list[dict[str, Any]]
    output_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PulseTableEntry:
    """One five-column row written by ``Table_Reduc.ipynb``."""

    mjd_topo: float
    toa_sff_s: float
    file_number: str
    toa_in_file_s: float
    dm_pc_cm3: float
    line_number: int


@dataclass(frozen=True)
class IndexedSlice:
    """A full-polarization NPZ uniquely paired with its pulse-table row."""

    path: Path
    pulse: PulseTableEntry


_FULLPOL_FILENAME_RE = re.compile(
    r"^(?P<date>20\d{6})_(?P<filenum>\d+)_toa"
    r"(?P<toa>[+-]?(?:\d+(?:\.\d*)?|\.\d+))s_.*?_DM"
    r"(?P<dm>[+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:_|$)"
)


def load_pulse_table(path: str | Path) -> list[PulseTableEntry]:
    """Read ``MJD, toa_sff, filenum, toa_in_file, DM`` without a header."""
    source = Path(path).expanduser().resolve()
    entries: list[PulseTableEntry] = []
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        for line_number, values in enumerate(csv.reader(handle), start=1):
            if not values or all(not item.strip() for item in values):
                continue
            if len(values) != 5:
                raise ValueError(
                    f"{source}:{line_number}: expected 5 comma-separated fields, "
                    f"found {len(values)}"
                )
            try:
                entries.append(
                    PulseTableEntry(
                        mjd_topo=float(values[0]),
                        toa_sff_s=float(values[1]),
                        file_number=str(values[2]).strip().zfill(4),
                        toa_in_file_s=float(values[3]),
                        dm_pc_cm3=float(values[4]),
                        line_number=line_number,
                    )
                )
            except ValueError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid pulse-table value"
                ) from exc
    if not entries:
        raise ValueError(f"Pulse table contains no data rows: {source}")
    return entries


def discover_indexed_slices(
    directory: str | Path,
    *,
    pattern: str = "*_fullpol.npz",
    pulse_table: str | Path | None = None,
    toa_tolerance_s: float = 5e-4,
    dm_tolerance: float = 0.1,
) -> list[IndexedSlice]:
    """Glob, validate, pair, and chronologically sort a date directory.

    Matching uses the FITS file number, the in-file TOA, and DM encoded in the
    NPZ filename.  The pulse table is an index/consistency check; high-precision
    scientific metadata continue to come from the NPZ itself.
    """
    root = Path(directory).expanduser().resolve()
    paths = list(root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files match {pattern!r} in {root}")
    if pulse_table is None:
        expected = root / f"pulse_{root.name}.txt"
        if not expected.exists():
            raise FileNotFoundError(
                f"Pulse table was not supplied and {expected.name} was not found"
            )
        pulse_table = expected
    entries = load_pulse_table(pulse_table)
    if len(paths) != len(entries):
        raise ValueError(
            f"NPZ/table row-count mismatch: {len(paths)} NPZ files versus "
            f"{len(entries)} pulse-table rows"
        )

    parsed_paths: list[tuple[Path, int, float, float]] = []
    for path in paths:
        match = _FULLPOL_FILENAME_RE.match(path.name)
        if match is None:
            raise ValueError(f"Cannot parse full-polarization filename: {path.name}")
        parsed_paths.append(
            (
                path,
                int(match.group("filenum")),
                float(match.group("toa")),
                float(match.group("dm")),
            )
        )
    parsed_paths.sort(key=lambda item: (item[1], item[2], item[0].name))

    unmatched = set(range(len(entries)))
    paired: list[IndexedSlice] = []
    for path, file_number, toa, dm in parsed_paths:
        candidates = [
            index
            for index in unmatched
            if int(entries[index].file_number) == file_number
            and abs(entries[index].toa_in_file_s - toa) <= toa_tolerance_s
            and abs(entries[index].dm_pc_cm3 - dm) <= dm_tolerance
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"{path.name}: expected one pulse-table match, found {len(candidates)}"
            )
        index = candidates[0]
        unmatched.remove(index)
        paired.append(IndexedSlice(path=path, pulse=entries[index]))
    if unmatched:
        missing_lines = [entries[index].line_number for index in sorted(unmatched)]
        raise ValueError(f"Unmatched pulse-table rows: {missing_lines}")
    return paired


class FullPolIntensityPulse(SPANALYSIS.Pulse):
    """In-memory adapter that reuses SPanalysis ``toa_split`` and ``cal_BW``."""

    def __init__(
        self,
        intensity: np.ndarray,
        time_ms: np.ndarray,
        freq_MHz: np.ndarray,
        masked_channels: np.ndarray,
        *,
        tdownsamp: int,
        fdownsamp: int,
        metadata: dict[str, Any],
        source_path: str | Path,
    ) -> None:
        array = np.asarray(intensity, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"Intensity must be [time,frequency], got {array.shape}")
        self._time_ms = np.asarray(time_ms, dtype=np.float64)
        self._freq_MHz = np.asarray(freq_MHz, dtype=np.float64)
        if array.shape != (self._time_ms.size, self._freq_MHz.size):
            raise ValueError("Intensity axes do not match")
        self.data = np.ma.masked_invalid(array)
        bad = np.asarray(masked_channels, dtype=int)
        bad = bad[(bad >= 0) & (bad < array.shape[1])]
        if bad.size:
            self.data[:, np.unique(bad)] = np.ma.masked
        self.Tdownsamp = int(tdownsamp)
        self.Fdownsamp = int(fdownsamp)
        self.tsamp = float(np.median(np.diff(self._time_ms))) / 1000.0
        self.fsamp = float(np.median(np.diff(self._freq_MHz)))
        self.Weff = 2.0
        self.toa = float(metadata.get("toa_corrected_s", metadata.get("toa_s", 0.0)))
        self.DM = float(metadata.get("dm", 0.0))
        source = Path(source_path)
        parts = source.stem.split("_")
        self.date = parts[0] if parts else "unknown"
        self.filenum = parts[1] if len(parts) > 1 else "0000"
        match = re.search(r"_B(\d+)", source.stem)
        self.BurstID = float(match.group(1)) if match else 0.0
        self.pulsename = source.name.replace(".npz", ".npy")
        self.PATH = str(source.parent) + "/"
        self.datatype = "frb"
        self.obsinfo = {}
        self.box = max(abs(float(self._time_ms[0])), abs(float(self._time_ms[-1])))

    def _trim_shape(self) -> tuple[int, int]:
        nt = self.data.shape[0] // self.Tdownsamp * self.Tdownsamp
        nf = self.data.shape[1] // self.Fdownsamp * self.Fdownsamp
        if nt == 0 or nf == 0:
            raise ValueError("Downsampling factors exceed slice dimensions")
        return nt, nf

    def get_profile(self):
        bandpass = np.ma.sum(self.data, axis=0).filled(np.nan)
        profile = np.ma.sum(self.data, axis=1).filled(0.0)
        return (
            self._freq_MHz.copy(),
            np.asarray(bandpass, dtype=float),
            self._time_ms.copy(),
            np.asarray(profile, dtype=float),
        )

    def downsamp_bpprof(self, Tdownsamp: int = 8, Fdownsamp: int = 8):
        del Tdownsamp, Fdownsamp
        nt, nf = self._trim_shape()
        data = self.data[:nt, :nf]
        profile = np.ma.sum(data, axis=1)
        bandpass = np.ma.sum(data, axis=0)
        down_profile = profile.reshape(-1, self.Tdownsamp).sum(axis=1).filled(0.0)
        down_width = self._time_ms[:nt].reshape(-1, self.Tdownsamp).mean(axis=1)
        down_bandpass = bandpass.reshape(-1, self.Fdownsamp).sum(axis=1).filled(np.nan)
        down_freq = self._freq_MHz[:nf].reshape(-1, self.Fdownsamp).mean(axis=1)
        return down_freq, down_bandpass, down_width, down_profile

    def downsamp_data(self):
        nt, nf = self._trim_shape()
        data = self.data[:nt, :nf]
        return data.reshape(
            nt // self.Tdownsamp,
            self.Tdownsamp,
            nf // self.Fdownsamp,
            self.Fdownsamp,
        ).mean(axis=(1, 3))


def _json_dict(value: np.ndarray) -> dict[str, Any]:
    return json.loads(str(value))


def _path_observation_date(path: str | Path) -> str | None:
    candidate = Path(path)
    if re.fullmatch(r"20\d{6}", candidate.parent.name):
        return candidate.parent.name
    if re.match(r"20\d{6}(?:_|$)", candidate.name):
        return candidate.name[:8]
    matches = re.findall(r"20\d{6}", str(candidate))
    return matches[-1] if matches else None


def _nearest_indices(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=float)
    source = np.asarray(source, dtype=float)
    if source.ndim != 1 or source.size == 0:
        raise ValueError("Source frequency grid is empty")
    order = np.argsort(source)
    sorted_source = source[order]
    pos = np.searchsorted(sorted_source, target)
    pos = np.clip(pos, 1, sorted_source.size - 1)
    left, right = pos - 1, pos
    choose_right = np.abs(sorted_source[right] - target) < np.abs(
        sorted_source[left] - target
    )
    return order[np.where(choose_right, right, left)]


def _load_tcal(
    tcal_path: str | Path,
    tcal_freq_path: str | Path,
    nchan: int,
) -> tuple[np.ndarray, np.ndarray]:
    # The observatory files are whitespace streams whose final line can have
    # fewer columns.  ``loadtxt`` rejects that harmless ragged line, whereas
    # FASTcal reads tokens; ``fromstring`` reproduces the token-stream format.
    tcal_flat = np.fromstring(Path(tcal_path).read_text(encoding="utf-8"), sep=" ")
    freq_flat = np.fromstring(Path(tcal_freq_path).read_text(encoding="utf-8"), sep=" ")
    if tcal_flat.size != freq_flat.size or tcal_flat.size % nchan:
        raise ValueError(
            "Tcal and frequency files must have equal lengths divisible by nchan; "
            f"got {tcal_flat.size}, {freq_flat.size}, nchan={nchan}"
        )
    # Reproduce FASTcal: its first high-resolution entry is explicitly masked.
    tcal_flat = tcal_flat.copy()
    freq_flat = freq_flat.copy()
    tcal_flat[0] = np.nan
    freq_flat[0] = np.nan
    samples = tcal_flat.size // nchan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return (
            np.nanmean(freq_flat.reshape(nchan, samples), axis=1),
            np.nanmean(tcal_flat.reshape(nchan, samples), axis=1),
        )


def _load_obs_info(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_calibration(
    noise_npz: str | Path,
    tcal_path: str | Path,
    tcal_freq_path: str | Path,
    *,
    tcal_fractional_error: float = 0.0,
    gain_params_path: str | Path = CAL_DIR / "fast_params.json",
    source_ra: str | float,
    source_dec: str | float,
    beam: str = "M01",
    obs_info_path: str | Path | None = None,
    obs_mode: str = "Tracking",
    coherence_min: float = 0.7,
    noise_duration_s: float = 60.0,
) -> CalibrationContext:
    """Prepare reusable noise-diode, Tcal, and Tsys arrays.

    Gain is evaluated later at each component MJD because its zenith angle is
    time dependent.  The large folded cube is released before this returns.
    """
    if tcal_fractional_error < 0:
        raise ValueError("tcal_fractional_error cannot be negative")
    noise_path = Path(noise_npz).expanduser().resolve()
    with np.load(noise_path, allow_pickle=False) as npz:
        folded = np.asarray(npz["folded_noise"], dtype=np.float64)
        freq = np.asarray(npz["freq_MHz"], dtype=np.float64)
        inherited_mask = (
            np.asarray(npz["mask"], dtype=int)
            if "mask" in npz
            else np.array([], dtype=int)
        )
        info = _json_dict(npz["info_json"]) if "info_json" in npz else {}
        basis = str(npz["polarization_basis"]) if "polarization_basis" in npz else str(
            info.get("output_pol_basis", "AABBCRCI")
        )
    if folded.ndim != 3 or folded.shape[1] != 4 or folded.shape[2] != freq.size:
        raise ValueError(f"Invalid folded-noise shape {folded.shape}")
    phase_split = int(info.get("noise_phase", folded.shape[0] // 2))
    if not 0 < phase_split < folded.shape[0]:
        raise ValueError(f"Invalid noise phase {phase_split}")
    v_sign = float(info.get("stokes_v_sign", 1.0))
    corr = _noise_as_correlations(folded, basis, v_sign)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        delta = np.nanmean(corr[:phase_split], axis=0) - np.nanmean(
            corr[phase_split:], axis=0
        )
    dAA, dBB, dCR, dCI = delta
    phase = np.arctan2(dCI, dCR)
    coherence = np.hypot(dCR, dCI) / np.sqrt(np.abs(dAA * dBB))

    if basis.upper() == "IQUV":
        folded_i = folded[:, 0, :]
    else:
        folded_i = folded[:, 0, :] + folded[:, 1, :]
    on = np.ma.masked_invalid(folded_i[:phase_split]).copy()
    off = np.ma.masked_invalid(folded_i[phase_split:]).copy()
    if on.shape[0]:
        on[0] = np.ma.masked
    if off.shape[0]:
        off[0] = np.ma.masked
    if inherited_mask.size:
        on[:, inherited_mask] = np.ma.masked
        off[:, inherited_mask] = np.ma.masked
    i_on = np.ma.mean(on, axis=0).filled(np.nan)
    i_on_std = np.ma.std(on, axis=0).filled(np.nan)
    i_off = np.ma.mean(off, axis=0).filled(np.nan)
    i_off_std = np.ma.std(off, axis=0).filled(np.nan)

    tcal_freq, tcal_native = _load_tcal(tcal_path, tcal_freq_path, freq.size)
    tcal_idx = _nearest_indices(freq, tcal_freq)
    tcal = tcal_native[tcal_idx]
    tcal_mismatch = np.abs(tcal_freq[tcal_idx] - freq)
    spacing = float(np.nanmedian(np.abs(np.diff(freq)))) if freq.size > 1 else 0.0
    within_tcal = (
        (freq >= np.nanmin(tcal_freq))
        & (freq <= np.nanmax(tcal_freq))
        & (tcal_mismatch <= max(spacing, 1e-6))
    )

    diode = i_on - i_off
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_on = i_on / diode
        ratio_off = i_off / diode
        # Deliberately reproduce FASTcal.get_Tsys_ND's legacy error formula.
        err_prop = np.sqrt(
            (i_on / diode**2) ** 2 * i_on_std**2
            + (i_off / diode**2) ** 2 * i_off_std**2
        )
        tsys_on = tcal * ratio_on
        tsys_off = tcal * ratio_off
        stat_err = tcal * err_prop
        tsys_on_err = np.sqrt(stat_err**2 + (tcal_fractional_error * tsys_on) ** 2)
        tsys_off_err = np.sqrt(stat_err**2 + (tcal_fractional_error * tsys_off) ** 2)

    inherited = np.isin(np.arange(freq.size), inherited_mask)
    valid = (
        ~inherited
        & within_tcal
        & np.isfinite(dAA)
        & np.isfinite(dBB)
        & np.isfinite(dCR)
        & np.isfinite(dCI)
        & np.isfinite(coherence)
        & (dAA > 0)
        & (dBB > 0)
        & (coherence >= coherence_min)
        & np.isfinite(tsys_on)
        & np.isfinite(tsys_off)
        & np.isfinite(tsys_on_err)
        & np.isfinite(tsys_off_err)
        & (diode > 0)
        & (tcal > 0)
    )
    solution = NoiseSolution(
        dAA=dAA,
        dBB=dBB,
        dCR=dCR,
        dCI=dCI,
        phase_rad=phase,
        coherence=coherence,
        valid=valid,
        metadata={
            "path": str(noise_path),
            "stored_basis": basis,
            "stored_v_sign": v_sign,
            "noise_phase": phase_split,
            "coherence_min": coherence_min,
            "valid_channels": int(np.count_nonzero(valid)),
        },
    )
    samples_per_period = int(info.get("samples_per_period", folded.shape[0]))
    noise_tsamp = float(info.get("tsamp_s", 0.201326592 / samples_per_period))
    metadata = {
        **info,
        "tcal_path": str(Path(tcal_path).expanduser().resolve()),
        "tcal_freq_path": str(Path(tcal_freq_path).expanduser().resolve()),
        "tcal_fractional_error": float(tcal_fractional_error),
        "gain_params_path": str(Path(gain_params_path).expanduser().resolve()),
        "source_ra": str(source_ra),
        "source_dec": str(source_dec),
        "beam": beam,
        "tsys_error_mode": "FASTcal.get_Tsys_ND legacy + optional Tcal fraction",
    }
    del folded, corr
    return CalibrationContext(
        noise_path=str(noise_path),
        noise_freq_MHz=freq,
        noise_solution=solution,
        noise_i_on=i_on,
        noise_i_on_std=i_on_std,
        noise_i_off=i_off,
        noise_i_off_std=i_off_std,
        tcal_K=tcal,
        tcal_fractional_error=float(tcal_fractional_error),
        tsys_on_K=tsys_on,
        tsys_on_err_K=tsys_on_err,
        tsys_off_K=tsys_off,
        tsys_off_err_K=tsys_off_err,
        valid=valid,
        noise_phase=phase_split,
        samples_per_period=samples_per_period,
        noise_tsamp_s=noise_tsamp,
        noise_duration_s=float(noise_duration_s),
        gain_params_path=str(Path(gain_params_path).expanduser().resolve()),
        source_ra=source_ra,
        source_dec=source_dec,
        beam=str(beam),
        obs_info=_load_obs_info(obs_info_path),
        obs_mode=str(obs_mode),
        metadata=metadata,
    )


def save_calibration_cache(
    calibration: CalibrationContext, path: str | Path
) -> Path:
    """Save the reusable noise/Tcal/Tsys solution without pickled objects."""
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_metadata = {
        "pipeline_version": PIPELINE_VERSION,
        "noise_path": calibration.noise_path,
        "noise_solution_metadata": calibration.noise_solution.metadata,
        "noise_phase": calibration.noise_phase,
        "samples_per_period": calibration.samples_per_period,
        "noise_tsamp_s": calibration.noise_tsamp_s,
        "noise_duration_s": calibration.noise_duration_s,
        "gain_params_path": calibration.gain_params_path,
        "source_ra": str(calibration.source_ra),
        "source_dec": str(calibration.source_dec),
        "beam": calibration.beam,
        "obs_mode": calibration.obs_mode,
        "metadata": calibration.metadata,
    }
    np.savez_compressed(
        output,
        noise_freq_MHz=calibration.noise_freq_MHz,
        dAA=calibration.noise_solution.dAA,
        dBB=calibration.noise_solution.dBB,
        dCR=calibration.noise_solution.dCR,
        dCI=calibration.noise_solution.dCI,
        phase_rad=calibration.noise_solution.phase_rad,
        coherence=calibration.noise_solution.coherence,
        valid=calibration.valid,
        noise_i_on=calibration.noise_i_on,
        noise_i_on_std=calibration.noise_i_on_std,
        noise_i_off=calibration.noise_i_off,
        noise_i_off_std=calibration.noise_i_off_std,
        tcal_K=calibration.tcal_K,
        tcal_fractional_error=np.asarray(calibration.tcal_fractional_error),
        tsys_on_K=calibration.tsys_on_K,
        tsys_on_err_K=calibration.tsys_on_err_K,
        tsys_off_K=calibration.tsys_off_K,
        tsys_off_err_K=calibration.tsys_off_err_K,
        cache_metadata_json=np.asarray(
            json.dumps(_jsonable(cache_metadata), ensure_ascii=False)
        ),
    )
    return output


def load_calibration_cache(
    path: str | Path,
    *,
    obs_info_path: str | Path | None = None,
) -> CalibrationContext:
    """Restore a cache written by :func:`save_calibration_cache`."""
    cache_path = Path(path).expanduser().resolve()
    with np.load(cache_path, allow_pickle=False) as npz:
        metadata = json.loads(str(npz["cache_metadata_json"].item()))
        arrays = {name: np.asarray(npz[name]) for name in npz.files if name != "cache_metadata_json"}
    valid = arrays["valid"].astype(bool)
    solution = NoiseSolution(
        dAA=arrays["dAA"],
        dBB=arrays["dBB"],
        dCR=arrays["dCR"],
        dCI=arrays["dCI"],
        phase_rad=arrays["phase_rad"],
        coherence=arrays["coherence"],
        valid=valid,
        metadata=metadata.get("noise_solution_metadata", {}),
    )
    return CalibrationContext(
        noise_path=metadata["noise_path"],
        noise_freq_MHz=arrays["noise_freq_MHz"],
        noise_solution=solution,
        noise_i_on=arrays["noise_i_on"],
        noise_i_on_std=arrays["noise_i_on_std"],
        noise_i_off=arrays["noise_i_off"],
        noise_i_off_std=arrays["noise_i_off_std"],
        tcal_K=arrays["tcal_K"],
        tcal_fractional_error=float(arrays["tcal_fractional_error"]),
        tsys_on_K=arrays["tsys_on_K"],
        tsys_on_err_K=arrays["tsys_on_err_K"],
        tsys_off_K=arrays["tsys_off_K"],
        tsys_off_err_K=arrays["tsys_off_err_K"],
        valid=valid,
        noise_phase=int(metadata["noise_phase"]),
        samples_per_period=int(metadata["samples_per_period"]),
        noise_tsamp_s=float(metadata["noise_tsamp_s"]),
        noise_duration_s=float(metadata["noise_duration_s"]),
        gain_params_path=metadata["gain_params_path"],
        source_ra=metadata["source_ra"],
        source_dec=metadata["source_dec"],
        beam=metadata["beam"],
        obs_info=_load_obs_info(obs_info_path),
        obs_mode=metadata["obs_mode"],
        metadata=metadata.get("metadata", {}),
    )


def compute_fast_gain(
    za_deg: float,
    *,
    beam: str,
    gain_params_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce FASTcal.get_gain central values and legacy linear errors."""
    with Path(gain_params_path).open("r", encoding="utf-8") as handle:
        params = json.load(handle)
    beam_data = params.get(beam)
    if not beam_data:
        raise ValueError(f"GAIN_UNAVAILABLE: no gain coefficients for beam {beam}")
    frequencies = np.array(sorted(float(k) for k in beam_data if str(k).isdigit()))
    gains, errors = [], []
    za0, g0 = 26.4, 25.6
    for frequency in frequencies:
        p = beam_data[str(int(frequency))]
        a, b, c = float(p["A"]), float(p["B"]), float(p["C"])
        ae, be, ce = float(p["A_err"]), float(p["B_err"]), float(p["C_err"])
        if za_deg < za0:
            eta = a * za_deg + b
            eta_err = ae * za_deg + be
        else:
            eta = c * za_deg + b + (a - c) * za0
            eta_err = ce * za_deg + be + (ae - ce) * za0
        gains.append(g0 * eta)
        errors.append(g0 * eta_err)
    return frequencies, np.asarray(gains), np.asarray(errors)


def _fastcal_get_za(
    ra: str | float, dec: str | float, mjd: float
) -> tuple[float, str]:
    """Use FASTcal.get_ZA, with an Astropy fallback when PyEphem is absent."""
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    if str(CAL_DIR) not in sys.path:
        sys.path.insert(1, str(CAL_DIR))
    try:
        from FASTcal import get_ZA  # type: ignore

        return float(get_ZA(ra, dec, mjd)), "FASTcal.get_ZA"
    except (ImportError, ModuleNotFoundError):
        from astropy import units as u
        from astropy.coordinates import AltAz, EarthLocation, SkyCoord
        from astropy.time import Time

        try:
            coord = SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
        except (TypeError, ValueError):
            coord = SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg), frame="icrs")
        fast = EarthLocation.from_geodetic(
            lon=106.8609444 * u.deg,
            lat=25.652939 * u.deg,
            height=1110.0288 * u.m,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            altitude = coord.transform_to(
                AltAz(obstime=Time(mjd, format="mjd", scale="utc"), location=fast)
            ).alt.deg
        return float(90.0 - altitude), "astropy.AltAz fallback"


def _science_view(
    context: CalibrationContext,
    freq_MHz: np.ndarray,
) -> dict[str, Any]:
    idx = _nearest_indices(freq_MHz, context.noise_freq_MHz)
    mismatch = np.abs(context.noise_freq_MHz[idx] - freq_MHz)
    spacing = float(np.nanmedian(np.abs(np.diff(freq_MHz)))) if freq_MHz.size > 1 else 0.0
    matched = mismatch <= max(0.25 * spacing, 1e-5)
    solution = NoiseSolution(
        dAA=context.noise_solution.dAA[idx],
        dBB=context.noise_solution.dBB[idx],
        dCR=context.noise_solution.dCR[idx],
        dCI=context.noise_solution.dCI[idx],
        phase_rad=context.noise_solution.phase_rad[idx],
        coherence=context.noise_solution.coherence[idx],
        valid=context.noise_solution.valid[idx] & matched,
        metadata={**context.noise_solution.metadata, "frequency_matching": "nearest value"},
    )
    return {
        "indices": idx,
        "noise_solution": solution,
        "valid": context.valid[idx] & matched,
        "i_on": context.noise_i_on[idx],
        "i_on_std": context.noise_i_on_std[idx],
        "i_off": context.noise_i_off[idx],
        "i_off_std": context.noise_i_off_std[idx],
        "tcal": context.tcal_K[idx],
        "tsys_on": context.tsys_on_K[idx],
        "tsys_on_err": context.tsys_on_err_K[idx],
        "tsys_off": context.tsys_off_K[idx],
        "tsys_off_err": context.tsys_off_err_K[idx],
    }


def _pulse_mjd(sliced: SliceData) -> float:
    meta = sliced.metadata
    if np.isfinite(float(meta.get("pulse_mjd", np.nan))):
        return float(meta["pulse_mjd"])
    start = float(meta.get("start_mjd", np.nan))
    toa = float(meta.get("toa_corrected_s", meta.get("toa_s", np.nan)))
    if not np.isfinite(start) or not np.isfinite(toa):
        raise ValueError("Slice metadata has neither pulse_mjd nor start_mjd/toa")
    return start + toa / 86400.0


def _barycentric_mjd_at_1500(
    topocentric_mjd: float,
    ra: str | float,
    dec: str | float,
) -> tuple[float, str]:
    """Return the FAST barycentric arrival MJD for a 1500-MHz-referenced TOA.

    The slice TOA is already dedispersed to its reference frequency.  This
    function therefore applies only the observatory-to-solar-system-barycentre
    light-time correction (plus the UTC-to-TDB timescale conversion), matching
    the meaning of the legacy ``MJDbary@1500`` catalogue column.
    """
    try:
        from astropy import units as u
        from astropy.coordinates import EarthLocation, SkyCoord
        from astropy.time import Time
        from astropy.utils import iers

        iers.conf.auto_download = False
        # Reproducible offline reduction: use the bundled predictive table
        # instead of making catalogue generation depend on network freshness.
        iers.conf.auto_max_age = None
        try:
            coordinate = SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
        except (TypeError, ValueError):
            coordinate = SkyCoord(
                str(ra), str(dec), unit=(u.hourangle, u.deg), frame="icrs"
            )
        fast = EarthLocation.from_geodetic(
            lon=106.8609444 * u.deg,
            lat=25.652939 * u.deg,
            height=1110.0288 * u.m,
        )
        epoch = Time(topocentric_mjd, format="mjd", scale="utc", location=fast)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            correction = epoch.light_travel_time(coordinate, kind="barycentric")
        return float((epoch.tdb + correction).mjd), "astropy barycentric"
    except Exception as exc:
        return np.nan, f"BARYCENTRIC_UNAVAILABLE: {exc}"


def _observation_start_mjd(
    sliced: SliceData,
    context: CalibrationContext,
) -> float | None:
    date = Path(str(sliced.metadata.get("fits_path", ""))).name[:8]
    if not date.isdigit():
        date = Path(str(sliced.metadata.get("fits_path", ""))).parent.name
    entries = context.obs_info.get(date, []) if date else []
    pulse_mjd = _pulse_mjd(sliced)
    candidates = []
    for entry in entries:
        if str(entry.get("ObsMode", "")).lower() != context.obs_mode.lower():
            continue
        start = float(entry.get("MJD_start", np.nan))
        duration = float(entry.get("Integration_sec", np.inf))
        if np.isfinite(start) and start <= pulse_mjd <= start + duration / 86400.0:
            candidates.append(start)
    return max(candidates) if candidates else None


def _noise_phase_map(
    sliced: SliceData,
    context: CalibrationContext,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    start_mjd = _observation_start_mjd(sliced, context)
    shape = (sliced.time_ms.size, sliced.freq_MHz.size)
    if start_mjd is None:
        empty = np.zeros(shape, dtype=bool)
        return empty, empty.copy(), None
    elapsed = (_pulse_mjd(sliced) - start_mjd) * 86400.0
    dm = float(sliced.metadata.get("dm", 0.0))
    ref = float(sliced.metadata.get("dedispersion_reference_MHz", np.nanmax(sliced.freq_MHz)))
    delay_s = DISPERSION_CONSTANT * dm * (
        1.0 / sliced.freq_MHz**2 - 1.0 / ref**2
    ) / 1000.0
    raw_time = (
        elapsed
        + sliced.time_ms[:, None] / 1000.0
        + delay_s[None, :]
    )
    sample_index = np.rint(raw_time / context.noise_tsamp_s).astype(np.int64)
    phase = sample_index % context.samples_per_period
    active = (raw_time >= 0) & (raw_time <= context.noise_duration_s)
    return active & (phase < context.noise_phase), active, float(elapsed)


def _choose_offpulse_mask(
    profile: np.ndarray,
    all_on_mask: np.ndarray,
    *,
    fraction: float,
    minimum: int,
) -> tuple[np.ndarray, str]:
    n = profile.size
    count = max(1, int(n * fraction))
    candidates = [
        ("head", np.arange(0, count)),
        ("tail", np.arange(n - count, n)),
    ]
    ranked: list[tuple[float, str, np.ndarray]] = []
    for name, idx in candidates:
        idx = idx[~all_on_mask[idx]]
        spread = float(np.nanstd(profile[idx])) if idx.size else np.inf
        ranked.append((spread, name, idx))
    ranked.sort(key=lambda item: item[0])
    for _, name, idx in ranked:
        if idx.size >= minimum:
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            return mask, name
    raise ValueError(
        "Neither quiet 20% edge supplies enough off-pulse samples; "
        "provide a longer slice or a manual off-pulse window"
    )


def _detect_components(
    sliced: SliceData,
    intensity_for_detection: np.ndarray,
    masked_channels: np.ndarray,
    config: AnalysisConfig,
    source_path: str | Path,
) -> tuple[FullPolIntensityPulse, list[ComponentWindow], np.ndarray, str]:
    pulse = FullPolIntensityPulse(
        intensity_for_detection,
        sliced.time_ms,
        sliced.freq_MHz,
        masked_channels,
        tdownsamp=config.detect_tdownsamp,
        fdownsamp=config.detect_fdownsamp,
        metadata=sliced.metadata,
        source_path=source_path,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pulse.toa_split()
    _, pulse_list, _, labels, snr_peak, snr_burst = pulse.split_toas
    _, _, down_time, down_profile = pulse.downsamp_bpprof()
    native_profile = np.nansum(intensity_for_detection[:, ~np.isin(
        np.arange(sliced.freq_MHz.size), masked_channels
    )], axis=1)
    components: list[ComponentWindow] = []
    for index, item in enumerate(pulse_list):
        ds_idx = np.unique(np.asarray(item[:, 0], dtype=int))
        ds_idx = ds_idx[(ds_idx >= 0) & (ds_idx < down_time.size)]
        if not ds_idx.size:
            continue
        start = int(ds_idx.min() * config.detect_tdownsamp)
        stop = min(
            int((ds_idx.max() + 1) * config.detect_tdownsamp),
            sliced.time_ms.size,
        )
        mask = np.zeros(sliced.time_ms.size, dtype=bool)
        mask[start:stop] = True
        peak_index = start + int(np.nanargmax(native_profile[start:stop]))
        label = str(labels[index]) if index < len(labels) else "S"
        components.append(
            ComponentWindow(
                component_id=f"P{index + 1:02d}",
                native_mask=mask,
                downsample_indices=ds_idx,
                start_ms=float(sliced.time_ms[start]),
                stop_ms=float(sliced.time_ms[stop - 1]),
                peak_ms=float(sliced.time_ms[peak_index]),
                width_err_ms=float(pulse.pulse_width_list[index][1])
                * pulse.tsamp
                * pulse.Tdownsamp
                * 1000.0,
                snr_peak=float(snr_peak[index]),
                snr_burst=float(snr_burst[index]),
                label=label,
            )
        )
    if not components:
        raise RuntimeError("toa_split returned no usable component")
    # toa_split can return overlapping Gaussian groups for a complex pulse.
    # They are not independent burst windows and would double-count samples.
    # Merge only actual overlaps; separated components remain separate pulses.
    components.sort(key=lambda item: item.start_ms)
    merged: list[ComponentWindow] = []
    for component in components:
        if merged and np.any(merged[-1].native_mask & component.native_mask):
            previous = merged.pop()
            mask = previous.native_mask | component.native_mask
            ds_idx = np.unique(
                np.concatenate((previous.downsample_indices, component.downsample_indices))
            )
            native_idx = np.where(mask)[0]
            peak_index = int(native_idx[np.nanargmax(native_profile[native_idx])])
            merged.append(
                ComponentWindow(
                    component_id="",
                    native_mask=mask,
                    downsample_indices=ds_idx,
                    start_ms=float(sliced.time_ms[native_idx[0]]),
                    stop_ms=float(sliced.time_ms[native_idx[-1]]),
                    peak_ms=float(sliced.time_ms[peak_index]),
                    width_err_ms=float(
                        math.hypot(previous.width_err_ms, component.width_err_ms)
                    ),
                    snr_peak=max(previous.snr_peak, component.snr_peak),
                    snr_burst=previous.snr_burst + component.snr_burst,
                    label="C",
                )
            )
        else:
            merged.append(component)
    components = [
        ComponentWindow(
            component_id=f"P{index + 1:02d}",
            native_mask=item.native_mask,
            downsample_indices=item.downsample_indices,
            start_ms=item.start_ms,
            stop_ms=item.stop_ms,
            peak_ms=item.peak_ms,
            width_err_ms=item.width_err_ms,
            snr_peak=item.snr_peak,
            snr_burst=item.snr_burst,
            label=item.label,
        )
        for index, item in enumerate(merged)
    ]
    all_mask = np.logical_or.reduce([component.native_mask for component in components])
    all_ds = np.unique(np.concatenate([c.downsample_indices for c in components]))
    peak_native = int(np.nanargmax(np.where(all_mask, native_profile, -np.inf)))
    components.append(
        ComponentWindow(
            component_id="ALL",
            native_mask=all_mask,
            downsample_indices=all_ds,
            start_ms=float(sliced.time_ms[np.where(all_mask)[0][0]]),
            stop_ms=float(sliced.time_ms[np.where(all_mask)[0][-1]]),
            peak_ms=float(sliced.time_ms[peak_native]),
            width_err_ms=float(
                math.sqrt(sum(c.width_err_ms**2 for c in components))
            ),
            snr_peak=float(max(c.snr_peak for c in components)),
            snr_burst=float(sum(c.snr_burst for c in components)),
            label="ALL",
        )
    )
    off_mask, side = _choose_offpulse_mask(
        native_profile,
        all_mask,
        fraction=config.offpulse_fraction,
        minimum=config.minimum_off_samples,
    )
    return pulse, components, off_mask, side


def _band_estimates(
    pulse: FullPolIntensityPulse,
    components: Sequence[ComponentWindow],
    config: AnalysisConfig,
) -> dict[str, list[BandEstimate]]:
    """Measure Gaussian/CDF W90 and W50 for the normalised component list.

    ``toa_split`` may return two statistically significant Gaussian fits whose
    +/-3-sigma windows overlap.  Those fits describe one physical component in
    the production catalogue and are merged by :func:`_detect_components`.
    Consequently the arrays populated by ``Pulse.cal_BW`` cannot safely be
    indexed with the post-merge component number.  We still execute ``cal_BW``
    (and therefore exercise the same SPanalysis implementation), then repeat
    its public band estimator on the exact merged/ALL time masks.
    """
    percentile_sets = [
        ("w90", config.band_percentiles),
        ("w50", (0.25, 0.75)),
    ]
    for width_index, (_, (low_p, high_p)) in enumerate(percentile_sets):
        state = np.random.get_state()
        try:
            last_error: Exception | None = None
            for attempt in range(25):
                np.random.seed(config.random_seed + width_index * 1000 + attempt)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pulse.cal_BW(low_p, high_p)
                    last_error = None
                    break
                except Exception as exc:
                    # SPanalysis' bootstrap occasionally draws a degenerate
                    # curve_fit sample; mirror its scheduling notebook retry.
                    last_error = exc
            if last_error is not None:
                raise last_error
        finally:
            np.random.set_state(state)

    fallback = _fallback_band_estimates(pulse, components, config)
    output: dict[str, list[BandEstimate]] = {}
    freq, _, _, _ = pulse.downsamp_bpprof()
    data = np.ma.asarray(pulse.downsamp_data(), dtype=float)
    profile = np.ma.sum(data, axis=1).filled(0.0)
    _, _, side = pulse.find_coldsky(profile)
    count = max(1, int(profile.size * config.offpulse_fraction))
    baseline_rows = data[:count] if side < 0.5 else data[-count:]
    baseline = np.ma.mean(baseline_rows, axis=0)
    std = np.ma.std(baseline_rows, axis=0)
    valid_std = np.isfinite(std) & (std > 0)

    for component_index, component in enumerate(components):
        bp = np.ma.mean(data[component.downsample_indices] - baseline, axis=0)
        bp = np.ma.divide(bp, std)
        bp = np.ma.masked_where(~valid_std, bp)
        freq_valid = np.asarray(freq[~np.ma.getmaskarray(bp)], dtype=float)
        bp_valid = np.asarray(np.ma.compressed(bp), dtype=float)
        finite = np.isfinite(freq_valid) & np.isfinite(bp_valid)
        freq_valid = freq_valid[finite]
        bp_valid = bp_valid[finite]
        if freq_valid.size < 8:
            output[component.component_id] = fallback[component.component_id]
            continue
        output[component.component_id] = []
        for width_index, (width_name, (low_p, high_p)) in enumerate(percentile_sets):
            factor = math.sqrt(
                2.0 * math.log(1.0 / (1.0 - (high_p - low_p)))
            )
            try:
                measured = pulse.freq_range_cdf_unified(
                    freq_valid.copy(), bp_valid.copy(), component.snr_burst, low_p, high_p
                )
                (mu, sigma), (low_c, high_c), note = measured[:3]
                snr_gaussian, snr_cdf = measured[-2:]
                bootstrap = None
                for attempt in range(10):
                    state = np.random.get_state()
                    np.random.seed(
                        config.random_seed
                        + 100 * (component_index + 1)
                        + 1000 * width_index
                        + attempt
                    )
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            bootstrap = pulse.boostrap(
                                freq_valid,
                                bp_valid,
                                component.snr_burst,
                                low_p,
                                high_p,
                            )
                        break
                    except Exception:
                        bootstrap = None
                    finally:
                        np.random.set_state(state)
                if not bootstrap:
                    raise RuntimeError("SPanalysis bandwidth bootstrap failed")

                gerr = np.nanstd(np.asarray([item[0] for item in bootstrap]), axis=0)
                cerr = np.nanstd(np.asarray([item[1] for item in bootstrap]), axis=0)
                edge_err = float(math.hypot(gerr[0], factor * gerr[1]))
                freq_peak = float(freq_valid[int(np.nanargmax(bp_valid))])
                gaussian_bootstrap = np.asarray(
                    [
                        [
                            item[0][0] - factor * item[0][1],
                            item[0][0] + factor * item[0][1],
                        ]
                        for item in bootstrap
                    ],
                    dtype=float,
                )
                cdf_bootstrap = np.asarray([item[1] for item in bootstrap], dtype=float)
                estimates = [
                    BandEstimate(
                        method=f"gaussian_{width_name}",
                        low_MHz=float(mu - factor * sigma),
                        high_MHz=float(mu + factor * sigma),
                        low_err_MHz=edge_err,
                        high_err_MHz=edge_err,
                        note="Gaussian",
                        bootstrap_edges_MHz=gaussian_bootstrap,
                        gaussian_mu_MHz=float(mu),
                        gaussian_mu_err_MHz=float(gerr[0]),
                        gaussian_sigma_MHz=float(sigma),
                        gaussian_sigma_err_MHz=float(gerr[1]),
                        snr_efficiency=float(snr_gaussian),
                        freq_peak_MHz=freq_peak,
                    ),
                    BandEstimate(
                        method=f"cdf_{width_name}",
                        low_MHz=float(low_c),
                        high_MHz=float(high_c),
                        low_err_MHz=float(cerr[0]),
                        high_err_MHz=float(cerr[1]),
                        note=str(note),
                        bootstrap_edges_MHz=cdf_bootstrap,
                        gaussian_mu_MHz=float(mu),
                        gaussian_mu_err_MHz=float(gerr[0]),
                        gaussian_sigma_MHz=float(sigma),
                        gaussian_sigma_err_MHz=float(gerr[1]),
                        snr_efficiency=float(snr_cdf),
                        freq_peak_MHz=freq_peak,
                    ),
                ]
                channel_spacing = float(np.nanmedian(np.abs(np.diff(freq_valid))))
                if not all(
                    np.isfinite([item.low_MHz, item.high_MHz]).all()
                    and abs(item.high_MHz - item.low_MHz) >= 2.0 * channel_spacing
                    for item in estimates
                ):
                    raise ValueError("non-finite or degenerate bandwidth estimate")
                output[component.component_id].extend(estimates)
            except Exception:
                wanted = {f"gaussian_{width_name}", f"cdf_{width_name}"}
                output[component.component_id].extend(
                    item for item in fallback[component.component_id] if item.method in wanted
                )
    return _ensure_fullband_estimates(output, components)


def _fallback_band_estimates(
    pulse: FullPolIntensityPulse,
    components: Sequence[ComponentWindow],
    config: AnalysisConfig,
) -> dict[str, list[BandEstimate]]:
    """Deterministic positive-power fallback when SPanalysis bootstrap fails."""
    freq, _, _, _ = pulse.downsamp_bpprof()
    data = np.ma.asarray(pulse.downsamp_data(), dtype=float)
    profile = np.ma.sum(data, axis=1).filled(0.0)
    _, _, side = pulse.find_coldsky(profile)
    count = max(1, int(profile.size * config.offpulse_fraction))
    baseline_rows = data[:count] if side < 0.5 else data[-count:]
    baseline = np.ma.mean(baseline_rows, axis=0)
    result: dict[str, list[BandEstimate]] = {}
    channel_spacing = float(np.nanmedian(np.abs(np.diff(freq))))
    minimum_span = max(2.0 * channel_spacing, np.finfo(float).eps)
    freq_min, freq_max = float(np.nanmin(freq)), float(np.nanmax(freq))
    for component in components:
        power = np.ma.mean(data[component.downsample_indices] - baseline, axis=0)
        power = np.ma.filled(power, 0.0)
        power = np.maximum(power - np.nanmedian(power), 0.0)
        has_power = np.any(np.isfinite(power)) and np.nansum(power) > 0
        if has_power:
            power = np.nan_to_num(power, nan=0.0)
            mu = float(np.sum(freq * power) / np.sum(power))
            sigma = float(np.sqrt(np.sum(power * (freq - mu) ** 2) / np.sum(power)))
            freq_peak = float(freq[int(np.nanargmax(power))])
        else:
            mu, sigma = 0.5 * (freq_min + freq_max), (freq_max - freq_min) / 4.0
            freq_peak = mu
        result[component.component_id] = []
        for width_name, (low_p, high_p) in (
            ("w90", config.band_percentiles),
            ("w50", (0.25, 0.75)),
        ):
            factor = math.sqrt(
                2.0 * math.log(1.0 / (1.0 - (high_p - low_p)))
            )
            if has_power:
                cdf = np.cumsum(power) / np.sum(power)
                lo = float(freq[int(np.argmin(np.abs(cdf - low_p)))])
                hi = float(freq[int(np.argmin(np.abs(cdf - high_p)))])
            else:
                lo, hi = freq_min, freq_max
            lo, hi = sorted((lo, hi))
            if hi - lo < minimum_span:
                center = float(freq[int(np.nanargmax(power))]) if has_power else mu
                lo = max(freq_min, center - minimum_span)
                hi = min(freq_max, center + minimum_span)
            gaussian_lo, gaussian_hi = sorted((mu - factor * sigma, mu + factor * sigma))
            if gaussian_hi - gaussian_lo < minimum_span:
                gaussian_lo = max(freq_min, mu - minimum_span)
                gaussian_hi = min(freq_max, mu + minimum_span)
            result[component.component_id].extend(
                [
                    BandEstimate(
                        method=f"gaussian_{width_name}",
                        low_MHz=gaussian_lo,
                        high_MHz=gaussian_hi,
                        low_err_MHz=0.0,
                        high_err_MHz=0.0,
                        note="BAND_FALLBACK",
                        gaussian_mu_MHz=mu,
                        gaussian_mu_err_MHz=0.0,
                        gaussian_sigma_MHz=sigma,
                        gaussian_sigma_err_MHz=0.0,
                        snr_efficiency=float(
                            np.nansum(power[(freq >= gaussian_lo) & (freq <= gaussian_hi)])
                            / math.sqrt(max(1, np.count_nonzero((freq >= gaussian_lo) & (freq <= gaussian_hi))))
                        ),
                        freq_peak_MHz=freq_peak,
                    ),
                    BandEstimate(
                        method=f"cdf_{width_name}",
                        low_MHz=lo,
                        high_MHz=hi,
                        low_err_MHz=0.0,
                        high_err_MHz=0.0,
                        note="BAND_FALLBACK",
                        gaussian_mu_MHz=mu,
                        gaussian_mu_err_MHz=0.0,
                        gaussian_sigma_MHz=sigma,
                        gaussian_sigma_err_MHz=0.0,
                        snr_efficiency=float(
                            np.nansum(power[(freq >= lo) & (freq <= hi)])
                            / math.sqrt(max(1, np.count_nonzero((freq >= lo) & (freq <= hi))))
                        ),
                        freq_peak_MHz=freq_peak,
                    ),
                ]
            )
    return _ensure_fullband_estimates(result, components)


def _adaptive_rm(
    stokes: np.ndarray,
    freq_MHz: np.ndarray,
    on_mask: np.ndarray,
    config: AnalysisConfig,
):
    low, high = config.rm_range
    for _ in range(5):
        result = measure_rm(
            stokes,
            freq_MHz,
            on_mask,
            rm_min=low,
            rm_max=high,
            rm_step=config.rm_step,
            method="time_resolved",
        )
        peak = int(np.nanargmax(result.score))
        if 2 <= peak <= result.score.size - 3:
            return result
        span = high - low
        low -= span / 2.0
        high += span / 2.0
    return result


def _downsample_stokes(
    stokes: np.ndarray,
    freq_MHz: np.ndarray,
    time_ms: np.ndarray,
    td: int,
    fd: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nt = stokes.shape[0] // td * td
    nf = stokes.shape[2] // fd * fd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        down = np.nanmean(
            stokes[:nt, :, :nf].reshape(nt // td, td, 4, nf // fd, fd),
            axis=(1, 4),
        )
    return (
        down,
        freq_MHz[:nf].reshape(-1, fd).mean(axis=1),
        time_ms[:nt].reshape(-1, td).mean(axis=1),
    )


def _mc_rm_uncertainty(
    stokes: np.ndarray,
    freq_MHz: np.ndarray,
    on_mask: np.ndarray,
    off_mask: np.ndarray,
    time_ms: np.ndarray,
    time_width_err_ms: float,
    band: BandEstimate,
    rm_best: float,
    config: AnalysisConfig,
) -> tuple[float, float, int]:
    if config.rm_mc_trials == 0:
        return np.nan, np.nan, 0
    p_all = stokes[:, 1, :] + 1j * stokes[:, 2, :]
    p_on = p_all[on_mask]
    if p_on.size == 0 or np.count_nonzero(off_mask) < 2:
        return np.nan, np.nan, 0
    off_indices = np.where(off_mask)[0]
    split_at = np.where(np.diff(off_indices) != 1)[0] + 1
    off_segments = [part for part in np.split(off_indices, split_at) if part.size >= 2]
    if not off_segments:
        # The uncertainty contract requires an equal-length, contiguous block
        # from the selected one-sided off-pulse region; do not silently turn
        # short off-pulse data into independent replacement draws.
        return np.nan, np.nan, 0
    rng = np.random.default_rng(config.random_seed)
    values: list[float] = []
    on_indices = np.where(on_mask)[0]
    on_split_at = np.where(np.diff(on_indices) != 1)[0] + 1
    on_segments = [part for part in np.split(on_indices, on_split_at) if part.size]
    dt_ms = float(np.nanmedian(np.diff(time_ms)))
    edge_sigma_bins = (
        max(float(time_width_err_ms), 0.0) / math.sqrt(2.0) / dt_ms
        if dt_ms > 0
        else 0.0
    )
    for _ in range(config.rm_mc_trials):
        trial_on = np.zeros(on_mask.size, dtype=bool)
        for segment in on_segments:
            left = int(segment[0])
            right = int(segment[-1])
            if edge_sigma_bins:
                left += int(np.rint(rng.normal(0.0, edge_sigma_bins)))
                right += int(np.rint(rng.normal(0.0, edge_sigma_bins)))
            left = min(max(left, 0), on_mask.size - 1)
            right = min(max(right, 0), on_mask.size - 1)
            if right < left:
                left, right = right, left
            trial_on[left : right + 1] = True
        trial_indices = np.where(trial_on)[0]
        if trial_indices.size < 1:
            continue
        bootstrap_edges = band.bootstrap_edges_MHz
        if bootstrap_edges is not None and len(bootstrap_edges):
            lo, hi = np.asarray(
                bootstrap_edges[rng.integers(0, len(bootstrap_edges))], dtype=float
            )
        else:
            lo = rng.normal(band.low_MHz, max(band.low_err_MHz, 0.0))
            hi = rng.normal(band.high_MHz, max(band.high_err_MHz, 0.0))
        lo, hi = sorted((max(lo, float(freq_MHz[0])), min(hi, float(freq_MHz[-1]))))
        use = (freq_MHz >= lo) & (freq_MHz <= hi)
        use &= np.all(np.isfinite(p_on), axis=0)
        if np.count_nonzero(use) < 8:
            continue
        lam2 = (C_M_S / (freq_MHz[use] * 1e6)) ** 2
        lambda0 = float(np.mean(lam2))
        derot = np.exp(-2j * rm_best * (lam2 - lambda0))
        intrinsic_full = np.zeros(on_mask.size, dtype=np.complex128)
        intrinsic_full[on_mask] = np.nanmean(
            p_all[on_mask][:, use] * derot[None, :], axis=1
        )
        model = intrinsic_full[trial_indices, None] / derot[None, :]
        eligible_off = [part for part in off_segments if part.size >= trial_indices.size]
        if not eligible_off:
            continue
        segment = eligible_off[rng.integers(0, len(eligible_off))]
        start = int(rng.integers(0, segment.size - trial_indices.size + 1))
        noise_indices = segment[start : start + trial_indices.size]
        noise = p_all[noise_indices][:, use]
        trial_p = model + noise
        trial_stokes = np.zeros((trial_p.shape[0], 4, trial_p.shape[1]), dtype=float)
        trial_stokes[:, 1, :] = np.real(trial_p)
        trial_stokes[:, 2, :] = np.imag(trial_p)
        lambda_span = float(np.ptp(lam2))
        fwhm = 2.0 * math.sqrt(3.0) / lambda_span if lambda_span > 0 else 50.0
        half_width = max(50.0, 4.0 * fwhm)
        try:
            trial = measure_rm(
                trial_stokes,
                freq_MHz[use],
                np.ones(trial_indices.size, dtype=bool),
                rm_min=rm_best - half_width,
                rm_max=rm_best + half_width,
                rm_step=max(config.rm_step, 1.0),
                method="time_resolved",
            )
        except (ValueError, FloatingPointError):
            continue
        values.append(float(trial.rm_rad_m2))
    if len(values) < max(10, int(0.5 * config.rm_mc_trials)):
        return np.nan, np.nan, len(values)
    q16, q84 = np.percentile(values, [16, 84])
    return float(rm_best - q16), float(q84 - rm_best), len(values)


def _gain_for_component(
    context: CalibrationContext,
    freq_MHz: np.ndarray,
    component_mjd: float,
) -> dict[str, Any]:
    za, za_backend = _fastcal_get_za(
        context.source_ra, context.source_dec, component_mjd
    )
    gain_freq, gain_ref, gain_ref_err = compute_fast_gain(
        za, beam=context.beam, gain_params_path=context.gain_params_path
    )
    idx = _nearest_indices(freq_MHz, gain_freq)
    return {
        "za_deg": za,
        "za_backend": za_backend,
        "gain_K_per_Jy": gain_ref[idx],
        "gain_err_K_per_Jy": gain_ref_err[idx],
        "gain_ref_freq_MHz": gain_freq[idx],
        "edge_extrapolation": bool(
            np.any((freq_MHz < gain_freq.min()) | (freq_MHz > gain_freq.max()))
        ),
    }


def _flux_calibration(
    raw_i: np.ndarray,
    freq_MHz: np.ndarray,
    time_ms: np.ndarray,
    component_mask: np.ndarray,
    off_mask: np.ndarray,
    band_mask: np.ndarray,
    science_cal: dict[str, Any],
    phase_map: np.ndarray,
    injection_active_map: np.ndarray,
    gain: dict[str, Any],
) -> dict[str, Any]:
    gain_array = gain["gain_K_per_Jy"]
    gain_err = gain["gain_err_K_per_Jy"]
    with np.errstate(divide="ignore", invalid="ignore"):
        sefd_on = science_cal["tsys_on"] / gain_array
        sefd_off = science_cal["tsys_off"] / gain_array
        sefd_on_err = np.sqrt(
            (science_cal["tsys_on_err"] / gain_array) ** 2
            + (science_cal["tsys_on"] * gain_err / gain_array**2) ** 2
        )
        sefd_off_err = np.sqrt(
            (science_cal["tsys_off_err"] / gain_array) ** 2
            + (science_cal["tsys_off"] * gain_err / gain_array**2) ** 2
        )

    overlap = bool(np.any(injection_active_map[component_mask]))
    if overlap:
        baseline = np.where(phase_map, science_cal["i_on"], science_cal["i_off"])
        baseline_std = np.where(
            phase_map, science_cal["i_on_std"], science_cal["i_off_std"]
        )
        sefd = np.where(phase_map, sefd_on, sefd_off)
        sefd_err = np.where(phase_map, sefd_on_err, sefd_off_err)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            baseline_1d = np.nanmean(raw_i[off_mask], axis=0)
            baseline_std_1d = np.nanstd(raw_i[off_mask], axis=0)
        baseline = np.broadcast_to(baseline_1d, raw_i.shape)
        baseline_std = np.broadcast_to(baseline_std_1d, raw_i.shape)
        sefd = np.broadcast_to(sefd_off, raw_i.shape)
        sefd_err = np.broadcast_to(sefd_off_err, raw_i.shape)

    valid = band_mask & science_cal["valid"] & np.isfinite(gain_array) & (gain_array > 0)
    excess = raw_i - baseline
    with np.errstate(divide="ignore", invalid="ignore"):
        flux_tf = excess / baseline * sefd
        flux_var = (
            (sefd / baseline * baseline_std) ** 2
            + (sefd * raw_i / baseline**2 * baseline_std) ** 2
            + (excess / baseline * sefd_err) ** 2
        )
    flux_tf[:, ~valid] = np.nan
    flux_var[:, ~valid] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        profile = np.nanmean(flux_tf, axis=1)
        nvalid = np.sum(np.isfinite(flux_var), axis=1)
        profile_err = np.sqrt(np.nansum(flux_var, axis=1)) / np.maximum(nvalid, 1)
    indices = np.where(component_mask)[0]
    peak_local = int(np.nanargmax(profile[component_mask]))
    peak_index = int(indices[peak_local])
    dt_ms = float(np.median(np.diff(time_ms)))
    peak = float(profile[peak_index])
    peak_err = float(profile_err[peak_index])
    fluence = float(np.nansum(profile[component_mask]) * dt_ms)
    fluence_err = float(np.sqrt(np.nansum(profile_err[component_mask] ** 2)) * dt_ms)
    width_ms = abs(fluence / peak) if peak != 0 else np.nan
    width_err_ms = (
        abs(width_ms)
        * math.sqrt((fluence_err / fluence) ** 2 + (peak_err / peak) ** 2)
        if all(np.isfinite([width_ms, fluence_err, fluence, peak_err, peak]))
        and fluence != 0
        and peak != 0
        else np.nan
    )
    return {
        "profile_Jy": profile,
        "profile_err_Jy": profile_err,
        "peak_flux_Jy": peak,
        "peak_flux_err_Jy": peak_err,
        "fluence_Jy_ms": fluence,
        "fluence_err_Jy_ms": fluence_err,
        "weff_ms": float(width_ms),
        "weff_err_ms": float(width_err_ms),
        "noise_overlap": overlap,
        "valid_channels": int(np.count_nonzero(valid)),
        "sefd_off_median_Jy": float(np.nanmedian(sefd_off[valid])),
        "sefd_on_median_Jy": float(np.nanmedian(sefd_on[valid])),
        "gain_median_K_per_Jy": float(np.nanmedian(gain_array[valid])),
        "gain_err_median_K_per_Jy": float(np.nanmedian(gain_err[valid])),
    }


def _polarization_summary(
    stokes: np.ndarray,
    freq_MHz: np.ndarray,
    component_mask: np.ndarray,
    off_mask: np.ndarray,
    band_mask: np.ndarray,
    rm: float,
) -> dict[str, Any]:
    selected = stokes[:, :, band_mask]
    corrected = derotate_linear_polarization(selected, freq_MHz[band_mask], rm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        profiles = np.nansum(corrected, axis=2)
    i, q, u, v = (profiles[:, index] for index in range(4))
    sigma_q = float(np.nanstd(q[off_mask]))
    sigma_u = float(np.nanstd(u[off_mask]))
    sigma_l2 = 0.5 * (sigma_q**2 + sigma_u**2)
    linear = np.sqrt(np.maximum(q**2 + u**2 - sigma_l2, 0.0))
    i_total = float(np.nansum(i[component_mask]))
    l_total = float(np.nansum(linear[component_mask]))
    v_total = float(np.nansum(v[component_mask]))
    l_fraction = l_total / i_total if i_total else np.nan
    v_fraction = v_total / i_total if i_total else np.nan
    sigma_i = float(np.nanstd(i[off_mask]))
    n_on = int(np.count_nonzero(component_mask))
    snr_i = (
        abs(i_total) / (math.sqrt(n_on) * sigma_i)
        if n_on and np.isfinite(sigma_i) and sigma_i > 0
        else np.nan
    )
    l_fraction_err = (
        math.sqrt(1.0 + l_fraction**2) / snr_i
        if np.isfinite(l_fraction) and np.isfinite(snr_i) and snr_i > 0
        else np.nan
    )
    v_fraction_err = (
        math.sqrt(1.0 + v_fraction**2) / snr_i
        if np.isfinite(v_fraction) and np.isfinite(snr_i) and snr_i > 0
        else np.nan
    )
    q_total = float(np.nansum(q[component_mask]))
    u_total = float(np.nansum(u[component_mask]))
    linear_vector_sq = q_total**2 + u_total**2
    pa_mean_deg = (
        float(0.5 * np.degrees(np.arctan2(u_total, q_total)))
        if np.isfinite(linear_vector_sq) and linear_vector_sq > 0
        else np.nan
    )
    # Propagate the measured off-pulse Q/U covariance to the integrated
    # on-pulse polarization vector.  This is the statistical PA uncertainty;
    # it does not fold in an additional absolute-feed-angle systematic.
    finite_off = off_mask & np.isfinite(q) & np.isfinite(u)
    if np.count_nonzero(finite_off) >= 2 and n_on > 0 and linear_vector_sq > 0:
        covariance = np.cov(q[finite_off], u[finite_off], ddof=1) * n_on
        pa_variance_rad2 = 0.25 * (
            u_total**2 * covariance[0, 0]
            + q_total**2 * covariance[1, 1]
            - 2.0 * q_total * u_total * covariance[0, 1]
        ) / linear_vector_sq**2
        pa_mean_err_deg = float(
            np.degrees(math.sqrt(max(float(pa_variance_rad2), 0.0)))
        )
    else:
        pa_mean_err_deg = np.nan
    norm = float(np.nanmax(i[component_mask]))
    return {
        "i_profile_arb": i,
        "l_profile_arb": linear,
        "v_profile_arb": v,
        "l_over_i": l_fraction,
        "l_over_i_err": l_fraction_err,
        "v_over_i": v_fraction,
        "v_over_i_err": v_fraction_err,
        "pa_mean_deg": pa_mean_deg,
        "pa_mean_err_deg": pa_mean_err_deg,
        "polarization_snr_i": snr_i,
        "profile_norm": norm,
    }


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _save_calibration_figure(context: CalibrationContext, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    axes[0].plot(context.noise_freq_MHz, context.tcal_K, lw=0.8, label="Tcal")
    axes[0].plot(context.noise_freq_MHz, context.tsys_off_K, lw=0.8, label="Tsys OFF")
    axes[0].plot(context.noise_freq_MHz, context.tsys_on_K, lw=0.8, label="Tsys ON")
    axes[0].fill_between(
        context.noise_freq_MHz,
        context.tsys_off_K - context.tsys_off_err_K,
        context.tsys_off_K + context.tsys_off_err_K,
        alpha=0.12,
    )
    axes[0].fill_between(
        context.noise_freq_MHz,
        context.tsys_on_K - context.tsys_on_err_K,
        context.tsys_on_K + context.tsys_on_err_K,
        alpha=0.12,
    )
    if context.tcal_fractional_error:
        tcal_err = context.tcal_fractional_error * context.tcal_K
        axes[0].fill_between(
            context.noise_freq_MHz,
            context.tcal_K - tcal_err,
            context.tcal_K + tcal_err,
            alpha=0.12,
        )
    axes[0].set_ylabel("Temperature (K)")
    axes[0].legend()
    axes[1].plot(context.noise_freq_MHz, context.noise_solution.coherence, lw=0.8)
    axes[1].scatter(
        context.noise_freq_MHz[~context.valid],
        np.zeros(np.count_nonzero(~context.valid)),
        s=2,
        color="red",
        label="masked",
    )
    axes[1].set_ylabel("CAL coherence")
    axes[1].set_xlabel("Frequency (MHz)")
    axes[1].legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _save_gain_sefd_figure(
    freq_MHz: np.ndarray,
    science_cal: dict[str, Any],
    component_gains: dict[str, dict[str, Any]],
    output: Path,
) -> None:
    """Plot component Gain and the corresponding ON/OFF SEFD spectra."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for component_id, gain in component_gains.items():
        values = np.where(science_cal["valid"], gain["gain_K_per_Jy"], np.nan)
        errors = np.where(science_cal["valid"], gain["gain_err_K_per_Jy"], np.nan)
        axes[0].plot(
            freq_MHz,
            values,
            lw=0.8,
            label=f"{component_id}, ZA={gain['za_deg']:.3f} deg",
        )
        axes[0].fill_between(freq_MHz, values - errors, values + errors, alpha=0.10)
    axes[0].set_ylabel(r"Gain (K Jy$^{-1}$)")
    axes[0].legend(fontsize=8)

    if component_gains:
        component_id = next(iter(component_gains))
        gain = component_gains[component_id]
        values = gain["gain_K_per_Jy"]
        errors = gain["gain_err_K_per_Jy"]
        with np.errstate(divide="ignore", invalid="ignore"):
            for label, tsys, tsys_err in (
                ("OFF", science_cal["tsys_off"], science_cal["tsys_off_err"]),
                ("ON", science_cal["tsys_on"], science_cal["tsys_on_err"]),
            ):
                sefd = tsys / values
                sefd_err = np.sqrt(
                    (tsys_err / values) ** 2 + (tsys * errors / values**2) ** 2
                )
                sefd = np.where(science_cal["valid"], sefd, np.nan)
                sefd_err = np.where(science_cal["valid"], sefd_err, np.nan)
                axes[1].plot(
                    freq_MHz,
                    sefd,
                    lw=0.8,
                    label=f"SEFD {label} ({component_id})",
                )
                axes[1].fill_between(
                    freq_MHz, sefd - sefd_err, sefd + sefd_err, alpha=0.10
                )
    axes[1].set_xlabel("Frequency (MHz)")
    axes[1].set_ylabel("SEFD (Jy)")
    axes[1].legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _save_component_figure(
    sliced: SliceData,
    raw_i: np.ndarray,
    component: ComponentWindow,
    band_results: Sequence[dict[str, Any]],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), constrained_layout=True)
    finite = raw_i[np.isfinite(raw_i)]
    vmin, vmax = np.percentile(finite, [5, 95]) if finite.size else (0, 1)
    axes[0].imshow(
        raw_i.T,
        origin="lower",
        aspect="auto",
        extent=(sliced.time_ms[0], sliced.time_ms[-1], sliced.freq_MHz[0], sliced.freq_MHz[-1]),
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].axvspan(component.start_ms, component.stop_ms, color="white", alpha=0.2)
    for item in band_results:
        axes[0].axhspan(item["band_low_MHz"], item["band_high_MHz"], alpha=0.12)
    axes[0].set_ylabel("Frequency (MHz)")
    axes[0].set_title(
        f"{component.component_id}: detected window and Gaussian/CDF W90/W50 bands"
    )

    for item in band_results:
        axes[1].plot(item["rm_grid"], item["rm_score"], label=item["band_method"])
    axes[1].set_xlabel(r"RM (rad m$^{-2}$)")
    axes[1].set_ylabel("Coherent linear score")
    axes[1].legend()

    colors = {
        "gaussian_w90": "tab:blue",
        "cdf_w90": "tab:orange",
        "gaussian_w50": "tab:green",
        "cdf_w50": "tab:red",
    }
    for item in band_results:
        color = colors.get(item["band_method"], None)
        axes[2].plot(
            sliced.time_ms,
            item["flux_profile_Jy"],
            color=color,
            lw=1.0,
            label=f"I Jy ({item['band_method']})",
        )
    for item in band_results:
        norm = item["pol_profile_norm"]
        if np.isfinite(norm) and norm != 0:
            color = colors.get(item["band_method"], None)
            axes[2].plot(
                sliced.time_ms,
                item["l_profile_arb"] / norm,
                color=color,
                ls="--",
                alpha=0.8,
                label=f"L/Ipeak ({item['band_method']})",
            )
            axes[2].plot(
                sliced.time_ms,
                item["v_profile_arb"] / norm,
                color=color,
                ls=":",
                alpha=0.8,
                label=f"C=V/Ipeak ({item['band_method']})",
            )
    axes[2].axvspan(component.start_ms, component.stop_ms, color="grey", alpha=0.15)
    axes[2].set_xlabel("Time from input TOA (ms)")
    axes[2].set_ylabel("I (Jy); L,C normalized")
    axes[2].legend(fontsize=7, ncol=2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _spanalysis_dynamic_display(
    intensity: np.ndarray,
    time_ms: np.ndarray,
    freq_MHz: np.ndarray,
    valid_channels: np.ndarray,
    *,
    tdownsamp: int,
    fdownsamp: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Prepare a dynamic spectrum with ``SPanalysis.dynspec_extract`` scaling.

    The legacy quick-look subtracts the per-channel time mean, applies
    ``exp(data / data.max() + 1)``, uses the ``magma`` colormap, and sets the
    display range to mean-1.5 sigma through mean+3 sigma.  This helper keeps
    those choices while handling NaNs and masked channels explicitly.
    """
    data = np.asarray(intensity, dtype=float)
    time = np.asarray(time_ms, dtype=float)
    freq = np.asarray(freq_MHz, dtype=float)
    valid = np.asarray(valid_channels, dtype=bool)
    if data.shape != (time.size, freq.size):
        raise ValueError("Dynamic-spectrum axes do not match the intensity array")
    if valid.shape != (freq.size,):
        raise ValueError("valid_channels must match the frequency axis")
    td = max(1, int(tdownsamp))
    fd = max(1, int(fdownsamp))
    nt = data.shape[0] // td * td
    nf = data.shape[1] // fd * fd
    if nt == 0 or nf == 0:
        raise ValueError("Downsampling factors exceed dynamic-spectrum dimensions")
    work = np.array(data[:nt, :nf], copy=True)
    work[:, ~valid[:nf]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        down = np.nanmean(
            work.reshape(nt // td, td, nf // fd, fd), axis=(1, 3)
        )
        down -= np.nanmean(down, axis=0)[None, :]
    peak = float(np.nanmax(down)) if np.any(np.isfinite(down)) else np.nan
    if not np.isfinite(peak) or peak <= 0:
        peak = float(np.nanmax(np.abs(down))) if np.any(np.isfinite(down)) else 1.0
    if not np.isfinite(peak) or peak == 0:
        peak = 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        display = np.exp(np.clip(down / peak + 1.0, -50.0, 50.0)).T
    finite = display[np.isfinite(display)]
    if finite.size:
        average = float(np.mean(finite))
        standard_deviation = float(np.std(finite))
        vmin = average - 1.5 * standard_deviation
        vmax = average + 3.0 * standard_deviation
        if not np.isfinite(vmin + vmax) or vmin == vmax:
            vmin, vmax = float(np.nanmin(finite)), float(np.nanmax(finite))
    else:
        vmin, vmax = 0.0, 1.0
    down_time = time[:nt].reshape(-1, td).mean(axis=1)
    down_freq = freq[:nf].reshape(-1, fd).mean(axis=1)
    return display, down_time, down_freq, vmin, vmax


def _save_polarization_profile_figure(
    sliced: SliceData,
    display_i: np.ndarray,
    stokes: np.ndarray,
    valid_channels: np.ndarray,
    off_mask: np.ndarray,
    component: ComponentWindow,
    result: dict[str, Any],
    output: Path,
    *,
    pa_snr_min: float = 3.0,
    pa_tdownsamp: int = 8,
    dynamic_fdownsamp: int = 8,
    x_limits_ms: tuple[float, float] | None = None,
    summary_text: str | None = None,
) -> None:
    """Save one aligned PA/profile/dynamic-spectrum figure.

    All three panels share the same time axis.  Passing ``x_limits_ms`` crops
    only the displayed time range; polarization/RM calculations still use the
    original component mask and native data arrays.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    freq = np.asarray(sliced.freq_MHz, dtype=float)
    band_mask = (
        np.asarray(valid_channels, dtype=bool)
        & (freq >= float(result["band_low_MHz"]))
        & (freq <= float(result["band_high_MHz"]))
    )
    if np.count_nonzero(band_mask) < 2:
        raise ValueError("Polarization profile band has fewer than two valid channels")
    corrected = derotate_linear_polarization(
        stokes[:, :, band_mask], freq[band_mask], float(result["rm_rad_m2"])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        profiles = np.nansum(corrected, axis=2)
        profiles -= np.nanmean(profiles[off_mask], axis=0)[None, :]
    i_prof, q_prof, u_prof, v_prof = (profiles[:, index] for index in range(4))
    pa_tdownsamp = max(1, int(pa_tdownsamp))
    nt_pa = q_prof.size // pa_tdownsamp * pa_tdownsamp
    pa_time = sliced.time_ms[:nt_pa].reshape(-1, pa_tdownsamp).mean(axis=1)
    q_pa = q_prof[:nt_pa].reshape(-1, pa_tdownsamp).mean(axis=1)
    u_pa = u_prof[:nt_pa].reshape(-1, pa_tdownsamp).mean(axis=1)
    on_pa = component.native_mask[:nt_pa].reshape(-1, pa_tdownsamp).any(axis=1)
    off_pa = off_mask[:nt_pa].reshape(-1, pa_tdownsamp).all(axis=1)
    sigma_q = float(np.nanstd(q_pa[off_pa]))
    sigma_u = float(np.nanstd(u_pa[off_pa]))
    sigma_p = math.sqrt(0.5 * (sigma_q**2 + sigma_u**2))
    p_pa = np.hypot(q_pa, u_pa)
    pa_deg = 0.5 * np.degrees(np.arctan2(u_pa, q_pa))
    with np.errstate(divide="ignore", invalid="ignore"):
        pa_err_deg = np.degrees(0.5 * sigma_p / p_pa)
        pa_snr = p_pa / sigma_p
    pa_use = (
        on_pa
        & np.isfinite(pa_deg)
        & np.isfinite(pa_err_deg)
        & (pa_snr >= pa_snr_min)
    )

    sigma_q_native = float(np.nanstd(q_prof[off_mask]))
    sigma_u_native = float(np.nanstd(u_prof[off_mask]))
    sigma_p_native = math.sqrt(0.5 * (sigma_q_native**2 + sigma_u_native**2))
    p_raw = np.hypot(q_prof, u_prof)
    linear = np.sqrt(np.maximum(p_raw**2 - sigma_p_native**2, 0.0))

    norm = float(np.nanmax(i_prof[component.native_mask]))
    if not np.isfinite(norm) or norm == 0:
        norm = float(np.nanmax(np.abs(i_prof)))
    if not np.isfinite(norm) or norm == 0:
        norm = 1.0

    dynamic_plot, dynamic_time, dynamic_freq, vmin, vmax = (
        _spanalysis_dynamic_display(
            display_i,
            sliced.time_ms,
            freq,
            valid_channels,
            tdownsamp=pa_tdownsamp,
            fdownsamp=dynamic_fdownsamp,
        )
    )
    order = np.argsort(dynamic_freq)
    dynamic_plot = dynamic_plot[order]
    dynamic_freq = dynamic_freq[order]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(8.2, 10.0),
        sharex=True,
        gridspec_kw={"height_ratios": (1.05, 1.0, 1.8), "hspace": 0.0},
    )
    axes[0].errorbar(
        pa_time[pa_use],
        pa_deg[pa_use],
        yerr=pa_err_deg[pa_use],
        fmt="s",
        ms=3.0,
        lw=0.8,
        capsize=1.5,
        color="#cc5658",
    )
    axes[0].axhline(90.0, color="0.7", ls="--", lw=0.8)
    axes[0].axhline(-90.0, color="0.7", ls="--", lw=0.8)
    axes[0].set_ylim(-105.0, 105.0)
    axes[0].set_yticks([-90, 0, 90])
    axes[0].set_ylabel("PA (degree)")
    axes[0].text(
        0.02,
        0.94,
        summary_text if summary_text is not None else (
            f"RM = {float(result['rm_rad_m2']):.2f} rad m$^{{-2}}$"
            f"  ({result['band_method']})"
        ),
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85)
        if summary_text is not None else None,
    )

    axes[1].plot(sliced.time_ms, i_prof / norm, color="0.55", lw=1.8, label="I")
    axes[1].plot(sliced.time_ms, linear / norm, color="#d16062", lw=1.6, label="L")
    axes[1].plot(sliced.time_ms, v_prof / norm, color="#5679df", lw=1.6, label="V")
    axes[1].axhline(0.0, color="0.75", lw=0.7)
    axes[1].set_ylabel("Normalized intensity")
    axes[1].legend(frameon=False, ncol=3, loc="upper left", fontsize=9)

    dynamic_cmap = plt.get_cmap("magma").copy()
    dynamic_cmap.set_bad("0.2")
    axes[2].imshow(
        dynamic_plot,
        origin="lower",
        aspect="auto",
        extent=(
            dynamic_time[0],
            dynamic_time[-1],
            float(np.nanmin(dynamic_freq)),
            float(np.nanmax(dynamic_freq)),
        ),
        cmap=dynamic_cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    axes[2].set_ylabel("Frequency (MHz)")
    axes[2].set_xlabel("Time from input TOA (ms)")
    if x_limits_ms is not None:
        axes[2].set_xlim(*x_limits_ms)

    for label, axis in zip("ABC", axes):
        axis.text(
            0.99,
            0.98,
            label,
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=20,
            fontweight="bold",
            color="white" if label == "C" else "black",
        )
        axis.tick_params(direction="out")
    fig.align_ylabels(axes)
    # With no per-axis colorbar, the three shared-x panels have identical
    # left/right plot boundaries and therefore align exactly in time.
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.08, top=0.98, hspace=0.0)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _profile_zoom_limits(
    time_ms: np.ndarray,
    components: Sequence[ComponentWindow],
    *,
    padding_fraction: float = 0.25,
) -> tuple[float, float]:
    """Return a padded envelope around every physical toa_split component.

    ``ALL`` is deliberately excluded because it duplicates the union of the
    physical ``P01``, ``P02``, ... masks.  For multiple pulses, the envelope
    runs from the first component start through the last component stop, so
    the zoomed figure never silently omits a detected pulse or an interpulse
    gap.  A padding of 0.25 on each side gives a 150% display width.
    """
    time = np.asarray(time_ms, dtype=float)
    finite_time = time[np.isfinite(time)]
    if finite_time.size < 2:
        raise ValueError("At least two finite time samples are required")
    physical = [item for item in components if item.component_id != "ALL"]
    if not physical:
        physical = list(components)
    if not physical:
        raise ValueError("No detected components are available for profile zoom")
    start = min(float(item.start_ms) for item in physical)
    stop = max(float(item.stop_ms) for item in physical)
    native_step = float(np.nanmedian(np.abs(np.diff(finite_time))))
    envelope_width = max(stop - start, native_step)
    padding = float(padding_fraction) * envelope_width
    lower = max(float(np.nanmin(finite_time)), start - padding)
    upper = min(float(np.nanmax(finite_time)), stop + padding)
    if not lower < upper:
        raise ValueError("The padded pulse envelope has zero display width")
    return lower, upper


def _save_flux_calibration_figure(
    sliced: SliceData,
    display_i: np.ndarray,
    pulse: FullPolIntensityPulse,
    components: Sequence[ComponentWindow],
    valid_channels: np.ndarray,
    plot_payload: dict[str, list[dict[str, Any]]],
    profile_result: dict[str, Any],
    output: Path,
    *,
    tdownsamp: int,
    fdownsamp: int,
    x_limits_ms: tuple[float, float] | None = None,
) -> None:
    """Save the calibrated-I quick-look in the style of ``dynspec_extract``.

    The left column contains a Jy-calibrated profile and an exponentially
    enhanced I dynamic spectrum.  One side panel per physical toa_split pulse
    shows its normalized spectrum, Gaussian/CDF frequency limits, and the
    corresponding calibrated peak flux and fluence.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    physical = [item for item in components if item.component_id != "ALL"]
    if not physical:
        physical = list(components)
    dynamic, down_time, down_freq, vmin, vmax = _spanalysis_dynamic_display(
        display_i,
        sliced.time_ms,
        sliced.freq_MHz,
        valid_channels,
        tdownsamp=tdownsamp,
        fdownsamp=fdownsamp,
    )
    order = np.argsort(down_freq)
    dynamic = dynamic[order]
    down_freq = down_freq[order]

    # Recreate the per-component bandpass used by SPanalysis after the same
    # downsampling and per-channel mean subtraction as the dynamic spectrum.
    down_data = np.ma.asarray(pulse.downsamp_data(), dtype=float).filled(np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        down_data = down_data - np.nanmean(down_data, axis=0)[None, :]
    pulse_freq, _, _, _ = pulse.downsamp_bpprof()

    n_components = max(1, len(physical))
    fig = plt.figure(figsize=(9.0 + 2.6 * n_components, 9.5))
    grid = GridSpec(
        12,
        7 + 3 * n_components,
        figure=fig,
        wspace=0.08,
        hspace=0.0,
    )
    profile_axis = fig.add_subplot(grid[0:3, 0:7])
    dynamic_axis = fig.add_subplot(grid[3:12, 0:7], sharex=profile_axis)

    flux_profile = np.asarray(profile_result["flux_profile_Jy"], dtype=float)
    flux_error = np.asarray(profile_result["flux_profile_err_Jy"], dtype=float)
    profile_axis.plot(sliced.time_ms, flux_profile, color="black", lw=1.1)
    if flux_error.shape == flux_profile.shape and np.any(np.isfinite(flux_error)):
        profile_axis.fill_between(
            sliced.time_ms,
            flux_profile - flux_error,
            flux_profile + flux_error,
            color="0.65",
            alpha=0.25,
            linewidth=0,
        )
    for component in physical:
        profile_axis.axvspan(
            component.start_ms, component.stop_ms, color="0.75", alpha=0.20
        )
        profile_axis.axvline(component.peak_ms, color="0.35", ls="--", lw=0.7)
        profile_axis.text(
            component.peak_ms,
            0.96,
            component.component_id,
            transform=profile_axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
        )
    profile_axis.axhline(0.0, color="0.75", lw=0.6)
    profile_axis.set_ylabel("Flux density (Jy)")
    profile_axis.set_title(
        f"Stokes-I flux calibration ({profile_result['band_method']})",
        loc="left",
        fontsize=11,
    )
    profile_axis.tick_params(labelbottom=False)

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("0.2")
    dynamic_axis.imshow(
        dynamic,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=(
            down_time[0],
            down_time[-1],
            float(np.nanmin(down_freq)),
            float(np.nanmax(down_freq)),
        ),
        interpolation="nearest",
    )
    invalid_down = ~np.any(np.isfinite(dynamic), axis=1)
    if np.any(invalid_down):
        marker_x = x_limits_ms[0] if x_limits_ms is not None else down_time[0]
        dynamic_axis.scatter(
            np.full(np.count_nonzero(invalid_down), marker_x),
            down_freq[invalid_down],
            color="#e34a33",
            s=8,
            marker="s",
            linewidths=0,
            zorder=4,
        )
    dynamic_axis.set_ylabel("Frequency (MHz)")
    dynamic_axis.set_xlabel("Time from input TOA (ms)")
    dynamic_axis.text(
        0.015,
        0.985,
        f"DM = {float(sliced.metadata.get('dm', np.nan)):.2f} pc cm$^{{-3}}$",
        transform=dynamic_axis.transAxes,
        ha="left",
        va="top",
        color="white",
        fontsize=9,
    )
    if x_limits_ms is not None:
        dynamic_axis.set_xlim(*x_limits_ms)

    for index, component in enumerate(physical):
        spectrum_axis = fig.add_subplot(grid[3:12, 7 + 3 * index : 10 + 3 * index])
        component_indices = component.downsample_indices[
            component.downsample_indices < down_data.shape[0]
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            spectrum = np.nanmean(down_data[component_indices], axis=0)
        scale = float(np.nanmax(spectrum)) if np.any(np.isfinite(spectrum)) else np.nan
        if not np.isfinite(scale) or scale == 0:
            scale = 1.0
        spectrum = spectrum / scale
        spectrum_axis.plot(spectrum, pulse_freq, color="black", lw=0.8, alpha=0.85)
        by_method = {
            str(item["band_method"]): item
            for item in plot_payload.get(component.component_id, [])
        }
        boundary_styles = {
            "gaussian_w90": ("#c86d7f", "-"),
            "cdf_w90": ("#0b328c", "-."),
            "cdf_w50": ("#6b7075", ":"),
        }
        for method, (color, linestyle) in boundary_styles.items():
            item = by_method.get(method)
            if item is None:
                continue
            for edge in (item["band_low_MHz"], item["band_high_MHz"]):
                spectrum_axis.axhline(
                    float(edge), color=color, ls=linestyle, lw=0.9, alpha=0.75
                )
        spectrum_axis.set_xlim(-0.2, 1.05)
        spectrum_axis.set_ylim(
            float(np.nanmin(sliced.freq_MHz)), float(np.nanmax(sliced.freq_MHz))
        )
        spectrum_axis.set_xticks([])
        spectrum_axis.set_yticks([])
        for spine in spectrum_axis.spines.values():
            spine.set_visible(False)
        spectrum_axis.set_title(component.component_id, fontsize=10)

        annotation_lines = []
        for method, label in (("gaussian_w90", "G90"), ("cdf_w90", "C90")):
            item = by_method.get(method)
            if item is not None:
                annotation_lines.append(
                    f"{label}: {float(item['peak_flux_Jy']) * 1e3:.0f} +/- "
                    f"{float(item['peak_flux_err_Jy']) * 1e3:.1f} mJy"
                )
                annotation_lines.append(
                    f"F{label}: {float(item['fluence_Jy_ms']) * 1e3:.0f} +/- "
                    f"{float(item['fluence_err_Jy_ms']) * 1e3:.1f} mJy ms"
                )
        c50 = by_method.get("cdf_w50")
        if c50 is not None:
            annotation_lines.append(
                f"C50: {float(c50['band_low_MHz']):.0f}-"
                f"{float(c50['band_high_MHz']):.0f} MHz"
            )
        spectrum_axis.text(
            0.0,
            1.01,
            "\n".join(annotation_lines),
            transform=spectrum_axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            linespacing=1.25,
        )

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.88)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyse_fullpol_slice(
    slice_path: str | Path,
    *,
    calibration: CalibrationContext,
    config: AnalysisConfig | None = None,
) -> AnalysisRun:
    """Run pulse finding, five-band RM, polarization, and Stokes-I flux calibration."""
    config = config or AnalysisConfig()
    path = Path(slice_path).expanduser().resolve()
    sliced = load_fullpol_slice(path)
    science_cal = _science_view(calibration, sliced.freq_MHz)
    raw_i = sliced.correlations[:, 0, :] + sliced.correlations[:, 1, :]
    phase_map, injection_active_map, elapsed_s = _noise_phase_map(sliced, calibration)
    detect_i = np.array(raw_i, copy=True)
    if np.any(phase_map):
        diode_i = science_cal["i_on"] - science_cal["i_off"]
        detect_i -= np.where(phase_map, diode_i[None, :], 0.0)
    combined_bad = np.unique(
        np.concatenate(
            (
                np.asarray(sliced.rfi_mask, dtype=int),
                np.where(~science_cal["valid"])[0],
            )
        )
    )
    pulse, components, off_mask, off_side = _detect_components(
        sliced, detect_i, combined_bad, config, path
    )
    try:
        bands = _band_estimates(pulse, components, config)
        band_warning = None
    except Exception as exc:
        bands = _fallback_band_estimates(pulse, components, config)
        band_warning = f"SPANALYSIS_BAND_FALLBACK: {exc}"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline_corr = np.nanmean(sliced.correlations[off_mask], axis=0)
    centered = sliced.correlations - baseline_corr[None, :, :]
    stokes, pol_valid = correlations_to_stokes(
        centered,
        noise=science_cal["noise_solution"],
        calibration="full",
        calibrator_u_sign=1.0,
    )
    stokes = apply_linear_mapping(stokes, "q_flip")
    stokes_ds, freq_ds, time_ds = _downsample_stokes(
        stokes,
        sliced.freq_MHz,
        sliced.time_ms,
        config.detect_tdownsamp,
        config.detect_fdownsamp,
    )
    off_ds = np.isin(
        np.arange(time_ds.size),
        np.unique(np.where(off_mask)[0] // config.detect_tdownsamp),
    )

    pulse_mjd = _pulse_mjd(sliced)
    rows: list[dict[str, Any]] = []
    plot_payload: dict[str, list[dict[str, Any]]] = {}
    run_warnings: list[str] = []
    if band_warning is not None:
        run_warnings.append(band_warning)
    slice_date = _path_observation_date(path)
    noise_date = _path_observation_date(calibration.noise_path)
    same_day = bool(slice_date and noise_date and slice_date == noise_date)
    if not same_day:
        run_warnings.append("NOISE_NOT_SAME_DAY")

    for component in components:
        component_mjd = pulse_mjd + component.peak_ms / (1000.0 * 86400.0)
        barycentric_mjd, barycentric_backend = _barycentric_mjd_at_1500(
            component_mjd, calibration.source_ra, calibration.source_dec
        )
        if not np.isfinite(barycentric_mjd):
            run_warnings.append(barycentric_backend)
        try:
            gain = _gain_for_component(calibration, sliced.freq_MHz, component_mjd)
            gain_status = "OK"
        except Exception as exc:
            gain = None
            gain_status = str(exc)
            run_warnings.append(gain_status)
        plot_payload[component.component_id] = []
        on_ds = np.isin(
            np.arange(time_ds.size),
            np.unique(np.where(component.native_mask)[0] // config.detect_tdownsamp),
        )
        for estimate in bands[component.component_id]:
            lo = max(min(estimate.low_MHz, estimate.high_MHz), float(sliced.freq_MHz[0]))
            hi = min(max(estimate.low_MHz, estimate.high_MHz), float(sliced.freq_MHz[-1]))
            band_mask = (
                (sliced.freq_MHz >= lo)
                & (sliced.freq_MHz <= hi)
                & pol_valid
                & science_cal["valid"]
            )
            rm_result = _adaptive_rm(
                stokes[:, :, band_mask],
                sliced.freq_MHz[band_mask],
                component.native_mask,
                config,
            )
            ds_band = BandEstimate(
                method=estimate.method,
                low_MHz=lo,
                high_MHz=hi,
                low_err_MHz=estimate.low_err_MHz,
                high_err_MHz=estimate.high_err_MHz,
                note=estimate.note,
                bootstrap_edges_MHz=estimate.bootstrap_edges_MHz,
                gaussian_mu_MHz=estimate.gaussian_mu_MHz,
                gaussian_mu_err_MHz=estimate.gaussian_mu_err_MHz,
                gaussian_sigma_MHz=estimate.gaussian_sigma_MHz,
                gaussian_sigma_err_MHz=estimate.gaussian_sigma_err_MHz,
                snr_efficiency=estimate.snr_efficiency,
                freq_peak_MHz=estimate.freq_peak_MHz,
            )
            rm_lo_err, rm_hi_err, mc_success = _mc_rm_uncertainty(
                stokes_ds,
                freq_ds,
                on_ds,
                off_ds,
                time_ds,
                component.width_err_ms,
                ds_band,
                rm_result.rm_rad_m2,
                config,
            )
            ds_use = (freq_ds >= lo) & (freq_ds <= hi)
            try:
                rm_ds = _adaptive_rm(
                    stokes_ds[:, :, ds_use], freq_ds[ds_use], on_ds, config
                ).rm_rad_m2
            except ValueError:
                rm_ds = np.nan
            resolution_bias = bool(
                np.isfinite(rm_ds)
                and np.isfinite(rm_lo_err)
                and abs(rm_ds - rm_result.rm_rad_m2)
                > max(1.0, 0.25 * max(rm_lo_err, rm_hi_err))
            )

            if gain is not None:
                flux = _flux_calibration(
                    raw_i,
                    sliced.freq_MHz,
                    sliced.time_ms,
                    component.native_mask,
                    off_mask,
                    band_mask,
                    science_cal,
                    phase_map,
                    injection_active_map,
                    gain,
                )
                flux_status = "OK"
            else:
                flux = {
                    "profile_Jy": np.full(sliced.time_ms.size, np.nan),
                    "profile_err_Jy": np.full(sliced.time_ms.size, np.nan),
                    "peak_flux_Jy": np.nan,
                    "peak_flux_err_Jy": np.nan,
                    "fluence_Jy_ms": np.nan,
                    "fluence_err_Jy_ms": np.nan,
                    "weff_ms": np.nan,
                    "weff_err_ms": np.nan,
                    "noise_overlap": bool(np.any(phase_map[component.native_mask])),
                    "valid_channels": 0,
                    "sefd_off_median_Jy": np.nan,
                    "sefd_on_median_Jy": np.nan,
                    "gain_median_K_per_Jy": np.nan,
                    "gain_err_median_K_per_Jy": np.nan,
                }
                flux_status = gain_status
            pol = _polarization_summary(
                stokes,
                sliced.freq_MHz,
                component.native_mask,
                off_mask,
                band_mask,
                rm_result.rm_rad_m2,
            )
            status_flags: list[str] = []
            if flux_status != "OK":
                status_flags.append(flux_status)
            if config.rm_mc_trials and not np.isfinite(rm_lo_err + rm_hi_err):
                status_flags.append("RM_MC_INSUFFICIENT")
            if not same_day:
                status_flags.append("NONFINAL_NOISE_DATE")
            calibration_band = band_mask & science_cal["valid"]
            row = {
                "slice": str(path),
                "date": slice_date or "",
                "file_number": path.name.split("_")[1] if "_" in path.name else "",
                "raw_toa_s": float(sliced.metadata.get("toa_s", np.nan)),
                "corrected_toa_s": float(
                    sliced.metadata.get("toa_corrected_s", sliced.metadata.get("toa_s", np.nan))
                ),
                "pulse_mjd": pulse_mjd,
                "dm_pc_cm3": float(sliced.metadata.get("dm", np.nan)),
                "component_id": component.component_id,
                "component_label": component.label,
                "component_start_ms": component.start_ms,
                "component_stop_ms": component.stop_ms,
                "component_peak_ms": component.peak_ms,
                "component_width_ms": component.stop_ms - component.start_ms,
                "component_width_err_ms": component.width_err_ms,
                "component_mjd": component_mjd,
                "mjd_bary_1500": barycentric_mjd,
                "barycentric_backend": barycentric_backend,
                "snr_peak": component.snr_peak,
                "snr_burst": component.snr_burst,
                "offpulse_side": off_side,
                "offpulse_samples": int(np.count_nonzero(off_mask)),
                "band_method": estimate.method,
                "band_low_MHz": lo,
                "band_high_MHz": hi,
                "band_model_low_MHz": estimate.low_MHz,
                "band_model_high_MHz": estimate.high_MHz,
                "band_low_err_MHz": estimate.low_err_MHz,
                "band_high_err_MHz": estimate.high_err_MHz,
                "band_note": estimate.note,
                "band_gaussian_mu_MHz": estimate.gaussian_mu_MHz,
                "band_gaussian_mu_err_MHz": estimate.gaussian_mu_err_MHz,
                "band_gaussian_sigma_MHz": estimate.gaussian_sigma_MHz,
                "band_gaussian_sigma_err_MHz": estimate.gaussian_sigma_err_MHz,
                "band_snr_efficiency": estimate.snr_efficiency,
                "freq_peak_MHz": estimate.freq_peak_MHz,
                "rm_rad_m2": rm_result.rm_rad_m2,
                "rm_err_low_rad_m2": rm_lo_err,
                "rm_err_high_rad_m2": rm_hi_err,
                "rm_mc_success": mc_success,
                "rm_downsampled_rad_m2": rm_ds,
                "resolution_bias": resolution_bias,
                "rm_method": rm_result.method,
                "rm_algorithm_family": (
                    "time-resolved coherent derotation search; "
                    "RM-synthesis-like dirty Faraday spectrum; not QU fitting"
                ),
                "rm_convention": rm_result.convention,
                "stokes_mapping": "q_flip_v_pulsar",
                "stokes_v_convention": "pulsar/PSRCHIVE: V=-2CI'",
                "calibrator_u_sign": 1.0,
                "rm_native_time_samples": rm_result.n_time,
                "rm_native_channels": rm_result.n_chan,
                "peak_flux_Jy": flux["peak_flux_Jy"],
                "peak_flux_err_Jy": flux["peak_flux_err_Jy"],
                "fluence_Jy_ms": flux["fluence_Jy_ms"],
                "fluence_err_Jy_ms": flux["fluence_err_Jy_ms"],
                "weff_ms": flux["weff_ms"],
                "weff_err_ms": flux["weff_err_ms"],
                "flux_status": flux_status,
                "analysis_status": "OK" if not status_flags else ";".join(status_flags),
                "flux_valid_channels": flux["valid_channels"],
                "noise_overlap": flux["noise_overlap"],
                "observation_elapsed_s": elapsed_s,
                "linear_fraction": pol["l_over_i"],
                "linear_fraction_err": pol["l_over_i_err"],
                "circular_fraction": pol["v_over_i"],
                "circular_fraction_err": pol["v_over_i_err"],
                "pa_mean_deg": pol["pa_mean_deg"],
                "pa_mean_err_deg": pol["pa_mean_err_deg"],
                "polarization_snr_i": pol["polarization_snr_i"],
                "source_ra": str(calibration.source_ra),
                "source_dec": str(calibration.source_dec),
                "za_deg": np.nan if gain is None else gain["za_deg"],
                "za_backend": "" if gain is None else gain["za_backend"],
                "beam": calibration.beam,
                "gain_median_K_per_Jy": flux["gain_median_K_per_Jy"],
                "gain_err_median_K_per_Jy": flux["gain_err_median_K_per_Jy"],
                "gain_edge_extrapolation": False if gain is None else gain["edge_extrapolation"],
                "sefd_off_median_Jy": flux["sefd_off_median_Jy"],
                "sefd_on_median_Jy": flux["sefd_on_median_Jy"],
                "tcal_path": calibration.metadata["tcal_path"],
                "tcal_fractional_error": calibration.tcal_fractional_error,
                "tcal_median_K": float(
                    np.nanmedian(science_cal["tcal"][calibration_band])
                ),
                "tsys_off_median_K": float(
                    np.nanmedian(science_cal["tsys_off"][calibration_band])
                ),
                "tsys_on_median_K": float(
                    np.nanmedian(science_cal["tsys_on"][calibration_band])
                ),
                "noise_npz": calibration.noise_path,
                "noise_same_day": same_day,
                "detect_tdownsamp": config.detect_tdownsamp,
                "detect_fdownsamp": config.detect_fdownsamp,
                "native_time_resolution_ms": float(
                    np.nanmedian(np.diff(sliced.time_ms))
                ),
                "native_frequency_resolution_MHz": float(
                    np.nanmedian(np.abs(np.diff(sliced.freq_MHz)))
                ),
                "rfi_masked_channels": int(combined_bad.size),
            }
            rows.append(row)
            plot_payload[component.component_id].append(
                {
                    **row,
                    "rm_grid": rm_result.rm_grid_rad_m2,
                    "rm_score": rm_result.score,
                    "flux_profile_Jy": flux["profile_Jy"],
                    "flux_profile_err_Jy": flux["profile_err_Jy"],
                    "l_profile_arb": pol["l_profile_arb"],
                    "v_profile_arb": pol["v_profile_arb"],
                    "pol_profile_norm": pol["profile_norm"],
                }
            )

    for component_id in {str(row["component_id"]) for row in rows}:
        component_rows = [row for row in rows if row["component_id"] == component_id]
        finite_rm = [
            float(row["rm_rad_m2"])
            for row in component_rows
            if np.isfinite(row["rm_rad_m2"])
        ]
        method_min = min(finite_rm) if finite_rm else np.nan
        method_max = max(finite_rm) if finite_rm else np.nan
        for row in component_rows:
            row["rm_band_choice_min_rad_m2"] = method_min
            row["rm_band_choice_max_rad_m2"] = method_max
            row["rm_band_choice_span_rad_m2"] = method_max - method_min

    output_files: list[str] = []
    if config.output_dir is not None:
        output_dir = Path(config.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        if config.save_figures:
            profile_component = next(
                (item for item in components if item.component_id == "ALL"),
                components[0],
            )
            profile_results = plot_payload[profile_component.component_id]
            profile_result = next(
                (
                    item
                    for item in profile_results
                    if item["band_method"] == config.profile_band_method
                ),
                profile_results[0],
            )
            zoom_limits = _profile_zoom_limits(
                sliced.time_ms,
                components,
                padding_fraction=config.profile_zoom_padding_fraction,
            )

            # The polarization PNG keeps the exact input NPZ stem.  It is the
            # standard zoomed product; all three panels use identical x limits.
            profile_figure = output_dir / f"{path.stem}.png"
            _save_polarization_profile_figure(
                sliced,
                detect_i,
                stokes,
                pol_valid & science_cal["valid"],
                off_mask,
                profile_component,
                profile_result,
                profile_figure,
                pa_tdownsamp=config.detect_tdownsamp,
                dynamic_fdownsamp=config.detect_fdownsamp,
                x_limits_ms=zoom_limits,
            )
            output_files.append(str(profile_figure))

            # The second standard PNG follows SPanalysis.dynspec_extract:
            # calibrated-I profile, exponential magma dynamic spectrum, and
            # one frequency-spectrum/flux summary panel per toa_split pulse.
            flux_figure = output_dir / f"{path.stem}_flux.png"
            _save_flux_calibration_figure(
                sliced,
                detect_i,
                pulse,
                components,
                pol_valid & science_cal["valid"],
                plot_payload,
                profile_result,
                flux_figure,
                tdownsamp=config.detect_tdownsamp,
                fdownsamp=config.detect_fdownsamp,
                x_limits_ms=zoom_limits,
            )
            output_files.append(str(flux_figure))

        if config.save_csv:
            # The per-slice CSV uses the previously agreed standalone
            # FASTcal-compatible wide schema rather than the internal long
            # table.  One row is written for each physical toa_split pulse.
            csv_path = output_dir / f"{path.stem}.csv"
            csv_run = AnalysisRun(
                slice_path=str(path),
                rows=rows,
                warnings=sorted(set(run_warnings)),
            )
            write_fullpol_catalogue([csv_run], csv_path)
            output_files.append(str(csv_path))
    return AnalysisRun(
        slice_path=str(path),
        rows=rows,
        output_files=output_files,
        warnings=sorted(set(run_warnings)),
    )


def analyse_many(
    slice_paths: Iterable[str | Path],
    *,
    calibration: CalibrationContext,
    config: AnalysisConfig,
    combined_csv: str | Path | None = None,
) -> list[AnalysisRun]:
    """Analyse multiple slices and optionally write one combined wide catalogue."""
    runs = [
        analyse_fullpol_slice(path, calibration=calibration, config=config)
        for path in slice_paths
    ]
    if combined_csv is not None:
        write_fullpol_catalogue(runs, Path(combined_csv))
    return runs


_FASTCAL_POL_SUFFIX = {
    "gaussian_w90": "gauss",
    "cdf_w90": "CDF",
    "gaussian_w50": "gauss_W50",
    "cdf_w50": "CDF_W50",
    "fullband": "fullband",
}


# Column order follows the supplied FASTcal_all.csv.  The new catalogue is
# generated from AnalysisRun objects; this is a schema contract, not an input
# template that must be read or appended to.
FASTCAL_CATALOGUE_FIELDS = [
    "date",
    "MJD_topo",
    "MJDbary@1500",
    "filenum",
    "raw_ToA",
    "DM",
    "BurstNum",
    "splitToA",
    "PulseWidth",
    "PulseWidth_err",
    "snr_peak",
    "snr_burst",
    "mu",
    "mu_err",
    "sigma",
    "sigma_err",
    "LowFreq_gauss",
    "UppFreq_gauss",
    "BW_gauss",
    "BW_err_gauss",
    "Weff_gauss",
    "Weff_err_gauss",
    "flux_gauss",
    "flux_err_gauss",
    "fluence_gauss",
    "fluence_err_gauss",
    "SNRint_G",
    "LowFreq_CDF",
    "UppFreq_CDF",
    "LowFreq_CDF_err",
    "UppFreq_CDF_err",
    "BW_cdf",
    "BW_err_cdf",
    "Weff_cdf",
    "Weff_err_cdf",
    "flux_cdf",
    "flux_err_cdf",
    "fluence_cdf",
    "fluence_err_cdf",
    "SNRint_C",
    "Note_prof",
    "Note_bp",
    "Freq_peak",
    "mu_W50",
    "mu_err_W50",
    "sigma_W50",
    "sigma_err_W50",
    "LowFreq_gauss_W50",
    "UppFreq_gauss_W50",
    "BW_gauss_W50",
    "BW_err_gauss_W50",
    "Weff_gauss_W50",
    "Weff_err_gauss_W50",
    "flux_gauss_W50",
    "flux_err_gauss_W50",
    "fluence_gauss_W50",
    "fluence_err_gauss_W50",
    "SNRint_G_W50",
    "LowFreq_CDF_W50",
    "UppFreq_CDF_W50",
    "LowFreq_CDF_err_W50",
    "UppFreq_CDF_err_W50",
    "BW_cdf_W50",
    "BW_err_cdf_W50",
    "Weff_cdf_W50",
    "Weff_err_cdf_W50",
    "flux_cdf_W50",
    "flux_err_cdf_W50",
    "fluence_cdf_W50",
    "fluence_err_cdf_W50",
    "SNRint_C_W50",
    "Note_prof_W50",
    "Note_bp_W50",
]


def _compact_polarization_fields() -> list[str]:
    fields = [
        "RM_method",
        "stokes_mapping",
        "RM_band_choice_min",
        "RM_band_choice_max",
        "RM_band_choice_span",
    ]
    for suffix in _FASTCAL_POL_SUFFIX.values():
        fields.extend(
            [
                f"RM_{suffix}",
                f"RM_err_low_{suffix}",
                f"RM_err_high_{suffix}",
                f"Lfrac_{suffix}",
                f"Lfrac_err_{suffix}",
                f"Vfrac_signed_{suffix}",
                f"Vfrac_err_{suffix}",
                f"PA_mean_{suffix}",
                f"PA_mean_err_{suffix}",
            ]
        )
    return fields


# CSV precision follows cal/FASTcal.py::get_CALdata.  Formatting happens only
# at the serialization boundary, so calculations and in-memory result rows keep
# full floating-point precision.
_CATALOGUE_TEXT_FIELDS = {
    "date",
    "filenum",
    "Note_prof",
    "Note_bp",
    "Note_prof_W50",
    "Note_bp_W50",
    "RM_method",
    "stokes_mapping",
}
_CATALOGUE_INTEGER_FIELDS = {"BurstNum"}
_CATALOGUE_MJD_FIELDS = {"MJD_topo", "MJDbary@1500"}
_CATALOGUE_FOUR_DECIMAL_FIELDS = {"raw_ToA", "splitToA"}
_CATALOGUE_ONE_DECIMAL_FIELDS = {
    "DM",
    "flux_gauss",
    "flux_err_gauss",
    "fluence_gauss",
    "fluence_err_gauss",
    "flux_cdf",
    "flux_err_cdf",
    "fluence_cdf",
    "fluence_err_cdf",
    "flux_gauss_W50",
    "flux_err_gauss_W50",
    "fluence_gauss_W50",
    "fluence_err_gauss_W50",
    "flux_cdf_W50",
    "flux_err_cdf_W50",
    "fluence_cdf_W50",
    "fluence_err_cdf_W50",
}
_CATALOGUE_PERCENT_FIELDS = {
    field
    for suffix in _FASTCAL_POL_SUFFIX.values()
    for field in (
        f"Lfrac_{suffix}",
        f"Lfrac_err_{suffix}",
        f"Vfrac_signed_{suffix}",
        f"Vfrac_err_{suffix}",
    )
}


def _format_catalogue_number(value: Any, decimals: int, *, scale: float = 1.0) -> str:
    """Return a fixed-decimal CSV token while preserving explicit missing values."""
    if value is None or value == "":
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "nan"
    return f"{number * scale:.{decimals}f}"


def _format_fullpol_catalogue_row(row: dict[str, Any]) -> dict[str, Any]:
    """Format one wide catalogue row using FASTcal and polarization rules."""
    formatted: dict[str, Any] = {}
    for field in FASTCAL_CATALOGUE_FIELDS + _compact_polarization_fields():
        value = row.get(field, "")
        if field in _CATALOGUE_TEXT_FIELDS:
            formatted[field] = value
        elif field in _CATALOGUE_INTEGER_FIELDS:
            formatted[field] = (
                ""
                if value is None or value == ""
                else str(int(float(value)))
            )
        elif field in _CATALOGUE_MJD_FIELDS:
            formatted[field] = _format_catalogue_number(value, 11)
        elif field in _CATALOGUE_FOUR_DECIMAL_FIELDS:
            formatted[field] = _format_catalogue_number(value, 4)
        elif field in _CATALOGUE_ONE_DECIMAL_FIELDS:
            formatted[field] = _format_catalogue_number(value, 1)
        elif field in _CATALOGUE_PERCENT_FIELDS:
            # Internal polarization fractions are ratios; catalogue values are %.
            formatted[field] = _format_catalogue_number(value, 2, scale=100.0)
        else:
            formatted[field] = _format_catalogue_number(value, 2)
    return formatted


def _wide_band_values(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {
            key: np.nan
            for key in (
                "mu",
                "mu_err",
                "sigma",
                "sigma_err",
                "low",
                "high",
                "low_err",
                "high_err",
                "bw",
                "bw_err",
                "weff",
                "weff_err",
                "flux_mJy",
                "flux_err_mJy",
                "fluence_mJy_ms",
                "fluence_err_mJy_ms",
                "snr_int",
                "freq_peak",
            )
        } | {"note": "MISSING_BAND"}
    low = float(row.get("band_model_low_MHz", row.get("band_low_MHz", np.nan)))
    high = float(row.get("band_model_high_MHz", row.get("band_high_MHz", np.nan)))
    low_err = float(row.get("band_low_err_MHz", np.nan))
    high_err = float(row.get("band_high_err_MHz", np.nan))
    return {
        "mu": row.get("band_gaussian_mu_MHz", np.nan),
        "mu_err": row.get("band_gaussian_mu_err_MHz", np.nan),
        "sigma": row.get("band_gaussian_sigma_MHz", np.nan),
        "sigma_err": row.get("band_gaussian_sigma_err_MHz", np.nan),
        "low": low,
        "high": high,
        "low_err": low_err,
        "high_err": high_err,
        "bw": high - low,
        "bw_err": math.hypot(low_err, high_err),
        "weff": row.get("weff_ms", np.nan),
        "weff_err": row.get("weff_err_ms", np.nan),
        # FASTcal.get_CALdata's historical table units are mJy and mJy ms.
        "flux_mJy": 1000.0 * float(row.get("peak_flux_Jy", np.nan)),
        "flux_err_mJy": 1000.0 * float(row.get("peak_flux_err_Jy", np.nan)),
        "fluence_mJy_ms": 1000.0 * float(row.get("fluence_Jy_ms", np.nan)),
        "fluence_err_mJy_ms": 1000.0
        * float(row.get("fluence_err_Jy_ms", np.nan)),
        "snr_int": row.get("band_snr_efficiency", np.nan),
        "freq_peak": row.get("freq_peak_MHz", np.nan),
        "note": row.get("band_note", ""),
    }


def _wide_component_row(component_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_method = {str(row["band_method"]): row for row in component_rows}
    representative = by_method.get("gaussian_w90", component_rows[0])
    g90 = _wide_band_values(by_method.get("gaussian_w90"))
    c90 = _wide_band_values(by_method.get("cdf_w90"))
    g50 = _wide_band_values(by_method.get("gaussian_w50"))
    c50 = _wide_band_values(by_method.get("cdf_w50"))
    component_id = str(representative["component_id"])
    try:
        burst_number = int(component_id.removeprefix("P"))
    except ValueError as exc:
        raise ValueError(f"Cannot map component {component_id!r} to BurstNum") from exc
    split_toa = float(representative["corrected_toa_s"]) + float(
        representative["component_peak_ms"]
    ) / 1000.0
    row = {
        "date": representative.get("date", ""),
        "MJD_topo": representative.get("component_mjd", np.nan),
        "MJDbary@1500": representative.get("mjd_bary_1500", np.nan),
        "filenum": representative.get("file_number", ""),
        "raw_ToA": representative.get("raw_toa_s", np.nan),
        "DM": representative.get("dm_pc_cm3", np.nan),
        "BurstNum": burst_number,
        "splitToA": split_toa,
        "PulseWidth": representative.get("component_width_ms", np.nan),
        "PulseWidth_err": representative.get("component_width_err_ms", np.nan),
        "snr_peak": representative.get("snr_peak", np.nan),
        "snr_burst": representative.get("snr_burst", np.nan),
        "mu": g90["mu"],
        "mu_err": g90["mu_err"],
        "sigma": g90["sigma"],
        "sigma_err": g90["sigma_err"],
        "LowFreq_gauss": g90["low"],
        "UppFreq_gauss": g90["high"],
        "BW_gauss": g90["bw"],
        "BW_err_gauss": g90["bw_err"],
        "Weff_gauss": g90["weff"],
        "Weff_err_gauss": g90["weff_err"],
        "flux_gauss": g90["flux_mJy"],
        "flux_err_gauss": g90["flux_err_mJy"],
        "fluence_gauss": g90["fluence_mJy_ms"],
        "fluence_err_gauss": g90["fluence_err_mJy_ms"],
        "SNRint_G": g90["snr_int"],
        "LowFreq_CDF": c90["low"],
        "UppFreq_CDF": c90["high"],
        "LowFreq_CDF_err": c90["low_err"],
        "UppFreq_CDF_err": c90["high_err"],
        "BW_cdf": c90["bw"],
        "BW_err_cdf": c90["bw_err"],
        "Weff_cdf": c90["weff"],
        "Weff_err_cdf": c90["weff_err"],
        "flux_cdf": c90["flux_mJy"],
        "flux_err_cdf": c90["flux_err_mJy"],
        "fluence_cdf": c90["fluence_mJy_ms"],
        "fluence_err_cdf": c90["fluence_err_mJy_ms"],
        "SNRint_C": c90["snr_int"],
        "Note_prof": representative.get("component_label", ""),
        "Note_bp": c90["note"],
        "Freq_peak": g90["freq_peak"],
        "mu_W50": g50["mu"],
        "mu_err_W50": g50["mu_err"],
        "sigma_W50": g50["sigma"],
        "sigma_err_W50": g50["sigma_err"],
        "LowFreq_gauss_W50": g50["low"],
        "UppFreq_gauss_W50": g50["high"],
        "BW_gauss_W50": g50["bw"],
        "BW_err_gauss_W50": g50["bw_err"],
        "Weff_gauss_W50": g50["weff"],
        "Weff_err_gauss_W50": g50["weff_err"],
        "flux_gauss_W50": g50["flux_mJy"],
        "flux_err_gauss_W50": g50["flux_err_mJy"],
        "fluence_gauss_W50": g50["fluence_mJy_ms"],
        "fluence_err_gauss_W50": g50["fluence_err_mJy_ms"],
        "SNRint_G_W50": g50["snr_int"],
        "LowFreq_CDF_W50": c50["low"],
        "UppFreq_CDF_W50": c50["high"],
        "LowFreq_CDF_err_W50": c50["low_err"],
        "UppFreq_CDF_err_W50": c50["high_err"],
        "BW_cdf_W50": c50["bw"],
        "BW_err_cdf_W50": c50["bw_err"],
        "Weff_cdf_W50": c50["weff"],
        "Weff_err_cdf_W50": c50["weff_err"],
        "flux_cdf_W50": c50["flux_mJy"],
        "flux_err_cdf_W50": c50["flux_err_mJy"],
        "fluence_cdf_W50": c50["fluence_mJy_ms"],
        "fluence_err_cdf_W50": c50["fluence_err_mJy_ms"],
        "SNRint_C_W50": c50["snr_int"],
        "Note_prof_W50": representative.get("component_label", ""),
        "Note_bp_W50": c50["note"],
        "RM_method": representative.get("rm_algorithm_family", representative.get("rm_method", "")),
        "stokes_mapping": representative.get("stokes_mapping", ""),
        "RM_band_choice_min": representative.get("rm_band_choice_min_rad_m2", np.nan),
        "RM_band_choice_max": representative.get("rm_band_choice_max_rad_m2", np.nan),
        "RM_band_choice_span": representative.get("rm_band_choice_span_rad_m2", np.nan),
    }
    for method, suffix in _FASTCAL_POL_SUFFIX.items():
        item = by_method.get(method, {})
        row.update(
            {
                f"RM_{suffix}": item.get("rm_rad_m2", np.nan),
                f"RM_err_low_{suffix}": item.get("rm_err_low_rad_m2", np.nan),
                f"RM_err_high_{suffix}": item.get("rm_err_high_rad_m2", np.nan),
                f"Lfrac_{suffix}": item.get("linear_fraction", np.nan),
                f"Lfrac_err_{suffix}": item.get("linear_fraction_err", np.nan),
                f"Vfrac_signed_{suffix}": item.get("circular_fraction", np.nan),
                f"Vfrac_err_{suffix}": item.get("circular_fraction_err", np.nan),
                f"PA_mean_{suffix}": item.get("pa_mean_deg", np.nan),
                f"PA_mean_err_{suffix}": item.get("pa_mean_err_deg", np.nan),
            }
        )
    return row


def build_fullpol_catalogue_rows(
    runs: Sequence[AnalysisRun],
) -> list[dict[str, Any]]:
    """Build one independent FASTcal-compatible row per toa_split component.

    ``ALL`` remains available in each run's long table but is omitted here,
    because it has no unique ``BurstNum``/``splitToA`` identity in the FASTcal
    catalogue schema.
    """
    groups: list[list[dict[str, Any]]] = []
    for run in runs:
        by_component: dict[str, list[dict[str, Any]]] = {}
        for row in run.rows:
            component = str(row.get("component_id", ""))
            if component == "ALL":
                continue
            by_component.setdefault(component, []).append(row)
        groups.extend(by_component.values())
    return [_wide_component_row(group) for group in groups]


def write_fullpol_catalogue(
    runs: Sequence[AnalysisRun], output_csv: str | Path
) -> dict[str, Any]:
    """Write a standalone FASTcal-compatible flux and polarization catalogue."""
    destination = Path(output_csv).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = build_fullpol_catalogue_rows(runs)
    formatted_rows = [_format_fullpol_catalogue_row(row) for row in rows]
    fields = FASTCAL_CATALOGUE_FIELDS + _compact_polarization_fields()
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(formatted_rows)
    return {
        "output_csv": str(destination),
        "rows": len(rows),
        "fastcal_columns": len(FASTCAL_CATALOGUE_FIELDS),
        "polarization_columns": len(_compact_polarization_fields()),
        "columns": len(fields),
    }


def append_fullpol_catalogue(
    runs: Sequence[AnalysisRun], output_csv: str | Path
) -> dict[str, Any]:
    """Append completed runs to a wide catalogue, writing the header once.

    The existing header must match the current schema exactly.  This protects a
    long batch from silently mixing rows produced by incompatible versions.
    """
    destination = Path(output_csv).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = FASTCAL_CATALOGUE_FIELDS + _compact_polarization_fields()
    rows = [
        _format_fullpol_catalogue_row(row)
        for row in build_fullpol_catalogue_rows(runs)
    ]
    has_content = destination.exists() and destination.stat().st_size > 0
    if has_content:
        with destination.open("r", newline="", encoding="utf-8-sig") as handle:
            existing_header = next(csv.reader(handle), [])
        if existing_header != fields:
            raise ValueError(
                f"Existing catalogue header does not match the current "
                f"{len(fields)}-column schema: {destination}"
            )
    with destination.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not has_content:
            writer.writeheader()
        writer.writerows(rows)
    return {
        "output_csv": str(destination),
        "appended_rows": len(rows),
        "columns": len(fields),
    }


def _polarization_extension_fields() -> list[str]:
    shared = [
        "pol_slice",
        "pol_component",
        "pol_component_start_ms",
        "pol_component_stop_ms",
        "pol_component_width_err_ms",
        "pol_offpulse_side",
        "pol_stokes_mapping",
        "pol_calibrator_u_sign",
        "pol_rm_convention",
        "pol_rm_algorithm_family",
        "pol_RM_band_choice_min",
        "pol_RM_band_choice_max",
        "pol_RM_band_choice_span",
        "pol_noise_npz",
        "pol_noise_same_day",
        "pol_status",
    ]
    repeated: list[str] = []
    for suffix in _FASTCAL_POL_SUFFIX.values():
        repeated.extend(
            [
                f"pol_LowFreq_{suffix}",
                f"pol_UppFreq_{suffix}",
                f"RM_{suffix}",
                f"RM_err_low_{suffix}",
                f"RM_err_high_{suffix}",
                f"RM_mc_success_{suffix}",
                f"Lfrac_{suffix}",
                f"Lfrac_err_{suffix}",
                f"Vfrac_signed_{suffix}",
                f"Vfrac_err_{suffix}",
                f"fullpol_flux_Jy_{suffix}",
                f"fullpol_flux_err_Jy_{suffix}",
                f"fullpol_fluence_Jy_ms_{suffix}",
                f"fullpol_fluence_err_Jy_ms_{suffix}",
            ]
        )
    return shared + repeated


def append_polarization_to_fastcal(
    fastcal_csv: str | Path,
    runs: Sequence[AnalysisRun],
    output_csv: str | Path,
    *,
    match_tolerance_s: float = 0.002,
) -> dict[str, Any]:
    """Preserve FASTcal's 73 columns and append full-polarization results.

    Catalogue rows are matched by date, FITS number, raw TOA, and the
    one-based ``toa_split`` component number.  ``ALL`` remains in the internal
    long table because the legacy FASTcal catalogue has no corresponding row.
    The input table is never overwritten.
    """
    source = Path(fastcal_csv).expanduser().resolve()
    destination = Path(output_csv).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        original_fields = list(reader.fieldnames or [])
        catalogue_rows = [dict(row) for row in reader]
    if not original_fields:
        raise ValueError(f"FASTcal table has no header: {source}")

    groups: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for run in runs:
        by_component: dict[str, list[dict[str, Any]]] = {}
        for row in run.rows:
            if row["component_id"] == "ALL":
                continue
            by_component.setdefault(str(row["component_id"]), []).append(row)
        for component_rows in by_component.values():
            groups.append((component_rows[0], component_rows))

    matched_catalogue_indices: set[int] = set()
    unmatched_components: list[str] = []
    for representative, component_rows in groups:
        component_id = str(representative["component_id"])
        try:
            burst_number = int(component_id.removeprefix("P"))
        except ValueError:
            unmatched_components.append(f"{representative['slice']}::{component_id}")
            continue
        candidates: list[tuple[float, int]] = []
        predicted_split_toa = float(representative["corrected_toa_s"]) + float(
            representative["component_peak_ms"]
        ) / 1000.0
        for index, catalogue in enumerate(catalogue_rows):
            try:
                same_key = (
                    str(catalogue.get("date", "")) == str(representative["date"])
                    and int(float(catalogue.get("filenum", "nan")))
                    == int(representative["file_number"])
                    and int(float(catalogue.get("BurstNum", "nan"))) == burst_number
                    and abs(float(catalogue.get("raw_ToA", "nan")) - float(representative["raw_toa_s"]))
                    <= match_tolerance_s
                )
            except (TypeError, ValueError):
                same_key = False
            if same_key:
                try:
                    distance = abs(float(catalogue.get("splitToA", "nan")) - predicted_split_toa)
                except (TypeError, ValueError):
                    distance = np.inf
                candidates.append((distance, index))
        if not candidates:
            unmatched_components.append(f"{representative['slice']}::{component_id}")
            continue
        _, index = min(candidates)
        matched_catalogue_indices.add(index)
        target = catalogue_rows[index]
        target.update(
            {
                "pol_slice": representative["slice"],
                "pol_component": component_id,
                "pol_component_start_ms": representative["component_start_ms"],
                "pol_component_stop_ms": representative["component_stop_ms"],
                "pol_component_width_err_ms": representative["component_width_err_ms"],
                "pol_offpulse_side": representative["offpulse_side"],
                "pol_stokes_mapping": representative["stokes_mapping"],
                "pol_calibrator_u_sign": representative["calibrator_u_sign"],
                "pol_rm_convention": representative["rm_convention"],
                "pol_rm_algorithm_family": representative.get(
                    "rm_algorithm_family",
                    "time-resolved coherent derotation search; not QU fitting",
                ),
                "pol_RM_band_choice_min": representative.get(
                    "rm_band_choice_min_rad_m2", np.nan
                ),
                "pol_RM_band_choice_max": representative.get(
                    "rm_band_choice_max_rad_m2", np.nan
                ),
                "pol_RM_band_choice_span": representative.get(
                    "rm_band_choice_span_rad_m2", np.nan
                ),
                "pol_noise_npz": representative["noise_npz"],
                "pol_noise_same_day": representative["noise_same_day"],
                "pol_status": representative["analysis_status"],
            }
        )
        for item in component_rows:
            suffix = _FASTCAL_POL_SUFFIX.get(str(item["band_method"]))
            if suffix is None:
                continue
            target.update(
                {
                    f"pol_LowFreq_{suffix}": item["band_low_MHz"],
                    f"pol_UppFreq_{suffix}": item["band_high_MHz"],
                    f"RM_{suffix}": item["rm_rad_m2"],
                    f"RM_err_low_{suffix}": item["rm_err_low_rad_m2"],
                    f"RM_err_high_{suffix}": item["rm_err_high_rad_m2"],
                    f"RM_mc_success_{suffix}": item["rm_mc_success"],
                    f"Lfrac_{suffix}": item["linear_fraction"],
                    f"Lfrac_err_{suffix}": item["linear_fraction_err"],
                    f"Vfrac_signed_{suffix}": item["circular_fraction"],
                    f"Vfrac_err_{suffix}": item["circular_fraction_err"],
                    f"fullpol_flux_Jy_{suffix}": item["peak_flux_Jy"],
                    f"fullpol_flux_err_Jy_{suffix}": item["peak_flux_err_Jy"],
                    f"fullpol_fluence_Jy_ms_{suffix}": item["fluence_Jy_ms"],
                    f"fullpol_fluence_err_Jy_ms_{suffix}": item["fluence_err_Jy_ms"],
                }
            )

    extension_fields = _polarization_extension_fields()
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=original_fields + extension_fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(catalogue_rows)
    return {
        "output_csv": str(destination),
        "catalogue_rows": len(catalogue_rows),
        "matched_components": len(matched_catalogue_indices),
        "unmatched_components": unmatched_components,
        "original_columns": len(original_fields),
        "appended_columns": len(extension_fields),
    }


__all__ = [
    "AnalysisConfig",
    "AnalysisRun",
    "BandEstimate",
    "CalibrationContext",
    "ComponentWindow",
    "FASTCAL_CATALOGUE_FIELDS",
    "FullPolIntensityPulse",
    "IndexedSlice",
    "PulseTableEntry",
    "analyse_fullpol_slice",
    "analyse_many",
    "append_fullpol_catalogue",
    "append_polarization_to_fastcal",
    "build_fullpol_catalogue_rows",
    "compute_fast_gain",
    "discover_indexed_slices",
    "load_calibration_cache",
    "load_pulse_table",
    "prepare_calibration",
    "save_calibration_cache",
    "write_fullpol_catalogue",
]
