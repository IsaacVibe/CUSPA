#!/usr/bin/env python3
"""Chronologically combine contiguous four-polarization FAST PSRFITS files."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from astropy.io import fits


FITS_BLOCK_SIZE = 2880
REQUIRED_SUBINT_KEYS = ("NAXIS1", "NPOL", "NCHAN", "NSBLK", "TBIN", "POL_TYPE", "NBITS")
REQUIRED_PRIMARY_KEYS = ("OBSFREQ", "OBSBW", "OBSNCHAN")


@dataclass(frozen=True)
class FITSPart:
    path: Path
    file_sequence: int
    nrows: int
    row_bytes: int
    nsuboffs: int
    tsubint_s: float
    start_mjd: float
    data_shape: tuple[int, ...]
    file_size: int

    @property
    def stop_subint(self) -> int:
        return self.nsuboffs + self.nrows

    @property
    def duration_s(self) -> float:
        return self.nrows * self.tsubint_s


def _file_sequence(path: Path) -> int:
    """Return the trailing integer in names such as ``..._2228.fits``."""
    match = re.search(r"(\d+)$", path.stem)
    if match is None:
        raise ValueError(
            f"{path}: filename must end in a numeric file sequence, e.g. '_2228.fits'."
        )
    return int(match.group(1))


def read_filelist(filelist: str | Path) -> list[Path]:
    """Read paths, resolving relative entries against the file-list directory."""
    list_path = Path(filelist).expanduser().resolve()
    paths: list[Path] = []
    for line_number, raw_line in enumerate(list_path.read_text(encoding="utf-8").splitlines(), 1):
        entry = raw_line.strip()
        if not entry or entry.startswith("#"):
            continue
        candidate = Path(entry).expanduser()
        if not candidate.is_absolute():
            candidate = list_path.parent / candidate
        candidate = candidate.resolve()
        if candidate.suffix.lower() not in {".fits", ".fit"}:
            raise ValueError(f"Line {line_number} is not a FITS path: {entry}")
        if not candidate.is_file():
            raise FileNotFoundError(f"Line {line_number} does not exist: {candidate}")
        paths.append(candidate)
    if not paths:
        raise ValueError(f"No FITS files found in {list_path}.")
    if len(set(paths)) != len(paths):
        raise ValueError("The file list contains duplicate FITS paths.")
    return paths


def _start_mjd(header: fits.Header) -> float:
    return float(
        int(header["STT_IMJD"])
        + (float(header["STT_SMJD"]) + float(header.get("STT_OFFS", 0.0))) / 86400.0
    )


def inspect_part(path: str | Path) -> tuple[FITSPart, fits.Header, fits.Header, fits.ColDefs]:
    """Read structural metadata without loading the multi-gigabyte DATA column."""
    resolved = Path(path).resolve()
    with fits.open(resolved, memmap=True, lazy_load_hdus=True) as hdul:
        if len(hdul) != 2 or not isinstance(hdul[1], fits.BinTableHDU):
            raise ValueError(f"{resolved}: expected exactly PRIMARY + one SUBINT binary table.")
        primary = hdul[0].header.copy()
        subint = hdul[1].header.copy()
        if int(subint.get("PCOUNT", 0)) != 0:
            raise ValueError(f"{resolved}: variable-length table heap (PCOUNT != 0) is unsupported.")
        if str(subint.get("POL_TYPE", "")).strip().upper() != "AABBCRCI":
            raise ValueError(
                f"{resolved}: expected POL_TYPE='AABBCRCI', got {subint.get('POL_TYPE')!r}."
            )
        data_shape = tuple(int(value) for value in hdul[1].data["DATA"].shape)
        if len(data_shape) != 5 or data_shape[2] != 4:
            raise ValueError(f"{resolved}: expected full-pol DATA shape [subint,NSBLK,4,NCHAN,1], got {data_shape}.")
        nrows = int(subint["NAXIS2"])
        tsubint = float(hdul[1].data["TSUBINT"][0])
        if not np.allclose(
            np.asarray(hdul[1].data["TSUBINT"], dtype=float), tsubint, rtol=0, atol=1e-12
        ):
            raise ValueError(f"{resolved}: TSUBINT varies within the file.")
        part = FITSPart(
            path=resolved,
            file_sequence=_file_sequence(resolved),
            nrows=nrows,
            row_bytes=int(subint["NAXIS1"]),
            nsuboffs=int(subint.get("NSUBOFFS", 0)),
            tsubint_s=tsubint,
            start_mjd=_start_mjd(primary),
            data_shape=data_shape,
            file_size=resolved.stat().st_size,
        )
        return part, primary, subint, hdul[1].columns


def _same_value(left: Any, right: Any) -> bool:
    if isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating)):
        return bool(np.isclose(float(left), float(right), rtol=0, atol=1e-12))
    return left == right


def inspect_and_order(paths: Iterable[str | Path]) -> tuple[list[FITSPart], fits.Header, fits.Header]:
    """Validate formats and require contiguous trailing filename sequences."""
    inspected = [inspect_part(path) for path in paths]
    inspected.sort(key=lambda item: (item[0].file_sequence, str(item[0].path)))
    first_part, first_primary, first_subint, first_columns = inspected[0]

    for part, primary, subint, columns in inspected[1:]:
        for key in REQUIRED_PRIMARY_KEYS:
            if not _same_value(first_primary.get(key), primary.get(key)):
                raise ValueError(f"{part.path}: primary header {key} differs from the first file.")
        for key in REQUIRED_SUBINT_KEYS:
            if not _same_value(first_subint.get(key), subint.get(key)):
                raise ValueError(f"{part.path}: SUBINT header {key} differs from the first file.")
        if columns.names != first_columns.names or [column.format for column in columns] != [
            column.format for column in first_columns
        ]:
            raise ValueError(f"{part.path}: binary-table column layout differs from the first file.")

    parts = [item[0] for item in inspected]
    for previous, current in zip(parts, parts[1:]):
        if current.file_sequence != previous.file_sequence + 1:
            raise ValueError(
                f"Non-contiguous filename sequence: {previous.path.name} is "
                f"#{previous.file_sequence}, but {current.path.name} is #{current.file_sequence}."
            )
        if current.nsuboffs != previous.stop_subint:
            relationship = "gap" if current.nsuboffs > previous.stop_subint else "overlap"
            warnings.warn(
                f"NSUBOFFS mismatch ({relationship}) despite consecutive filenames: "
                f"{previous.path.name} implies next offset {previous.stop_subint}, but "
                f"{current.path.name} reports {current.nsuboffs}; continuing by filename order.",
                RuntimeWarning,
                stacklevel=2,
            )
    return parts, first_primary, first_subint


def _remove_checksums(header: fits.Header) -> None:
    for key in ("CHECKSUM", "DATASUM"):
        if key in header:
            del header[key]


def _create_empty_output(
    output_path: Path,
    primary_header: fits.Header,
    subint_header: fits.Header,
    *,
    total_rows: int,
    first_nsuboffs: int,
) -> None:
    """Create a correctly sized fixed-row FITS table without allocating it in RAM."""
    primary = primary_header.copy()
    subint = subint_header.copy()
    _remove_checksums(primary)
    _remove_checksums(subint)
    subint["NAXIS2"] = int(total_rows)
    subint["NSUBOFFS"] = int(first_nsuboffs)
    row_bytes = int(subint["NAXIS1"])
    data_bytes = row_bytes * total_rows
    padded_data_bytes = ((data_bytes + FITS_BLOCK_SIZE - 1) // FITS_BLOCK_SIZE) * FITS_BLOCK_SIZE
    primary_bytes = primary.tostring(sep="", endcard=True, padding=True).encode("ascii")
    subint_bytes = subint.tostring(sep="", endcard=True, padding=True).encode("ascii")
    with output_path.open("wb") as stream:
        stream.write(primary_bytes)
        stream.write(subint_bytes)
        stream.seek(padded_data_bytes - 1, os.SEEK_CUR)
        stream.write(b"\0")


def combine_fullpol_fits(
    filelist: str | Path,
    output: str | Path | None = None,
    *,
    chunk_rows: int = 1,
    overwrite: bool = False,
    check_only: bool = False,
) -> dict[str, Any]:
    """Validate and combine a file list; return a JSON-serializable summary."""
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive.")
    list_path = Path(filelist).expanduser().resolve()
    paths = read_filelist(list_path)
    parts, primary_header, subint_header = inspect_and_order(paths)
    total_rows = sum(part.nrows for part in parts)
    row_bytes = parts[0].row_bytes
    estimated_bytes = (
        len(primary_header.tostring(padding=True))
        + len(subint_header.tostring(padding=True))
        + ((row_bytes * total_rows + FITS_BLOCK_SIZE - 1) // FITS_BLOCK_SIZE) * FITS_BLOCK_SIZE
    )
    output_path = (
        Path(output).expanduser().resolve()
        if output is not None
        else list_path.with_name("combined_fullpol.fits")
    )
    summary: dict[str, Any] = {
        "filelist": str(list_path),
        "output": str(output_path),
        "n_files": len(parts),
        "ordered_files": [str(part.path) for part in parts],
        "file_sequences": [part.file_sequence for part in parts],
        "first_nsuboffs": parts[0].nsuboffs,
        "last_stop_subint": parts[-1].stop_subint,
        "total_subints": total_rows,
        "tsubint_s": parts[0].tsubint_s,
        "total_duration_s": sum(part.duration_s for part in parts),
        "data_shape": [total_rows, *parts[0].data_shape[1:]],
        "estimated_output_bytes": estimated_bytes,
        "check_only": bool(check_only),
    }
    if check_only:
        return summary
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {output_path}; pass --overwrite to replace it.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output_path.parent).free
    if free_bytes < estimated_bytes:
        raise OSError(
            f"Insufficient free space: need about {estimated_bytes / 1024**3:.2f} GiB, "
            f"have {free_bytes / 1024**3:.2f} GiB."
        )

    partial_path = output_path.with_name(output_path.name + ".partial")
    if partial_path.exists():
        raise FileExistsError(f"Partial output already exists: {partial_path}")
    try:
        _create_empty_output(
            partial_path,
            primary_header,
            subint_header,
            total_rows=total_rows,
            first_nsuboffs=parts[0].nsuboffs,
        )
        destination_row = 0
        with fits.open(partial_path, mode="update", memmap=True, lazy_load_hdus=False) as destination:
            for part in parts:
                with fits.open(part.path, memmap=True, lazy_load_hdus=False) as source:
                    for source_start in range(0, part.nrows, chunk_rows):
                        source_stop = min(source_start + chunk_rows, part.nrows)
                        count = source_stop - source_start
                        destination[1].data[destination_row : destination_row + count] = source[1].data[
                            source_start:source_stop
                        ]
                        # Input FAST files reset OFFS_SUB in every file.  Use
                        # rows actually written—not potentially inconsistent
                        # source NSUBOFFS—to form a continuous combined axis.
                        source_local_row = source_start
                        rows_before_part = destination_row - source_local_row
                        offset_s = rows_before_part * part.tsubint_s
                        destination[1].data["OFFS_SUB"][destination_row : destination_row + count] += offset_s
                        destination_row += count
            destination.flush(output_verify="exception")
        os.replace(partial_path, output_path)
    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise
    summary["check_only"] = False
    summary["written_bytes"] = output_path.stat().st_size
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filelist", help="Text file produced by: ls <required FITS files> > filelist.txt")
    parser.add_argument(
        "-o", "--output", default=None, help="Output FITS (default: combined_fullpol.fits beside filelist)."
    )
    parser.add_argument("--chunk-rows", type=int, default=1, help="Rows copied per chunk; one FAST row is about 16 MiB.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output after validation.")
    parser.add_argument("--check-only", action="store_true", help="Validate, sort, and report without writing output.")
    return parser


def _format_bytes(value: int) -> str:
    """Format a byte count for concise command-line reporting."""
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TiB"


def _print_summary(summary: dict[str, Any]) -> None:
    """Print the small set of values needed to review a combine operation."""
    if summary["check_only"]:
        print("Data OK")
        print(f"Files: {summary['n_files']}")
        print(f"File sequence: {summary['file_sequences'][0]}-{summary['file_sequences'][-1]}")
        print(f"Subints: {summary['total_subints']}")
        print(f"Duration: {summary['total_duration_s']:.6f} s")
        print(f"Output size estimate: {_format_bytes(summary['estimated_output_bytes'])}")
        return
    print("Combine complete")
    print(f"Output: {summary['output']}")
    print(f"Files: {summary['n_files']}")
    print(f"Shape: {tuple(summary['data_shape'])}")
    print(f"Duration: {summary['total_duration_s']:.6f} s")
    print(f"Size: {_format_bytes(summary['written_bytes'])}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        summary = combine_fullpol_fits(
            args.filelist,
            output=args.output,
            chunk_rows=args.chunk_rows,
            overwrite=args.overwrite,
            check_only=args.check_only,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
