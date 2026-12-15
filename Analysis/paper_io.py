"""Resolve paper inputs and compare recomputed data with the published CSVs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import warnings
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "Results" / "Processed"
DEFAULT_OUTPUT = ROOT / "Outputs" / "Paper"

# Exact reanalysis on macOS arm64 (CPython 3.12.15, NumPy 2.3.5).
# Only the four Figure I.3 percentile columns differ from the publication.
# See Documentation/data_description.md for the comparison and seed.
ARM_BOOTSTRAP_SHA256 = "9af1071d2bb3b8662381be9aa9ff6ffbbd1178b6ffef4858a96af3b656e11247"

# Published SHA-256 digests (CRLF record separators) and unique row keys.
FILES = {
    "main-supplement-trajectory-source.csv": (
        "42dc472dd4a22c420a200659f41ab31e7659fdcdc3e2ad2b9780e70f649d63be", "geometry method t"),
    "main-endpoint-source.csv": (
        "6b0b20f1fba9d0eba37ccf77e5b97242eb4e0a0d71905a7f7a0c7b85b7a7f3c7", "geometry method trial_id"),
    "sweep-means.csv": (
        "f08650a4416f29294b1817dd97cbec564330b1be0dc3afa3a1e533316a3bff64", "study geometry d s method"),
    "sweep-endpoints.csv": (
        "5d4cc9a8ef1ea7caf46e78695a14638a5115c87059eb2458f68e4782011a7506", "study geometry d s method trial_id"),
    "figure-h1-data.csv": (
        "890543ef3567f17d28400449ee1ed5749e175a162c3526c7380d5c1b5fdd0692", "trial_id k"),
    "dense-phase-bins.csv": (
        "3a85b75260b3c8c18633c7e2dee99b0bbd420977d946f5f865cb1172c05b0b4b", "config_hash k"),
    "dense-observations.csv": (
        "f133fde87e3f66717742c3f5d22d854740a09094be9068a3c7303b9cc143325d", "config_hash"),
    "dense-errors-summary.csv": (
        "ae4b3bd23f5c9e1b4582d9abadf2ed651a25557bd7167a27462b58ea215ef478", "config_hash"),
    "qae-compiled-resources.csv": (
        "09282bd7f98a0590d2da1ee2986cb1bf7e271c232a42f69652dfa9c270f860e0", "M"),
}


def arguments(description, *, figures=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Directory of processed CSV files (default Results/Processed)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Destination for generated files (default Outputs/Paper)")
    if figures:
        parser.add_argument("--formats", nargs="+", choices=("pdf", "png", "svg"), default=["pdf"],
                            help="Figure export formats (default pdf)")
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to((ROOT / "Results").resolve()) or args.output_dir == args.data_dir:
        parser.error("Choose an output directory separate from Results and the input data")
    return args


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches(actual, reference):
    if actual == reference:
        return True
    if actual is None:
        return False
    try:
        # Compare integer values exactly, including query counts above 2**53.
        if reference.isdecimal():
            return Decimal(actual) == Decimal(reference)
        return math.isclose(float(actual), float(reference), rel_tol=1e-10, abs_tol=1e-13)
    except (InvalidOperation, ValueError):
        return False


def read_csv(folder, name):
    """Verify the published bytes or compare a recomputation row by row."""
    path = folder / name
    digest, keys = FILES[name]
    raw = path.read_bytes()
    canonical = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    actual_digest = hashlib.sha256(canonical).hexdigest()
    if actual_digest == digest:
        return rows

    require(folder.resolve() != DEFAULT_DATA.resolve(), f"Changed reference data in {name}")
    reference = read_csv(DEFAULT_DATA, name)
    if name == "dense-errors-summary.csv" and actual_digest == ARM_BOOTSTRAP_SHA256:
        warnings.warn(
            "Using the verified macOS arm64 bootstrap for Figure I.3. Point estimates "
            "match the paper. Interval endpoints differ by at most 0.000389 reward "
            "units. Use Results/Processed for the published intervals.",
            RuntimeWarning,
        )
        return rows
    fields = keys.split()

    def key(row):
        return tuple(row[k] for k in fields)

    by_key = {key(row): row for row in rows}
    require(len(rows) == len(by_key) == len(reference), f"Duplicate or missing rows in {name}")
    ordered = []
    for expected in reference:
        identity = key(expected)
        require(identity in by_key, f"Missing row {identity} in {name}")
        row = by_key[identity]
        # Simulator timing is specific to the host and does not enter any plotted value.
        for field in expected.keys() - {"elapsed_seconds", "cpu_seconds"}:
            require(matches(row.get(field), expected[field]), f"Mismatch in {name} at {identity}, {field}")
        ordered.append(row)
    return ordered


def write_table(output, name, lines):
    output.mkdir(parents=True, exist_ok=True)
    (output / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
