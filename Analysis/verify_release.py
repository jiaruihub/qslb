"""Verify shipped code and inputs using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "a2ec3f3d691f9210a61e8ee97a78ce3f4fe001118b8b6524db9e00d4efa24c6e"
TASKS = {"Main": 180, "Sparsity": 720, "Dimension": 900,
         "CircuitRequests": 24, "CircuitNoiseDense": 48}


def check_source():
    """Mirror the frozen runtime's byte- and path-sensitive source signature."""
    base = ROOT / "Experiments"
    paths = list(base.glob("*.py"))
    for directory in ("banditbench", "cluster", "verification/2.1.0"):
        paths.extend(f for f in (base / directory).rglob("*")
                     if f.suffix in {".py", ".sh"} and
                     not set(f.relative_to(base).parts) & {".venv", "__pycache__", ".pytest_cache"})
    signature = hashlib.sha256()
    for f in sorted(paths) + [base / "requirements.lock.txt", base / "PROTOCOL.md"]:
        signature.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes())
    if signature.hexdigest() != SOURCE or len(paths) != 53:
        raise ValueError("Source hash mismatch. Check paths and line endings of the 55 frozen files.")
    print(f"Frozen source (55 files)  {SOURCE}")
    for name, n in TASKS.items():
        obj = json.loads((ROOT / "Configurations" / name / "manifest.json").read_bytes())
        provenance = obj["provenance"]
        if (len(obj["tasks"]) != n or provenance["implementation_version"] != "2.1.0"
                or provenance["source_sha256"] != SOURCE):
            raise ValueError(f"Inconsistent manifest for {name}")
    print("All five study manifests match the frozen implementation.")


def check_files(index, directory, expected_files):
    items = set()
    for line in index.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        path = (directory / name).resolve()
        if name in items or not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise ValueError(f"Invalid, repeated or missing file {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
        items.add(name)
    if len(items) != expected_files:
        raise ValueError(f"Unexpected number of entries in {index.name}")
    print(f"Verified {len(items)} files against {index.name}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, help="Optional folder with all five result archives")
    args = parser.parse_args()
    check_source()
    check_files(ROOT / "Results/checksums.sha256", ROOT, 22)
    if args.assets_dir:
        check_files(ROOT / "Results/release-assets.sha256", args.assets_dir, 5)
