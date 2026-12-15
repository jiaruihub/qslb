"""Rebuild the nine manuscript CSV files from the five 2.1.0 data assets.

Run from the repository root with Python 3.12 and the experiment dependencies.
    python -B Analysis/extract_results.py --assets-dir ../ReleaseAssets --output-dir Outputs/Processed

Each archive is read in order, one result at a time. Only manifest.json and
Results/ are used. The analysis never reads precomputed reports or reference CSVs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tarfile
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Experiments.banditbench.config import digest
from extract_circuits import circuit_tables


STUDIES = {"Main": 180, "Sparsity": 720, "Dimension": 900, "CircuitRequests": 24, "CircuitNoiseDense": 48}
SETTINGS = {
    "Main": [(64, 2)],
    "Sparsity": [(64, s) for s in (1, 2, 4, 8)],
    "Dimension": [(d, 2) for d in (16, 32, 64, 128, 256)],
}
METHODS = {"cube": ("pb", "estc", "warm-popart"), "ball": ("pdr", "estc", "warm-popart")}
TRIALS = range(30)
T = 10**16
GRID = [0] + [m * 10**j for j in range(16) for m in range(1, 10)] + [T]


def asset_paths(directory):
    """Validate the five digests when the release checksum list is present."""
    paths = {name: directory / f"{name}-2.1.0.tar.gz" for name in STUDIES}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing assets in {directory} — {', '.join(missing)}")
    index = directory / "checksums.sha256"
    if index.is_file():
        checksums = {}
        for line in index.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                checksum, name = line.split(maxsplit=1)
                checksums[Path(name.lstrip("*")).name] = checksum.lower()
        for path in paths.values():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksums.get(path.name):
                    raise ValueError(f"Missing or incorrect checksum for {path.name}")
    else:
        print("No checksums.sha256 found. Only internal consistency checks will run.")
    return paths


def result_path(task):
    key = task["config_hash"]
    if "trial_id" in task:
        method = task["config"]["algorithm"]["variant"]
        return f"Results/{key}/{method}/{task['trial_id']}.json"
    return f"Results/{key}/result.json"


def records(study, path):
    """Match each result to exactly one manifest entry without unpacking it."""
    print(f"Reading {study} ({STUDIES[study]} tasks)", flush=True)
    remaining = None
    with tarfile.open(path, "r|gz", bufsize=65536) as archive:
        for member in archive:
            if member.isdir():
                continue
            name = member.name.removeprefix("./")
            if name == "manifest.json":
                if remaining is not None or not member.isfile():
                    raise ValueError(f"Invalid manifest in {study}")
                manifest = json.load(archive.extractfile(member))
                tasks = manifest["tasks"]
                remaining = {result_path(t): t for t in tasks}
                if (manifest["provenance"]["implementation_version"] != "2.1.0"
                        or len(remaining) != len(tasks) or len(tasks) != STUDIES[study]
                        or {t["task_id"] for t in tasks} != set(range(len(tasks)))
                        or any(digest(t["config"]) != t["config_hash"] for t in tasks)):
                    raise ValueError(f"Inconsistent task list in {study}")
            elif name.startswith("Results/"):
                if not member.isfile() or remaining is None or name not in remaining:
                    raise ValueError(f"Unexpected or duplicate entry in {study} — {name}")
                task = remaining.pop(name)
                result = json.load(archive.extractfile(member))
                if any(result.get(k) != v for k, v in task.items()):
                    raise ValueError(f"Result differs from its manifest entry in {study} — {name}")
                yield result
    if remaining is None or remaining:
        raise ValueError(f"Incomplete study archive for {study}")


def phase_rows(result):
    """Aggregate consecutive ledger segments before averaging across trials."""
    ledger = result["ledger"]
    blocks = [(label, list(group)) for label, group in
              groupby(ledger["segments"], key=lambda seg: seg["phase"])]
    initialization = ["scale_descent", "full_bisection_initialization"]
    phase = ["detection", "incumbent_estimation", "refinement"]
    # The budget expires during detection in phase 7. Keep it for accounting.
    if [label for label, _ in blocks] != initialization + 7 * phase + ["detection"]:
        raise ValueError(f"Unexpected Main PDR stages for trial {result['trial_id']}")
    initial = math.fsum(float(seg["regret"]) for _, group in blocks[:2] for seg in group)
    terminal = float(ledger["regret"])
    rows = []
    for k in range(8):
        segments = [seg for _, group in blocks[2 + 3*k:5 + 3*k] for seg in group]
        q = sum(int(seg["queries"]) for seg in segments)
        regret = math.fsum(float(seg["regret"]) for seg in segments)
        if q <= 0 or q != segments[-1]["end_t"] - segments[0]["end_t"] + segments[0]["queries"]:
            raise ValueError("Noncontiguous phase ledger")
        rows.append(dict(trial_id=result["trial_id"], k=k, complete=k < 7, rho=2**-k / 11,
                         queries=q, regret=regret, gap=regret / q, initialization_regret=initial,
                         terminal=terminal))
    if not math.isclose(initial + math.fsum(r["regret"] for r in rows), terminal, rel_tol=1e-13):
        raise ValueError("PDR phase regrets do not sum to the terminal regret")
    return rows


def trajectory_rows(geometry, method, values):
    """Summarize 30 trial prefixes without refitting policies at earlier budgets."""
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    se = sd / math.sqrt(len(values))
    low, high = np.percentile(values, (5, 95), axis=0)
    for i, time in enumerate(GRID):
        col = values[:, i]
        yield dict(geometry=geometry, method=method, t=time, n=len(values),
                   mean_regret=f"{mean[i]:.17g}", sample_sd_ddof1=f"{sd[i]:.17g}",
                   mean_standard_error=f"{se[i]:.17g}", trial_quantile_05=f"{low[i]:.17g}",
                   trial_quantile_95=f"{high[i]:.17g}", mean_minus_sd=f"{mean[i]-sd[i]:.17g}",
                   mean_plus_sd=f"{mean[i]+sd[i]:.17g}", zero_trials=int(np.count_nonzero(col == 0)),
                   minimum_observed_regret=f"{col.min():.17g}", maximum_observed_regret=f"{col.max():.17g}")


def adaptive_tables(paths):
    main, trajectories, phases, endpoints, means = [], [], [], [], []
    for study, settings in SETTINGS.items():
        groups = defaultdict(dict)
        paired = {}
        for result in records(study, paths[study]):
            cfg = result["config"]
            inst, seeds = cfg["instance"], cfg["seeds"]
            geo, d, s = inst["geometry"], inst["d"], inst["s0"]
            method = cfg["algorithm"]["variant"]
            trial = result["trial_id"]
            instance = result["evaluation"]["instance_id"]
            points = result["trajectory"]["points"]
            values = np.array([float(point["regret"]) for point in points])
            if (result["run_status"] not in ("completed", "completed_budget_prefix")
                    or result["queries_used"] != T or [p["t"] for p in points] != GRID
                    or values[0] != 0 or not np.isfinite(values).all() or np.any(np.diff(values) < 0)
                    or values[-1] != float(result["terminal_regret"])):
                raise ValueError(f"Incomplete or inconsistent trajectory for {study} task {result['task_id']}")
            # Pair only within a study and a setting. Repeated draws across trials are valid.
            pair = geo, d, s, trial
            group = groups[geo, d, s, method]
            if not instance or paired.setdefault(pair, instance) != instance or trial in group:
                raise ValueError(f"Invalid pairing for {study} at {pair}")
            if study == "Main":
                group[trial] = (instance, result["terminal_regret"], values)
                if method == "pdr":
                    phases.extend(phase_rows(result))
            else:
                group[trial] = values[-1]
                endpoints.append(dict(study=study, geometry=geo, d=d, s=s, method=method,
                                      task_id=result["task_id"], trial_id=trial, instance_id=instance,
                                      test_root=seeds["test_root"], config_hash=result["config_hash"],
                                      T=T, regret=points[-1]["regret"], elapsed_seconds=result["elapsed_seconds"],
                                      cpu_seconds=result["cpu_seconds"], instance_group_id=seeds["instance_group_id"]))
        expected = [(g, d, s, m) for g in METHODS for d, s in settings for m in METHODS[g]]
        if set(groups) != set(expected) or any(set(v) != set(TRIALS) for v in groups.values()):
            raise ValueError(f"Unexpected method, parameter or trial grid for {study}")
        for geo, d, s, method in (expected if study == "Main" else sorted(expected)):
            group = groups[geo, d, s, method]
            if study == "Main":
                for trial in TRIALS:
                    identity, endpoint, _ = group[trial]
                    main.append(dict(geometry=geo, method=method, trial_id=trial, instance_id=identity,
                                     endpoint_regret=endpoint, T=T))
                series = np.array([group[i][2] for i in TRIALS])
                trajectories.extend(trajectory_rows(geo, method, series))
            else:
                v = np.array([group[i] for i in TRIALS])
                means.append(dict(study=study, geometry=geo, d=d, s=s, method=method, n=len(v), T=T,
                                  mean_regret=v.mean(), sd_regret=v.std(ddof=1), median_regret=np.median(v),
                                  minimum=v.min(), maximum=v.max()))
    phases.sort(key=lambda row: (row["trial_id"], row["k"]))
    endpoints.sort(key=lambda row: (row["study"] == "Dimension", row["task_id"]))
    return {"main-endpoint-source.csv": main, "main-supplement-trajectory-source.csv": trajectories,
            "figure-h1-data.csv": phases, "sweep-endpoints.csv": endpoints, "sweep-means.csv": means}


def extract(paths, output_dir):
    tables = adaptive_tables(paths)
    tables.update(circuit_tables(records("CircuitRequests", paths["CircuitRequests"]),
                                 records("CircuitNoiseDense", paths["CircuitNoiseDense"])))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\r\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {name} ({len(rows):,} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets-dir", type=Path, default=ROOT.parent / "ReleaseAssets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Outputs" / "Processed")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to((ROOT / "Results").resolve()) or output == args.assets_dir.resolve():
        parser.error("Choose an output directory separate from Results and the input assets")
    extract(asset_paths(args.assets_dir), output)


if __name__ == "__main__":
    main()
