"""Create local 2.1.0 manifests without running studies or changing the originals."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE_SHA256 = "a2ec3f3d691f9210a61e8ee97a78ce3f4fe001118b8b6524db9e00d4efa24c6e"
# Each entry gives the archived manifest digest, number of configurations,
# number of tasks and number of complete circuit estimates (zero for bandits).
STUDIES = {
    "Main": ("938063f73ef7a8cbc12b6cc7d763960fab87d1229f66191b3c74014631f96cec", 6, 180, 0),
    "Sparsity": ("83ffb467bbc6c83cf689f03b890dea40df1ef86b358d21fafe8dbc1c96f039b5", 24, 720, 0),
    "Dimension": ("97ecbe0555cb720b1072f6ddeed5d126b40e7cb5ad9649ccdb9f217076da8abf", 30, 900, 0),
    "CircuitRequests": ("3e564b722d7e27e01407f89b38aebf6eadf54940036c550ec3a314eed9906e59", 24, 24, 4800),
    "CircuitNoiseDense": ("724bf53e4b845ecae78e2bac6171883dad346e49890ac2576c87d762fc2592e2", 48, 48, 96000),
}


def rebuild_bandits(reference):
    from Experiments.banditbench.config import freeze_tasks
    from Experiments.banditbench.manifests import assert_execution_role

    # A single registry across all five dimensions preserves the random streams.
    configs, counts = [], []
    for _, group in groupby(reference["tasks"], key=lambda t: t["config_hash"]):
        trials = list(group)
        configs.append(trials[0]["config"])
        counts.append(len(trials))
    local = freeze_tasks(configs, counts, reference["metadata"])
    assert_execution_role(local)
    if local["registries"] != reference["registries"]:
        raise ValueError("Instance or run registry changed")
    return local


def rebuild_circuits(reference, current):
    from Experiments.banditbench.circuit_experiments import _request_plan
    from Experiments.banditbench.config import digest

    # The built-in requests profile covers only four of the eight dense rates.
    local = {k: v for k, v in reference.items() if k not in {"tasks", "provenance"}}
    local.update(provenance=current, tasks=[])
    for index, original in enumerate(reference["tasks"]):
        config = original["config"]
        key = digest(config)
        seed = [config["seed_root"], *[int(key[i:i+8], 16) for i in range(0, 32, 8)], 2]
        local["tasks"].append(dict(task_id=index, config=config, config_hash=key,
                                   seed_sequence=seed, plan=_request_plan(config)))
    return local


def prepare(name, current):
    from Experiments.banditbench.doctor import inspect_environment

    checksum, configurations, tasks, estimates = STUDIES[name]
    raw = (HERE / name / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"{name} reference manifest differs from the archived bytes")
    reference = json.loads(raw)
    for field in ("source_sha256", "protocol_sha256", "implementation_version"):
        if current[field] != reference["provenance"][field]:
            raise ValueError(f"{name} has a different {field}")

    local = rebuild_circuits(reference, current) if estimates else rebuild_bandits(reference)
    if local["tasks"] != reference["tasks"] or local["provenance"] != current:
        raise ValueError(f"{name} task definitions, order, seeds, plans or environment changed")
    counts = (len({t["config_hash"] for t in local["tasks"]}), len(local["tasks"]),
              sum(t["config"].get("repetitions", 0) for t in local["tasks"]))
    if counts != (configurations, tasks, estimates):
        raise ValueError(f"Unexpected configuration, task or estimate count for {name}")

    # Use the same checks as 'python -m Experiments doctor --manifest ...'.
    report = inspect_environment(local)
    if not report["passed"]:
        failed = [h for h, row in report["configurations"].items() if not row["definition_ready"]]
        raise ValueError(f"{name} failed environment or configuration checks. Failed hashes: {failed}")
    if not estimates:
        local["preflight"] = report["configurations"]
    return local


def save_manifest(path, local):
    from Experiments.banditbench.config import canonical

    content = canonical(local)
    if path.exists():
        if canonical(json.loads(path.read_bytes())) != content:
            raise ValueError(f"{path} differs. Select a fresh --output-root for a new environment.")
        return "Verified existing"
    if path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError(f"{path.parent} contains other files. Select a fresh --output-root.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content + "\n")
    return "Prepared"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("study", nargs="?", choices=tuple(STUDIES))
    selection.add_argument("--all", action="store_true", help="prepare all five studies")
    parser.add_argument("--check-only", action="store_true", help="verify in memory without writing files")
    parser.add_argument("--output-root", type=Path, default=ROOT / "Outputs",
                        help="parent of the study directories (default: Outputs)")
    args = parser.parse_args()
    if not (ROOT / "Experiments" / "__main__.py").is_file():
        parser.error("Expected the frozen Experiments package beside Configurations")
    sys.path.insert(0, str(ROOT))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

    from Experiments.banditbench.doctor import inspect_environment

    report = inspect_environment()
    current = report["provenance"]
    if current["source_sha256"] != SOURCE_SHA256 or current["implementation_version"] != "2.1.0":
        parser.error("Frozen 2.1.0 source mismatch. Check file paths, contents and line endings.")
    if not report["passed"]:
        parser.error("Install the dependencies in Experiments/requirements.lock.txt")
    print(f"Verified source {SOURCE_SHA256} on Python {current['python']}")
    for name in STUDIES if args.all else [args.study]:
        try:
            local = prepare(name, current)
            path = args.output_root.resolve() / name / "manifest.json"
            if path.resolve().is_relative_to(HERE):
                raise ValueError("Keep generated outputs outside Configurations")
            status = "Verified" if args.check_only else save_manifest(path, local)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        _, configurations, tasks, estimates = STUDIES[name]
        details = f"{configurations} configurations, {tasks} tasks"
        if estimates:
            details += f", {estimates} complete estimates planned"
        print(f"{status} {name} ({details})" + ("" if args.check_only else f" at {path}"))


if __name__ == "__main__":
    main()
