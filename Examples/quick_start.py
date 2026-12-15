"""Run one small CPU trial per geometry through the 2.1.0 command-line interface."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 100_000


def experiments(*args):
    command = [sys.executable, "-B", "-X", "utf8", "-m", "Experiments", *map(str, args)]
    run = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8")
    if run.returncode:
        raise SystemExit(f"Experiments exited with code {run.returncode}.\n{run.stdout}")
    return run.stdout


def example(geometry, method, directory):
    config = directory / f"{method}.json"
    with TemporaryDirectory(dir=directory) as work:
        candidate = Path(work) / config.name
        experiments("example", "--geometry", geometry, "--method", method, "--d", 4, "--s", 1,
                    "--T", BUDGET, "--backend", "ideal", "--resource-profile", "test",
                    "--global-delta", "0.01", "--confidence-rule", "fixed", "--out", candidate)
        if config.exists():
            if config.read_bytes() != candidate.read_bytes():
                raise SystemExit(f"{config} differs. Choose a different --output-root.")
        else:
            with config.open("xb") as stream:
                stream.write(candidate.read_bytes())

    run = json.loads(experiments("single", "--config", config, "--output", directory / "Results",
                                 "--role", "diagnostic", "--resume"))
    result = json.loads(Path(run["path"]).read_bytes())
    if result["queries_used"] != BUDGET or not result["coverage"]["budget_execution_valid"]:
        raise SystemExit(f"{method} failed the budget or accounting check.")
    return {
        "method": method,
        "geometry": geometry,
        "status": result["run_status"],
        "queries": result["queries_used"],
        "completed_estimates": result["ledger"]["completed_qme_calls"],
        "completed_with_source_calls": sum(d["plan"]["q"] > 0 for d in result["diagnostics"]),
        "learning_target_reached": result["coverage"]["target_stages_reached"],
        "cumulative_pseudo_regret": float(result["terminal_regret"]),
        "result": Path(run["path"]).relative_to(directory).as_posix(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "Outputs",
                        help="parent of the Example directory (default: Outputs)")
    args = parser.parse_args()
    directory = args.output_root.resolve() / "Example"
    experiments("doctor")
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for geometry, method in (("cube", "pb"), ("ball", "pdr")):
        print(f"Checking {method.upper()} on the {geometry} ...", flush=True)
        row = example(geometry, method, directory)
        results.append(row)
        print(f"  {row['queries']:,} queries, {row['completed_estimates']} complete estimates "
              f"({row['completed_with_source_calls']} with source calls), status {row['status']}")
    summary = directory / "summary.json"
    summary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {summary}")
    print("This diagnostic can exhaust its budget before a learning phase finishes.")


if __name__ == "__main__":
    main()
