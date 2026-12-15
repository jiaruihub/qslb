# Reproducing the five 2.1.0 studies

Each study directory holds the original `manifest.json` from the corresponding review archive. These files record the original Linux environment. Keep them unchanged. Run the commands below from the repository root in a Python 3.12 environment. The original runs used Python 3.12.16.

## Start with a small local example

```sh
python -m pip install -r Experiments/requirements.lock.txt
python -B -m Experiments doctor
python -B Examples/quick_start.py
```

The [example](../Examples/quick_start.py) runs one PB trial on the hypercube and one PDR trial on the Euclidean ball using the ideal QAE sampler. Each has `d = 4`, `s = 1` and a budget of 100,000 queries. It checks the query budget and writes `Outputs/Example/summary.json` with links to the full results. Repeating the command reuses completed runs in the same environment. Use `--output-root Outputs/NewRun` for a new example.

A run can finish with `completed_budget_prefix`. The budget ended partway through a request and the policy received no estimate from that request. Completed estimates include trivial requests resolved by a range certificate at zero query cost. The summary counts estimates with source calls separately. A small budget can expire during initialization or detection. These two trials check that the implementation works on the local CPU.

## Select a study

| Study | Configurations | Tasks | Planned observations |
| --- | ---: | ---: | --- |
| [Main](Main/manifest.json) | 6 | 180 | 30 trials per method and geometry at d = 64, s = 2 |
| [Sparsity](Sparsity/manifest.json) | 24 | 720 | 30 trials per setting at d = 64 and s in {1, 2, 4, 8} |
| [Dimension](Dimension/manifest.json) | 30 | 900 | 30 trials per setting at s = 2 and d in {16, 32, 64, 128, 256} |
| [CircuitRequests](CircuitRequests/manifest.json) | 24 | 24 | 200 complete estimates per task, 4,800 total |
| [CircuitNoiseDense](CircuitNoiseDense/manifest.json) | 48 | 48 | 2,000 complete estimates per task, 96,000 total |

Each adaptive task is one trial of one method at one setting. PB or PDR, ESTC and Warm-PopArt share each trial's instance within a geometry and setting. All three studies use the 146 prefix points of a fixed budget of 10^16 queries. Keep observations at d = 64 and s = 2 separate across studies. The Dimension manifest uses its own seed roots and a joint registry across dimensions. The empirical global failure budget is 0.01. See the [protocol](../Experiments/PROTOCOL.md) for assumptions and the distinction from the theoretical confidence schedule.

Each circuit task uses one mean from {−0.5, 0, 0.5}, one accuracy and failure target from {(0.5, 0.1), (0.25, 0.01)}, and one two-qubit noise rate. The four CircuitRequests rates are 0, 0.0001, 0.001 and 0.01. CircuitNoiseDense adds 0.002, 0.003, 0.005 and 0.007. The one-qubit rate is one tenth of the two-qubit rate. Each complete estimate aggregates multiple QAE votes. These are fixed-request gate simulations. They support claims about estimation accuracy and resources at those settings.

## Prepare local manifests

```sh
python -B Configurations/prepare.py --all --check-only
python -B Configurations/prepare.py --all
```

The first command checks all five studies in memory. The second creates `Outputs/<Study>/manifest.json` for each. To prepare just one, run `python -B Configurations/prepare.py Main` or substitute another study name from the table. Preparation does not launch trials or evolve circuits.

[prepare.py](prepare.py) checks the SHA-256 digests of the original manifests and frozen source tree. It rebuilds the trial registry or request plans, compares all task definitions, order, hashes and random seeds against the original, records the local Python, package versions and platform, and calls the runtime's environment and configuration checks. The adaptive preflight records are regenerated locally. Preserve the paths and line endings of the archived inputs if moving them to another system. A source hash mismatch requires restoring the original files.

The script reuses an identical local manifest and refuses to replace a conflicting one. After changing environments, use a fresh directory such as `--output-root Outputs/NewRun` and replace `Outputs/` with `Outputs/NewRun/` in all subsequent commands. Keep the local manifest, raw results, checkpoint sidecars and reports together. The runner checks provenance again when starting or resuming. Differences in numerical libraries and platforms can affect floating-point results.

## Run and check a prepared study

The following blocks start full studies and can be expensive. Choose the relevant block after preparation. All commands use one worker and require no job scheduler. Append `--task-index 0` to a `run` or `circuit-run` command to execute just its first task. The index is zero-based. To pause cooperatively after a time allowance per task, add `--session-seconds 600`. Repeat the original command with `--resume` to continue. Finished tasks with matching provenance are skipped.

### Main

```sh
python -B -m Experiments doctor --manifest Outputs/Main/manifest.json
python -B -m Experiments run --manifest Outputs/Main/manifest.json --output Outputs/Main/Results --workers 1 --resume
python -B -m Experiments check-coverage --manifest Outputs/Main/manifest.json --output Outputs/Main/Results --out Outputs/Main/Reports/coverage.json
python -B -m Experiments summarize --manifest Outputs/Main/manifest.json --output Outputs/Main/Results --out Outputs/Main/Reports
```

### Sparsity

```sh
python -B -m Experiments doctor --manifest Outputs/Sparsity/manifest.json
python -B -m Experiments run --manifest Outputs/Sparsity/manifest.json --output Outputs/Sparsity/Results --workers 1 --resume
python -B -m Experiments check-coverage --manifest Outputs/Sparsity/manifest.json --output Outputs/Sparsity/Results --out Outputs/Sparsity/Reports/coverage.json
python -B -m Experiments summarize --manifest Outputs/Sparsity/manifest.json --output Outputs/Sparsity/Results --out Outputs/Sparsity/Reports
```

### Dimension

```sh
python -B -m Experiments doctor --manifest Outputs/Dimension/manifest.json
python -B -m Experiments run --manifest Outputs/Dimension/manifest.json --output Outputs/Dimension/Results --workers 1 --resume
python -B -m Experiments check-coverage --manifest Outputs/Dimension/manifest.json --output Outputs/Dimension/Results --out Outputs/Dimension/Reports/coverage.json
python -B -m Experiments summarize --manifest Outputs/Dimension/manifest.json --output Outputs/Dimension/Results --out Outputs/Dimension/Reports
```

### CircuitRequests

```sh
python -B -m Experiments doctor --manifest Outputs/CircuitRequests/manifest.json
python -B -m Experiments circuit-run --manifest Outputs/CircuitRequests/manifest.json --output Outputs/CircuitRequests/Results --workers 1 --resume
python -B -m Experiments circuit-summarize --manifest Outputs/CircuitRequests/manifest.json --output Outputs/CircuitRequests/Results --out Outputs/CircuitRequests/Reports
```

### CircuitNoiseDense

```sh
python -B -m Experiments doctor --manifest Outputs/CircuitNoiseDense/manifest.json
python -B -m Experiments circuit-run --manifest Outputs/CircuitNoiseDense/manifest.json --output Outputs/CircuitNoiseDense/Results --workers 1 --resume
python -B -m Experiments circuit-summarize --manifest Outputs/CircuitNoiseDense/manifest.json --output Outputs/CircuitNoiseDense/Results --out Outputs/CircuitNoiseDense/Reports
```

## Verify completion

- For adaptive studies, inspect `Reports/coverage.json`. Check `passed`, `counts.valid_budget_endpoints` and `counts.planned_tasks`. For a complete run the two counts match the task total above. Review `stage_coverage_passed` separately. The summary and `Reports/endpoints.csv` retain missing and incomplete denominators.
- For circuits, inspect `Reports/summary.json`. The number of completed tasks in `status_counts` should match `planned_tasks`. Compare `completed_full_estimator_repetitions` with `planned_full_estimator_repetitions` and the table above.
- A partial run leaves the other planned tasks missing in these reports. Keep the original denominators when reporting any subset.
