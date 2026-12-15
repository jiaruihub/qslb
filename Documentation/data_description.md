# Data and checksums

## Files already in the repository

The [processed tables](../Results/Processed/) are sufficient to reproduce
the paper figures. Each file has a header and the following data rows.

| CSV | Rows | Observational unit |
| --- | ---: | --- |
| `main-endpoint-source.csv` | 180 | One method trial in Main |
| `main-supplement-trajectory-source.csv` | 876 | Method, geometry and prefix mean with sample SD |
| `sweep-endpoints.csv` | 1,620 | One trial in Sparsity or Dimension |
| `sweep-means.csv` | 54 | One aggregate over 30 matched trials |
| `figure-h1-data.csv` | 240 | One PDR trial and phase, including 30 unfinished phase 7 rows |
| `qae-compiled-resources.csv` | 2 | One pair of accuracy and failure targets |
| `dense-phase-bins.csv` | 4,608 | One measured phase bin in a dense configuration |
| `dense-observations.csv` | 48 | Vote and median miss counts with intervals |
| `dense-errors-summary.csv` | 48 | Mean signed error, RMSE and bootstrap intervals |

Time columns describe the original simulation machine. Timing does not
enter the regret or accuracy plots. The original studies have 1,800
adaptive runs, 4,800 complete estimates on the initial circuit grid and
96,000 complete estimates on the dense grid.

## Individual study records

Download the five archives and `checksums.sha256` from the
[v2.1.0 release](https://github.com/jiaruihub/qslb/releases/tag/v2.1.0).
Place these six files in `../ReleaseAssets/` relative to the repository root
or pass their location with `--assets-dir`. See the [data license](../DATA-LICENSE.md).

With the GitHub CLI, run the following command from the repository root.

```sh
gh release download v2.1.0 --repo jiaruihub/qslb --dir ../ReleaseAssets
```

| Asset | Task JSON files |
| --- | ---: |
| `Main-2.1.0.tar.gz` | 180 |
| `Sparsity-2.1.0.tar.gz` | 720 |
| `Dimension-2.1.0.tar.gz` | 900 |
| `CircuitRequests-2.1.0.tar.gz` | 24 |
| `CircuitNoiseDense-2.1.0.tar.gz` | 48 |

Each archive includes the original `manifest.json`, individual result JSONs
under `Results/` and summary JSON under `Reports/`. Adaptive archives also
include a coverage report. The reader processes records directly from the
compressed files. There is no need to unpack them.

The distribution omits checkpoint locations, execution sessions, machine
names, scheduler records, source-export paths, archive owner details and
legacy plot files. Task paths in the reports are relative to the archive.
The result archives preserve task definitions, scientific measurements,
query ledgers and simulation timings. They support reanalysis. Resuming a
simulation requires the original host environment and checkpoint chain.

The [repository asset index](../Results/release-assets.sha256) lists the
digests of these distributable files. The [input index](../Results/checksums.sha256)
covers the five configuration manifests, nine CSVs, five reference PDFs,
the Figure 2 preview and two LaTeX tables. Its paths start at the repository root.

## Rebuild and compare

```sh
python -B Analysis/verify_release.py --assets-dir ../ReleaseAssets
python -B Analysis/extract_results.py --assets-dir ../ReleaseAssets
python -B Analysis/reproduce_all.py --data-dir Outputs/Processed --output-dir Outputs/Rebuilt
```

The first command verifies the archived bytes against the repository index.
The second checks task identities and computes fresh statistics from
individual results. It writes nine new CSVs to `Outputs/Processed/`. The
last checks the recomputed values against the references and writes the
seven figure and table files to `Outputs/Rebuilt/`.

### Figure I.3 on macOS

The bootstrap uses 4,000 multinomial resamples in configuration-hash order
with PCG64 seed 20261213. On macOS arm64 with CPython 3.12.15 and NumPy
2.3.5, three extractions produced the same alternative interval endpoints.
All bias and RMSE estimates, counts and settings match the paper. Only
the four percentile columns in `dense-errors-summary.csv` differ, by at
most 0.000389 reward units. The exact binomial intervals in
`dense-observations.csv` agree to within 1e-15.

[The CSV reader](../Analysis/paper_io.py) recognizes the SHA-256 digest of
that exact bootstrap table only for recomputed inputs and emits a warning.
It checks the published table against its original digest. For the exact
published intervals, run `python -B Analysis/reproduce_all.py` with the
included data.
