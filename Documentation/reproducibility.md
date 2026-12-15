# Reproducibility guide

## Rebuild from the included CSVs

From the repository root after [installation](installation.md), run

```sh
python -B Analysis/verify_release.py
python -B Analysis/reproduce_all.py
python -B Analysis/compute_statistics.py
```

The results appear in `Outputs/Paper/`. The scripts leave `Results/` intact.
`statistics.json` contains the 60 endpoint groups, four growth factors,
phase multipliers, initialization fraction and circuit accuracy summaries.

| Paper item | Reference | Script in Analysis |
| --- | --- | --- |
| Figure 2 | [Six panels](../Results/Figures/combined-regret-scale.pdf) | `plot_combined_regret_scale.py` |
| Figure H.1 | [PDR phases](../Results/Figures/figure-h1-aligned.pdf) | `plot_scale_comparison.py` |
| Figure I.1 | [Measured phase bins](../Results/Figures/figure-i1.pdf) | `plot_circuit_figures.py` |
| Figure I.2 | [Miss rates](../Results/Figures/figure-i2.pdf) | `plot_circuit_figures.py` |
| Figure I.3 | [Bias and RMSE](../Results/Figures/figure-i3.pdf) | `plot_circuit_figures.py` |
| Table I.1 | [Circuit counts](../Results/Tables/table-i1.tex) | `generate_tables.py` |
| Table J.1 | [Endpoints](../Results/Tables/table-j1.tex) | `generate_tables.py` |

The LaTeX fragments include table floats. They use `booktabs` and the
manuscript's labels, including `fig:regret-comparison` in Table J.1.
The method diagram in Figure 1 is outside the experimental results.

## Verify using the individual result records

Follow the [archive instructions](data_description.md) to rebuild the CSVs.
Then run the following checks.

```sh
python -B Analysis/compute_statistics.py --data-dir Outputs/Processed --output-dir Outputs/Rebuilt
python -B Analysis/verify_adaptive_claims.py --assets-dir ../ReleaseAssets
```

The second command replays the PB singleton decisions, checks the PDR
initial support and compares the initialization costs at different dimensions.
It writes `Outputs/Checks/adaptive-claims.json`. This step scans the three
adaptive archives and can take longer than plotting.

| Quantity | Expected value |
| --- | ---: |
| Main PB trials with correct signs by phase 3 | 30 of 30 |
| PDR runs with full support after initialization | 300 of 300 |
| Initialization share of Main PDR mean terminal regret | 96.69% |
| Initialization share of the PDR increase from d = 16 to 256 | 97.46% |
| Sparsity growth factors for PB and PDR | 45.03 and 6.05 |
| Dimension growth factors for PB and PDR | 2.76 and 6.16 |
| Complete-phase multipliers for queries, regret per query and phase regret | 4.013, 0.250 and 1.003 |
| Dense noiseless misses across the six cells | 0 of 12,000 |
| Dense misses at M = 128, mean −0.5 and p2 = 0.01 | 574 of 2,000 |

## Start new runs

Use [Configurations/README.md](../Configurations/README.md) for the five
study definitions and explicit launch commands. The optional Slurm scripts
in [cluster](../Experiments/cluster/) take `PROJECT_ROOT`, `MANIFEST`,
`OUTPUT_ROOT` and a zero-based array task index supplied by Slurm. Choose
site resources and limits locally. The adaptive launcher is `slurm-array.sh`
and the circuit launcher is `slurm-circuit-array.sh`. Both call
`array-entry.sh`. Local single-worker execution needs no scheduler.

Use `python -B -m Experiments check --out Outputs/test-results.xml` to run
the implementation tests. The simulation engine computes its source
signature from relative paths and original bytes, including tests and shell
scripts. Changing those inputs creates a different implementation signature.
Keep new run outputs separate from the release records.

The archive extractor targets the five complete, predeclared grids.
For exploratory settings use the simulator's `summarize` or
`circuit-summarize` commands. Figures with changed scientific inputs need
their own analysis and labels. The reproduction scripts check the archived
values and will reject incompatible inputs.

## Camera-ready figures

The five reference PDFs in Results/Figures are the exact files in the
[manuscript](../manuscript/Figures/). The plotting scripts reproduce the
camera-ready layout from the nine processed CSV files. Text rendering,
legend spacing, font encoding and PDF metadata can vary by environment.
For the small platform difference in Figure I.3 when rebuilding from the
raw archives, see [the reanalysis notes](data_description.md#figure-i3-on-macos).
