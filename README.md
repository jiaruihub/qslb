# Sparse Quantum Linear Bandits with Polylogarithmic Regret

**Jiarui Hu, Wenzhi Chen and Lijun Chen** · AAAI 2027

**[Full paper with Appendices A–J](https://jiaruihub.github.io/qslb/full.pdf)** · [AAAI paper](manuscript/camera-ready.pdf) · [LaTeX source](manuscript/) · [Study data v2.1.0](https://github.com/jiaruihub/qslb/releases/tag/v2.1.0)

How can a learner find the few coordinates that matter while keeping regret
small? We use quantum mean estimation to test groups of coordinates, then
refine the action as the tests become more precise. The two policies are
PhasedBisection (PB) on the hypercube and PhasedDirectionRefinement (PDR)
on the Euclidean ball.

This repository contains the CPU simulations, five study manifests, processed
data and analysis code for the paper. The included CSVs reproduce all five
experimental figures and both experimental tables without a cluster or the
full result archives.

[![Six panels compare regret by horizon, sparsity and dimension on the hypercube and Euclidean ball.](Results/Figures/combined-regret-scale.png)](Results/Figures/combined-regret-scale.pdf)

**Figure 2.** PB runs on the hypercube and PDR on the Euclidean ball. Both
are compared with ESTC and Warm-PopArt. Shading and bars span one sample
standard deviation on either side of the mean over 30 paired trials.
The gray curves show growth references normalized to the first blue mean
in each sweep panel.

## Reproduce the paper

Run from the directory containing this README. Use Python 3.12 in a fresh
virtual environment. The original experiments used Python 3.12.16.

```sh
python -m pip install -r Experiments/requirements.lock.txt
python -B Analysis/verify_release.py
python -B Analysis/reproduce_all.py
```

Open `Outputs/Paper/` for five vector PDFs and two LaTeX tables.
For PNG and SVG copies, append `--formats pdf png svg` to the last command.
[Installation and troubleshooting](Documentation/installation.md) covers the
environment, fonts and common issues.

## Choose what to run

| Goal | Command or instructions |
| --- | --- |
| Run a small PB and PDR example | `python -B Examples/quick_start.py` |
| Recompute endpoint means, uncertainty and growth factors | `python -B Analysis/compute_statistics.py` |
| Check all five study definitions on this machine | `python -B Configurations/prepare.py --all --check-only` |
| Run the implementation tests | `python -B -m Experiments check --out Outputs/test-results.xml` |
| Rebuild the nine CSVs from individual results | [Data and checksums](Documentation/data_description.md) |
| Check the support recovery and initialization claims | [Reproducibility guide](Documentation/reproducibility.md) |
| Launch new simulations | [Study commands](Configurations/README.md) |

The example uses 100,000 queries per algorithm. A final incomplete request
can give `completed_budget_prefix` after the full budget is spent. The
example checks the local installation. The five formal studies have much
larger workloads and start only through explicit run commands.

## Studies and evidence

| Study | Size | Use in the paper |
| --- | ---: | --- |
| Main | 180 runs | Fixed-budget trajectories and PDR phases |
| Sparsity | 720 runs | Four sparsities at dimension 64 |
| Dimension | 900 runs | Five dimensions at sparsity 2 |
| CircuitRequests | 4,800 estimates | Original request grid and resource counts |
| CircuitNoiseDense | 96,000 estimates | Phase histograms, miss rates, bias and RMSE |

The adaptive algorithms sample the ideal QAE measurement distribution.
The two circuit studies simulate compiled gates for fixed requests.
These experiments do not establish noisy adaptive regret or hardware
speedup. [Experimental design](Documentation/experiments.md) describes
the parameter grids, costs, confidence schedules and interpretation.

## Repository map

- [Experiments](Experiments/) contains the frozen simulation package and
  [tests](Experiments/verification/2.1.0/tests/).
- [Configurations](Configurations/) keeps the original manifests and a
  portable tool that reconstructs them for the current host.
- [Analysis](Analysis/) contains the extraction, verification and plotting scripts.
- [Results](Results/) holds the [nine input tables](Results/Processed/),
  [reference figures](Results/Figures/), [LaTeX tables](Results/Tables/)
  and checksums.
- [Examples](Examples/) contains the small local run. Generated files go in
  `Outputs/` by default.

## Citation

Jiarui Hu, Wenzhi Chen and Lijun Chen. *Sparse Quantum Linear Bandits with
Polylogarithmic Regret*. AAAI 2027. Please identify implementation version 2.1.0 when
reporting results. See [CITATION.cff](CITATION.cff) for machine-readable metadata.

## Licenses

The simulation and analysis code is available under the [MIT license](LICENSE).
The [simulation data](DATA-LICENSE.md) are available under CC BY 4.0.
These licenses exclude the paper, its figures and the AAAI template.
