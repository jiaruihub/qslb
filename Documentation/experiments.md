# Experimental design and implementation

## Model and methods

For an action x the mean reward is its inner product with a sparse vector.
The reward is +2 with probability (mean + 2)/4 and −2 otherwise. The
nonzero coordinates have random signs and geometrically spaced magnitudes
with a 2:1 range when sparsity exceeds one. The cube uses unit L1 norm and
the ball uses unit L2 norm. See the [frozen protocol](../Experiments/PROTOCOL.md).

| Component | Source |
| --- | --- |
| PB on the hypercube and PDR on the Euclidean ball | [policies.py](../Experiments/banditbench/policies.py) |
| ESTC and Warm-PopArt | [classical.py](../Experiments/banditbench/classical.py) |
| Action values and private instances | [environment.py](../Experiments/banditbench/environment.py) |
| Ideal bounded-reward QAE and decoding | [qae.py](../Experiments/banditbench/qae.py) |
| Query ledger and trial execution | [ledger.py](../Experiments/banditbench/ledger.py), [runner.py](../Experiments/banditbench/runner.py) |
| Circuits and gate noise | [circuits.py](../Experiments/banditbench/circuits.py), [gate_simulator.py](../Experiments/banditbench/gate_simulator.py) |
| Fixed requests | [circuit_experiments.py](../Experiments/banditbench/circuit_experiments.py) |
| Trial statistics | [statistics.py](../Experiments/banditbench/statistics.py) |

## Adaptive studies

The horizontal axis of the trajectory panels counts elapsed queries within
a run planned for 10^16 queries. The 146 observations are prefixes of that
run. A nontrivial QAE request uses R(2M−1) logical source calls, with R the
number of votes. A tolerance certified directly from the reward range costs
zero calls. The system charges an incomplete final request up to the budget.
Cumulative pseudo-regret sums each action's gap over the corresponding calls.
The empirical failure budget is 0.01. The expected-regret theorems use a
horizon-dependent schedule.

- **Main** holds d = 64 and s = 2 fixed.
- **Sparsity** varies s over 1, 2, 4 and 8 at d = 64.
- **Dimension** varies d over 16, 32, 64, 128 and 256 at s = 2.

Each geometry and setting has 30 trials. Within each trial the three
methods share an instance, with separate decision and feedback streams.
Keep repeated draws under distinct trial IDs. Main and Sparsity use seed
root 2026102902 with distinct instance-group registries. The five dimensions
use roots 2026121311 through 2026121315. At the shared setting the three
studies retain three independent samples.

Figure 2 uses one sample standard deviation on each side of each mean.
The growth reference f is scaled by mean(x_min)/f(x_min) in each panel.
The four functions are s², log d, s and √d in panels (b), (c), (e) and
(f). They illustrate growth over the observed grid. Figure H.1 averages
within-trial ratios for regret per query. It excludes initialization and
incomplete phase 7. Each multiplier is the sixth root of the ratio of the
last complete phase mean to the first.

## Fixed circuit requests

The simulated binary source has mean −0.5, 0 or 0.5. The local depolarizing
parameters obey p1 = p2/10. Reset and measurement are ideal. The circuits
simulate one fixed request law per configuration and sample independent
votes conditional on it. Decode the phase bin first and take the median of
the decoded votes. A miss means absolute error strictly above the tolerance.

| Request | Tolerance | Target | Bins | Votes | Source calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.50 | 0.10 | 64 | 7 | 889 |
| B | 0.25 | 0.01 | 128 | 15 | 3,825 |

CircuitRequests uses root 2026102602 and four p2 levels. CircuitNoiseDense
uses root 2026121302 and eight levels. Each request uses its original
planner. Keep the two studies separate. The target applies to a complete
ideal request. Under gate noise the measured miss rate can exceed it.
Figure I.2 shows pointwise 95% Clopper–Pearson intervals. Figure I.3 uses
4,000 bootstrap resamples of the 2,000 complete estimates within each
configuration, in configuration-hash order, with PCG64 seed 20261213.
See the [study guide](../Configurations/README.md) for exact commands.
