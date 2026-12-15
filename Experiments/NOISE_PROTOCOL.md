# Gate-noise feasibility protocol - 2.1.0

This document describes a separate feasibility option in the simulator.
The paper uses fixed circuit requests and ideal adaptive runs. See the
[five study configurations](../Configurations/README.md) for the reported results.

The default bandit study runs cube PB and ball PDR at d=64, s=2, T=10^8,
fixed delta=0.01 and a 2:1 nonzero dynamic range. Four gate-noise rates are
p2={0,0.0001,0.001,0.01}, with p1=p2/10. One trial per configuration produces
eight descriptive tasks. Dimension, sparsity, budget, rates and repetitions
are explicit manifest options.

Per-gate depolarization is applied after each compiled primitive gate to its
participating qubit(s), using D_p(rho)=(1-p)rho+p I/2^k on that subsystem.
The source uses the declared one-qubit Bernoulli rotation. Measurement and
reset are ideal. Per-oracle depolarization is an alternate convention selected
explicitly with `--noise-mode per-oracle`; label its rate as p_oracle. Keep
the zero-noise controls and record the convention with every report.

Each complete QAE accuracy/confidence request selects M and odd R. Charge
q=R(2M-1) logical source invocations. A final incomplete request executes and
charges its available physical prefix, with no delivered estimate. Reusing
an identical deterministic gate law samples fresh independent votes while
preserving the full logical charge.

Use the `requests` circuit profile for request-level validation and its
resource/error report. That experiment measures complete QAE requests at
tractable settings. The bandit feasibility suite measures the resulting
policy progression under its separately declared budget.

Report completed requests, requested-accuracy misses, initialization progress,
learning stage coverage and budget execution as separate quantities. An
endpoint at T does not guarantee completed initialization or refinement.
Keep paused/resource/numerically unresolved tasks and their observed prefixes
in the summary. A one-trial noise plot is descriptive. Finite floating gate
evolution supplies numerical diagnostics; it has no rigorous end-to-end TV
certificate.

Formal compute caps are unset by default. Machine limits and declared
precision limits can still stop a task. A session duration requests a pause
without changing T, M, R or requested precision. Keep checkpoints, history
chains, event logs and referenced evolution/gate-law arrays together.

To inspect the optional feasibility settings, run
`python -B -m Experiments manifest --help` and see the noise suite.
