# Experimental protocol - 2.1.0

## Studies and methods

The main comparison runs PB, ESTC and Warm-PopArt on the cube, and PDR, ESTC
and Warm-PopArt on the Euclidean ball. The formal launcher selects 30 paired
trials at d=64, s=2 and T_star=10^16. A separate sparsity suite uses the same
methods at a configurable fixed d and selected s values; its default grid is
d=64 and s in {1,2,4,8}, with 30 trials per configuration. Main and sparsity
quantum runs use the complete ideal bounded-QAE law. A one-trial manifest is
a descriptive pilot.

Circuit-request experiments execute complete requested accuracy/confidence
procedures through the compiled QAE circuit. They assess estimator accuracy,
failure probability, and resources. The noisy-bandit suite is a separate
feasibility study with explicit budgets and run statuses. Small kernel tests
and synthetic branch fixtures are implementation verification.

## Instance family and information access

Each instance has s support positions sampled uniformly without replacement,
independent random signs, and randomly assigned magnitudes spanning a fixed
2:1 dynamic range when s>1. Normalize the cube parameter to l1 norm 1 and the
ball parameter to l2 norm 1. For s=1, normalize its single nonzero magnitude
in the same way. The public family mean bound is R_max=1.

Cube actions lie in [-1,1]^d; ball actions have l2 norm at most 1. Rewards are
Y in {-H,+H}, with H=2 and P(Y=+H)=(mu(x)+H)/(2H), where mu(x)=<x,theta>.
The conditional mean is mu(x); variance is H^2-mu(x)^2 and is bounded by the
public sigma_bound^2 with sigma_bound=2. Every method uses the same reward
family and action set within its comparison.

The environment privately owns theta, its support and true norms. Policies
receive public bounds and permitted feedback. PDR receives a sparsity upper
bound equal to the declared family sparsity in these studies. Instance and
feedback random streams are distinct. Algorithms in a geometry/sparsity/trial
group share the same instance, with separate feedback and policy streams.
The recorded instance IDs establish pairing.

## Confidence, estimation and logical cost

The default empirical protocol uses fixed global delta=0.01. ESTC uses its
declared classical schedule; Warm-PopArt uses its declared block confidence
allocation. PB/PDR allocate the global confidence budget to their requests.
The CLI also exposes the T^-2 confidence schedule. A fixed-delta trajectory
is interpreted under that empirical protocol; the original expected-regret
theorem uses its T-dependent failure schedule.

Ideal QAE samples its complete represented output distribution. Actual gates
provide a separate implementation of the same estimator family. Each full
request selects M and an odd number R of votes from epsilon and alpha. Its
logical source-call charge is q=R(2M-1), including the initial preparation and
forward, inverse and controlled source invocations. No estimator is shortened
to fit the remaining bandit budget.

Every executed query is a bandit round at the request's action. Its
pseudo-regret is mu_star-mu(x). If the budget ends inside a request, charge
the executed prefix and deliver no estimate from the incomplete request.
Ordinary action plays are charged in the same units. Efficient histogram
simulation of classical exploration preserves the declared sample law and
its joint regret; it changes simulation work rather than sample counts.

## Circuit scope and resource reporting

The coherent reward source is a declared Bernoulli rotation encoding p_x.
QAE circuits compile into the implemented one- and two-qubit primitive gate
set. Report total qubits, phase qubits, depth, primitive gate counts and
source-call counts separately from host CPU time and memory. These resources
describe this source construction. A richer simulator-based source would
require its own state preparation and reversible implementation.

The request profile uses means {-0.5,0,0.5}, epsilon/alpha pairs
{(0.5,0.1),(0.25,0.01)} and noise rates {0,0.0001,0.001,0.01}: 24 configurations
for one selected noise convention. The launcher selects 200 independently
sampled complete estimator repetitions per configuration. Each repetition
contains its own R QAE votes; reported repetition counts and vote counts are
distinct. It produces request-level empirical error, success/failure and
resource summaries. Kernel
checks at a fixed phase register validate gate evolution. Their accuracy
measurements are separate from full-request guarantees. Keep requested and
delivered precisions, repetition counts and every censored status in reports.

## Noise feasibility

Default noisy-bandit tasks are cube PB and ball PDR at d=64, s=2, T=10^8,
p2 in {0,0.0001,0.001,0.01}, and p1=p2/10. Each task has one trial by default.
Per-gate depolarization acts after compiled gates; per-oracle depolarization
is an explicit alternate mode. Freeze the selected convention and include
zero-noise controls. See [the noise protocol](NOISE_PROTOCOL.md).

Report delivered QAE requests, estimator errors, initialization progress,
learning stages and budget completion separately. A completed time budget
can still have no completed learning stage. Finite noisy gate evolution is
diagnostic numerical evidence. Incomplete noisy tasks retain their observed
prefixes and status; they do not establish full-horizon robustness or scaling.

## Trajectories and statistics

Each configuration has one frozen horizon T_star. The shared evaluation grid
contains 0, T_star and m*10^k <= T_star for m=1,...,9. A curve records
R(t;T_star), with R(0)=0. Grid observations never trigger policy refitting.
Changing T requires a separately frozen configuration.

Report mean and median regret, 5th--95th trial percentiles, sample counts,
and missing/censored cases. Percentile bands describe trial dispersion.
Paired method differences use matched instance IDs and 2,000 bootstrap
resamples for pointwise 95% mean-difference intervals. Incomplete groups
retain observed-subset diagnostics while the all-planned mean and inference
remain unavailable at affected grid points. One trial supports descriptive
plots only. Fixed d or s supports conclusions about that configuration;
dimension or sparsity trends require their corresponding grids.

## Execution, provenance and completion

Generation and environment checks do not launch experiments. Formal launchers
select 30 main/sparsity trials explicitly; the CLI's exploratory default is
one. Noise feasibility is manually launched in its own queue. Formal compute
caps are unset unless the user selects limits; actual machine constraints
and declared numerical precision limits remain visible in run statuses.

Freeze source, this protocol, the requirements lock and environment metadata
before generating manifests on the execution host. Keep source hashes,
configuration hashes, seeds, manifests and results together. Resume only
matching provenance. Regenerate into a separate output root after changing
the frozen source or environment.

Checkpoints preserve policies, random streams, query ledgers and active gate
evolution. Keep sidecar event logs, history chains and referenced gate arrays
with their owner checkpoint. Cooperative pauses preserve a resumable prefix.
Hard termination recovers from the latest durable checkpoint.

Report budget execution validity, normal endpoint status and observed stage
coverage as distinct fields. Numerical/resource censoring before T_star
preserves observed regret and leaves full-horizon regret unavailable. Coverage
reports and summaries must accompany performance figures.
