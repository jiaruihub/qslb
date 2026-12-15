"""Summarize both fixed-request studies directly from measured phase indices."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import numpy as np
from scipy.stats import beta

from Experiments.banditbench.qae import _decode


PLANS = {64: (7, 0.50, 0.10), 128: (15, 0.25, 0.01)}
MEANS = (-0.5, 0.0, 0.5)
ORIGINAL_RATES = (0.0, 0.0001, 0.001, 0.01)
DENSE_RATES = (0.0, 0.0001, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01)


def resource_row(result):
    circuit, plan, cfg = result["circuit"], result["plan"], result["config"]
    gates = circuit["compiled_gate_counts"]
    total, r = sum(gates.values()), plan["R"]
    return dict(epsilon=float(cfg["epsilon"]), alpha=float(cfg["alpha"]),
                qubits=circuit["num_qubits"], phase_qubits=circuit["phase_qubits"],
                M=plan["M"], compiled_depth_per_vote=circuit["compiled_depth"],
                rz_per_vote=gates["rz"], sx_per_vote=gates["sx"], x_per_vote=gates["x"],
                cx_per_vote=gates["cx"], basis_gates_per_vote=total, votes_per_estimate=r,
                source_calls_per_estimate=plan["q"], cx_per_complete_estimate=gates["cx"] * r,
                basis_gates_per_complete_estimate=total * r)


def decode_records(records, n, rates):
    """Decode votes before taking the median, including exact quarter-grid zeros."""
    seen = set()
    for result in records:
        cfg, plan = result["config"], result["plan"]
        m, r = plan["M"], plan["R"]
        mu, eps = float(Fraction(cfg["private_mean"])), float(cfg["epsilon"])
        p1, p2 = (Fraction(cfg["noise"][field]) for field in ("p1", "p2"))
        cell = m, mu, float(p2)
        if (result["run_status"] != "completed" or cfg["repetitions"] != n
                or cfg["noise"]["mode"] != "per-gate" or p1 * 10 != p2 or cell in seen
                or PLANS.get(m) != (r, eps, float(cfg["alpha"]))
                or result["queries_used"] != n * plan["q"] or plan["q"] != r * (2*m - 1)):
            raise ValueError(f"Invalid request configuration or query charge at {cell}")
        seen.add(cell)
        indices = np.asarray(result["votes"])
        if (indices.shape != (n, r) or indices.dtype.kind not in "iu"
                or indices.min() < 0 or indices.max() >= m):
            raise ValueError(f"Unexpected vote matrix at {cell}")
        hist = np.bincount(indices.ravel(), minlength=m)
        decoder = np.array([_decode(plan, k, cfg["resources"])[0] for k in range(m)])
        votes = decoder[indices]
        medians = np.median(votes, axis=1)
        if hist.tolist() != result["histogram"] or not np.array_equal(medians, result["values"]):
            raise ValueError(f"Histogram or median disagrees with recorded votes at {cell}")
        yield cell, result, decoder, hist, votes, medians
    if seen != set(product(PLANS, MEANS, rates)):
        raise ValueError("Incomplete circuit study grid")


def add_misses(row, label, samples):
    """Use strict misses and two-sided pointwise Clopper-Pearson intervals."""
    mu, eps = row["mu"], row["epsilon"]
    below = int(np.count_nonzero(samples < mu - eps))
    above = int(np.count_nonzero(samples > mu + eps))
    n, k = samples.size, below + above
    stats = dict(n=n, below=below, inside=n - k, above=above, misses=k, rate=k / n,
                 ci_low=0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1),
                 ci_high=1.0 if k == n else beta.ppf(0.975, k + 1, n - k))
    row.update({f"{label}_{field}": value for field, value in stats.items()})


def bootstrap_errors(row, medians, rng):
    """Resample complete requests via multinomial counts of distinct signed errors."""
    n = len(medians)
    errors = medians - row["mu"]
    values, frequency = np.unique(errors, return_counts=True)
    counts = rng.multinomial(n, frequency / n, size=4000)
    bias = np.sum(counts * values, axis=1) / n
    rmse = np.sqrt(np.sum(counts * values**2, axis=1) / n)
    blo, bhi = np.quantile(bias, (0.025, 0.975))
    rlo, rhi = np.quantile(rmse, (0.025, 0.975))
    return dict(task_id=row["task"], config_hash=row["config_hash"], epsilon=row["epsilon"],
                alpha=row["alpha"], M=row["M"], R=row["R"], mu=row["mu"], p2=row["p2"],
                p1=row["p2"] / 10, n=n, bias=np.mean(errors), bias_low=blo, bias_high=bhi,
                rmse=np.sqrt(np.mean(errors**2)), rmse_low=rlo, rmse_high=rhi,
                failures=row["median_misses"],
                exceedances_at_twice_epsilon=int(np.sum(np.abs(errors) > 2 * row["epsilon"])))


def circuit_tables(original, dense):
    # The resource table comes from the original requests. Only the dense study
    # contributes observations to the three circuit figures.
    resources = {}
    for (m, _, _), result, *_ in decode_records(original, 200, ORIGINAL_RATES):
        row = resource_row(result)
        if resources.setdefault(m, row) != row:
            raise ValueError(f"Inconsistent compiled resource counts at M={m}")

    observations, histograms, samples, bins = {}, {}, {}, []
    for cell, result, decoder, hist, votes, medians in decode_records(dense, 2000, DENSE_RATES):
        m, mu, p2 = cell
        if resource_row(result) != resources[m]:
            raise ValueError(f"Compiled resource counts differ between studies at {cell}")
        r, eps, alpha = PLANS[m]
        base = dict(task=result["task_id"], config_hash=result["config_hash"], mu=mu, epsilon=eps,
                    alpha=alpha, M=m, R=r, p2=p2, p1=float(Fraction(result["config"]["noise"]["p1"])))
        row = base.copy()
        add_misses(row, "vote", votes)
        add_misses(row, "median", medians)
        observations[cell], histograms[cell], samples[cell] = row, hist, medians
        for k, count in enumerate(hist):
            bins.append(dict(**base, k=k, decoded=decoder[k], count=count, frequency=count / votes.size))

    # Keep the two modal bins selected at zero noise fixed across the whole scan.
    for (m, mu, p2), row in observations.items():
        pair = sorted(np.argsort(histograms[m, mu, 0.0])[-2:].tolist())
        hist = histograms[m, mu, p2]
        row.update(bin_1=pair[0], bin_2=pair[1], pair_share=float(hist[pair].sum() / hist.sum()))

    # The bootstrap stream follows configuration hash order, independent of archive order.
    rng = np.random.Generator(np.random.PCG64(20261213))
    errors = {}
    for cell in sorted(observations, key=lambda c: observations[c]["config_hash"]):
        errors[cell] = bootstrap_errors(observations[cell], samples[cell], rng)
    return {
        "qae-compiled-resources.csv": [resources[m] for m in sorted(resources)],
        "dense-phase-bins.csv": sorted(bins, key=lambda b: (b["task"], b["k"])),
        "dense-observations.csv": [observations[c] for c in sorted(observations)],
        "dense-errors-summary.csv": [errors[c] for c in sorted(errors)],
    }
