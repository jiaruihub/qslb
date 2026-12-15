"""Verify adaptive manuscript claims from the three 2.1.0 result archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean

from extract_results import ROOT, SETTINGS, T, TRIALS, phase_rows, records


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decoded(diagnostic):
    # qae._decode rounds the midpoint of this interval to a binary float.
    bounds = diagnostic["estimator"]["output_interval"]
    midpoint = (Fraction(bounds["lower"]) + Fraction(bounds["upper"])) / 2
    return Fraction.from_float(float(midpoint))


def pb_certificate(result):
    """Replay singleton decisions until the signed support is complete."""
    theta = result["evaluation"]["theta"]
    target = [(v > 0) - (v < 0) for v in theta]
    incumbent = [0] * len(theta)
    segments = result["ledger"]["segments"]
    feedback = result["diagnostics"]
    sigma = Fraction(result["config"]["public"]["sigma_bound"])
    # Each complete PB estimate has a positive cost and a single ledger segment.
    for i in range(0, len(feedback) - 1, 2):
        plus, minus = segments[i:i+2]
        a, b = plus["action"], minus["action"]
        for j in (i, i+1):
            require(segments[j]["request_id"] == feedback[j]["request_id"]
                    and segments[j]["queries"] == feedback[j]["plan"]["q"],
                    "PB request/ledger mismatch")
        require([(x+y)/2 for x, y in zip(a, b)] == incumbent, "PB incumbent mismatch")
        pool = [j for j, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(pool) != 1:
            continue
        j = pool[0]
        require(a[j] == 1 and b[j] == -1 and not incumbent[j], "Invalid PB singleton")
        tau = 8 * Fraction(feedback[i]["plan"]["epsilon"])
        require(tau == 8 * Fraction(feedback[i+1]["plan"]["epsilon"]), "PB precision mismatch")
        estimate = (decoded(feedback[i]) - decoded(feedback[i+1])) / 2
        if abs(estimate) <= 3*tau/4:
            continue
        incumbent[j] = 1 if estimate > 0 else -1
        require(incumbent[j] == target[j], "Incorrect PB sign or false positive")
        if incumbent == target:
            phase = (sigma / tau).numerator.bit_length() - 1
            require(tau * 2**phase == sigma, "Invalid PB phase scale")
            support = [k for k, sign in enumerate(target) if sign]
            later = segments[i+2:]
            require(later and result["policy_state"]["incumbent"] == target
                    and all(float(s["regret"]) == 0 and
                            all(s["action"][k] == target[k] for k in support) for s in later),
                    "PB did not keep the optimal action on the support")
            return {"trial": result["trial_id"], "phase": phase, "query": minus["end_t"],
                    "later_segments_at_optimum": len(later)}
    raise ValueError("Missing complete PB certificate")


def pdr_initialization(result):
    # _publish_initial copies this saved bisection estimate before refinement.
    # The final support alone cannot establish when discovery happened.
    state = result["policy_state"]
    estimate = state["spb"]["estimate"]
    theta = result["evaluation"]["theta"]
    support = [j for j, v in enumerate(theta) if v]
    require(state["initialization_complete"] and state["extra_remaining"] == 0
            and len(estimate) == len(theta)
            and [j for j, v in enumerate(estimate) if Fraction(v)] == support
            and result["evaluation"]["true_support"] == support,
            "PDR initialization missed or added a coordinate")
    segments = result["ledger"]["segments"]
    start = next(i for i, seg in enumerate(segments) if seg["phase"] == "detection")
    stages = {"scale_descent", "full_bisection_initialization"}
    require({seg["phase"] for seg in segments[:start]} == stages
            and not any(seg["phase"] in stages for seg in segments[start:]),
            "Unexpected PDR initialization boundary")
    # In the first symmetric detection pair, only the incumbent survives averaging.
    a, b = segments[start:start+2]
    require(b["phase"] == "detection" and
            [j for j, (x, y) in enumerate(zip(a["action"], b["action"])) if x+y != 0] == support,
            "First PDR detection pair disagrees with the initial support")
    initial = math.fsum(float(seg["regret"]) for seg in segments[:start])
    require(math.isclose(initial, float(segments[start-1]["cumulative_regret"]), rel_tol=1e-12),
            "PDR initialization ledger mismatch")
    return initial


def collect(assets):
    means, initial, certificates, phases, hashes = {}, {}, [], [], {}
    for study, settings in SETTINGS.items():
        path = assets / f"{study}-2.1.0.tar.gz"
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        totals, starts = defaultdict(dict), defaultdict(dict)
        for result in records(study, path):
            cfg = result["config"]
            d, s = cfg["instance"]["d"], cfg["instance"]["s0"]
            trial, method = result["trial_id"], cfg["algorithm"]["variant"]
            if method not in ("pb", "pdr"):
                continue
            group = totals[d, s, method]
            require(trial not in group and result["queries_used"] == T
                    and result["run_status"] in ("completed", "completed_budget_prefix"),
                    f"Invalid adaptive endpoint in {study}")
            group[trial] = float(result["terminal_regret"])
            if method == "pdr":
                starts[d, s][trial] = pdr_initialization(result)
                if study == "Main":
                    phases.extend(row for row in phase_rows(result) if row["complete"])
            elif method == "pb" and study == "Main":
                certificates.append(pb_certificate(result))
        expected = {(d, s, m) for d, s in settings for m in ('pb', 'pdr')}
        require(set(totals) == expected and all(set(v) == set(TRIALS) for v in totals.values()),
                f"Missing {study} observations")
        for key, values in totals.items():
            means[study, *key] = fmean(values.values())
        for key, values in starts.items():
            initial[study, *key] = fmean(values.values())
        del result
    return means, initial, certificates, phases, hashes


def summarize(means, initial, certificates, phases, hashes):
    queries = [item["query"] for item in certificates]
    require(len(queries) == 30 and {item["phase"] for item in certificates} == {3}
            and (min(queries), max(queries)) == (95171212, 108872380),
            "Unexpected PB certificate phase or query range")
    require(len(initial) * len(TRIALS) == 300, "Expected 300 PDR initializations")
    init_mean = initial["Main", 64, 2]
    total_mean = means["Main", 64, 2, "pdr"]
    init_delta = initial["Dimension", 256, 2] - initial["Dimension", 16, 2]
    total_delta = means["Dimension", 256, 2, "pdr"] - means["Dimension", 16, 2, "pdr"]
    main_pct, dimension_pct = 100 * init_mean / total_mean, 100 * init_delta / total_delta
    require(round(main_pct, 2) == 96.69 and round(dimension_pct, 2) == 97.46,
            "PDR initialization shares differ from the manuscript")

    multipliers = {}
    for metric in ("queries", "gap", "regret"):
        # Average trial-level ratios for the per-query gap before taking growth.
        sequence = [fmean(row[metric] for row in phases if row["k"] == k) for k in range(7)]
        multipliers[metric] = (sequence[-1]/sequence[0])**(1/6)
    require(len(phases) == 210 and [round(x, 3) for x in multipliers.values()] == [4.013, 0.250, 1.003],
            "PDR complete-phase multipliers differ from the manuscript")
    ratios = {}
    for study in ("Sparsity", "Dimension"):
        first, last = SETTINGS[study][0], SETTINGS[study][-1]
        ratios[study] = {m: means[study, *last, m] / means[study, *first, m] for m in ("pb", "pdr")}
    require([round(x, 2) for pair in ratios.values() for x in pair.values()] == [45.03, 6.05, 2.76, 6.16],
            "Adaptive sweep multipliers differ from the manuscript")
    return {
        "passed": True, "asset_sha256": hashes,
        "main_mean_terminal_regret": {m: means["Main", 64, 2, m]
                                      for m in ("pb", "pdr")},
        "pb_main": {"signed_support_trials": len(certificates), "phase": 3,
                    "first_query": min(queries), "last_query": max(queries),
                    "certificates": sorted(certificates, key=lambda x: x["trial"])},
        "pdr": {
            "full_support_at_initialization": len(initial) * len(TRIALS),
            "main_mean_initialization_regret": init_mean,
            "main_percent_of_mean_terminal_regret": main_pct,
            "dimension_16_to_256_initialization_increase": init_delta,
            "dimension_16_to_256_terminal_increase": total_delta,
            "dimension_percent_of_mean_increase": dimension_pct,
            "main_geometric_multipliers_phases_0_to_6": multipliers,
            "settings": [
                dict(study=study, d=d, s=s, n=len(TRIALS), mean_initialization=value,
                     mean_terminal=means[study, d, s, "pdr"])
                for (study, d, s), value in sorted(initial.items())
            ],
        },
        "last_to_first_mean_ratios": ratios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ROOT.parent / "ReleaseAssets")
    parser.add_argument("--output", "--out", type=Path,
                        default=ROOT / "Outputs" / "Checks" / "adaptive-claims.json")
    args = parser.parse_args()
    report = summarize(*collect(args.assets_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified adaptive claims. Saved {args.output}")


if __name__ == "__main__":
    main()
