"""Recompute the paper's summary statistics from the nine verified CSV tables."""
from collections import defaultdict
import json
from statistics import fmean, stdev

from paper_io import arguments, read_csv, require


def compute(folder):
    def data(name):
        return read_csv(folder, name + ".csv")

    grouped = defaultdict(list)
    for r in data("main-endpoint-source"):
        grouped["Main", r["geometry"], r["method"], 64, 2].append(float(r["endpoint_regret"]))
    for r in data("sweep-endpoints"):
        grouped[r["study"], r["geometry"], r["method"], int(r["d"]), int(r["s"])].append(float(r["regret"]))
    require(len(grouped) == 60 and all(len(v) == 30 for v in grouped.values()), "Incomplete endpoints")
    summaries = [dict(study=study, geometry=geo, method=m, d=d, s=s, n=len(v),
                      mean=fmean(v), sample_sd=stdev(v))
                 for (study, geo, m, d, s), v in sorted(grouped.items())]
    growth = {}
    for geo, method in (("cube", "pb"), ("ball", "pdr")):
        for study, first, last in (("Sparsity", (64, 1), (64, 8)),
                                   ("Dimension", (16, 2), (256, 2))):
            start, end = (fmean(grouped[study, geo, method, *point]) for point in [first, last])
            growth[f"{study}_{method}"] = end/start

    phases = data("figure-h1-data")
    require(len(phases) == 240, "Unexpected PDR phase count")
    complete = [r for r in phases if r["complete"].lower() == "true"]
    require(len(complete) == 210 and all(0 <= int(r["k"]) <= 6 for r in complete), "Incomplete phases")
    progression = {}
    for field in ("queries", "gap", "regret"):
        values = [[float(r[field]) for r in complete if int(r["k"]) == k] for k in range(7)]
        require(all(len(v) == 30 for v in values), "Incomplete phase grid")
        means = list(map(fmean, values))
        progression[field] = {"means": means, "geometric_multiplier": (means[-1]/means[0])**(1/6)}
    initial = fmean(float(r["initialization_regret"]) for r in complete if int(r["k"]) == 0)
    share = initial/fmean(grouped["Main", "ball", "pdr", 64, 2])

    observations = data("dense-observations")
    errors = data("dense-errors-summary")
    require(len(observations) == len(errors) == 48, "Incomplete circuit grid")
    quiet = [r for r in observations if float(r["p2"]) == 0]
    noisy = [r for r in observations if float(r["p2"]) == 0.01]
    rates = {}
    for m in (64, 128):
        v = [float(r["median_rate"]) for r in noisy if int(r["M"]) == m]
        rates[str(m)] = [min(v), max(v)]
    example, = [r for r in noisy if int(r["M"]) == 128 and float(r["mu"]) == -0.5]
    zero, = [r for r in errors if int(r["M"]) == 128 and float(r["mu"]) == 0 and float(r["p2"]) == .01]
    return {
        "endpoint_groups": summaries,
        "mean_regret_last_over_first": growth,
        "main_pdr_initialization_fraction": share,
        "main_pdr_complete_phases": progression,
        "dense": {
            "total_estimates": sum(int(r["median_n"]) for r in observations),
            "total_votes": sum(int(r["vote_n"]) for r in observations),
            "noiseless_estimates": sum(int(r["median_n"]) for r in quiet),
            "noiseless_median_misses": sum(int(r["median_misses"]) for r in quiet),
            "median_miss_rate_ranges_p2_0.01": rates,
            "M128_mu_minus_0.5_p2_0.01": {field: float(example[field]) for field in
                                          ("vote_rate", "median_misses", "median_n", "median_rate")},
            "M128_mu_0_p2_0.01": {field: float(zero[field]) for field in ("bias", "rmse")},
        },
    }


if __name__ == "__main__":
    args = arguments(__doc__, figures=False)
    report = compute(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "statistics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Mean regret ratios (last divided by first)")
    for name, value in report["mean_regret_last_over_first"].items():
        print(f"  {name}  {value:.3f}")
    print("Main PDR initialization share", format(report["main_pdr_initialization_fraction"], ".2%"))
    print("Wrote", path)
