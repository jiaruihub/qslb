"""Fixed-manifest, paired statistics with explicit missing/censored bounds.

Only task paths named by the supplied manifest are read.  Archive and stray
results never enter an analysis. Endpoint experiments and one-policy cumulative
trajectories are kept separate, including in the generated figures.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path
import copy
import math
import os
import numpy as np

from .config import canonical, digest
from .storage import atomic_json, load_json

COMPLETE = {"completed", "completed_budget_prefix"}
BOOTSTRAP_ROOT = 2026102603
BOOTSTRAP_REPETITIONS = 2000


def _method(config):
    return config["algorithm"].get("variant", config["algorithm"]["algo_id"])


def _family(config):
    """All instance/public settings except T; exact pairing of parameter slices."""
    public = copy.deepcopy(config["public"])
    public.pop("T", None)
    family={"instance":config["instance"],"public":public,
            "instance_group_id":config["seeds"]["instance_group_id"],
            "test_root":config["seeds"]["test_root"]}
    noise=config['backend'].get('noise') or {}
    mode=noise.get('mode',noise.get('model','none'))
    mode={'ideal':'none','gate':'per-gate','oracle':'per-oracle'}.get(mode,mode)
    if mode!='none':
        from .numerical import rational
        design={'mode':mode}
        if mode=='per-gate':
            p2=rational(noise.get('p2',0))
            design.update(p2=str(p2),p1=str(rational(noise.get('p1',p2/10))))
        elif mode=='per-oracle':design['p_oracle']=str(rational(noise.get('p_oracle',noise.get('probability',0))))
        else:raise ValueError('unknown noise design')
        family['noise_design']=design
    return canonical(family)


def _decimal_string(value):
    return str(value if isinstance(value, Decimal) else Decimal(str(value)))


def _mean(values):
    with localcontext() as ctx:
        ctx.prec = 80
        return sum(values, Decimal(0)) / len(values) if values else None


def _mean_bound(values, upper=False):
    with localcontext() as ctx:
        ctx.prec = max(80, max((len(v.as_tuple().digits) for v in values), default=1)+
                       len(str(len(values)))+8)
        ctx.rounding = ROUND_CEILING if upper else ROUND_FLOOR
        return sum(values, Decimal(0)) / len(values)


def _complete_statistics(values, planned):
    if not values:
        return {"n": 0, "selection": "completed endpoints only; no completed endpoint",
                "mean": None, "median": None, "percentile_05": None, "percentile_95": None}
    arr = np.asarray([float(v) for v in values])
    return {"n": len(values), "selection": f"completed endpoints only: {len(values)}/{planned} planned trials",
            "mean": _decimal_string(_mean(values)), "median": float(np.median(arr)),
            "percentile_05": float(np.quantile(arr, .05)),
            "percentile_95": float(np.quantile(arr, .95)),
            "percentiles_are_mean_confidence_intervals": False}


def _read_record(task, output, expected_source=None, retain_segments=False):
    c = task["config"]
    T, R = int(c["public"]["T"]), Decimal(c["public"]["reward_bound"])
    with localcontext() as ctx:
        ctx.prec = max(100, len(R.as_tuple().digits)+len(str(T))+8)
        full = 2*R*T
    path = output / task["config_hash"] / _method(c) / f'{task["trial_id"]}.json'
    checkpoint = path.with_name(f'{task["trial_id"]}.checkpoint.json')
    basic = {"task_id": task["task_id"], "trial_id": int(task["trial_id"]),
             "config_hash": task["config_hash"], "method": _method(c),
             "family": _family(c), "T": T, "path": str(path),
             "status": "missing", "reason": "result_file_missing", "queries_used": 0,
             "bounds": [Decimal(0), full], "terminal": None,
             "elapsed_seconds": None, "cpu_seconds": None, "segments": None,
             "runtime": None, "runtime_signature": None, "instance_id": None,
             "trajectory":None,"coverage":None}
    checkpoint_only = not path.is_file() and checkpoint.is_file()
    if not path.is_file() and not checkpoint_only:
        return basic
    evidence_path = checkpoint if checkpoint_only else path
    try:
        r = load_json(evidence_path)
        if checkpoint_only:
            saved = r
            r = {"trial_id": saved["trial_id"], "config_hash": saved["config_hash"],
                 "config": saved["config"], "provenance": saved["provenance"],
                 "queries_used": saved["ledger"]["queries_used"], "ledger": saved["ledger"],
                 "run_status": "resource_censored", "terminal_regret": None,
                 "censoring_reason": "interrupted_without_final_result",
                 "elapsed_seconds": saved.get("elapsed_seconds"),
                 "cpu_seconds": saved.get("cpu_seconds"),
                 "evaluation": saved.get("evaluation", {}),"trajectory":saved.get('trajectory')}
        if r["config_hash"] != task["config_hash"] or int(r["trial_id"]) != int(task["trial_id"]):
            raise ValueError("result task identity mismatch")
        if "config" in r and digest(r["config"]) != task["config_hash"]:
            raise ValueError("result config does not match hash")
        source = r.get("provenance", {}).get("source_sha256")
        if expected_source and source != expected_source:
            raise ValueError("result source differs from fixed manifest")
        t = int(r["queries_used"])
        if int(r.get("ledger", {}).get("T", T)) != T:
            raise ValueError("ledger horizon differs from task configuration")
        prefix = Decimal(r.get("ledger", {}).get("regret", r.get("regret_bounds", ["0"])[0]))
        if not 0 <= t <= T or not prefix.is_finite() or prefix < 0 or prefix > full:
            raise ValueError("invalid prefix accounting")
        status = r["run_status"]
        terminal = None
        if status in COMPLETE:
            if t != T or r.get("terminal_regret") is None:
                raise ValueError("completed result lacks full endpoint")
            terminal = Decimal(r["terminal_regret"])
            if terminal != prefix:
                raise ValueError("terminal/prefix regret mismatch")
        segments = r.get("ledger", {}).get("segments", [])
        last_t, last_r = 0, Decimal(0)
        for seg in segments:
            tt, rr = int(seg["end_t"]), Decimal(seg["cumulative_regret"])
            if tt < last_t or rr < last_r:
                raise ValueError("nonmonotone cumulative trajectory")
            last_t, last_r = tt, rr
        if segments and (last_t != t or last_r != prefix):
            raise ValueError("trajectory endpoint does not match prefix accounting")
        trajectory=r.get('trajectory')
        grid=c['resources'].get('evaluation_grid',[])
        if grid and trajectory is None and t:
            raise ValueError('missing required evaluation-grid trajectory')
        if trajectory is not None and grid:
            if trajectory.get('T_star')!=T or trajectory.get('grid')!=grid:
                raise ValueError('recorded evaluation grid differs from config')
            points=trajectory.get('points',[])
            expected=[x for x in grid if x<=t]
            if [p['t'] for p in points]!=expected:
                raise ValueError('missing/duplicate/out-of-order trajectory grid point')
            previous=Decimal(0)
            for point in points:
                value=Decimal(point['regret'])
                if not value.is_finite() or value<previous or value>prefix:
                    raise ValueError('invalid evaluation trajectory regret')
                previous=value
            if points and (points[0]['regret']!='0' or (t==T and Decimal(points[-1]['regret'])!=prefix)):
                raise ValueError('evaluation trajectory endpoint mismatch')
        with localcontext() as ctx:
            ctx.prec = max(100, len(prefix.as_tuple().digits)+len(R.as_tuple().digits)+len(str(T))+8)
            high = prefix + 2*R*(T-t)
        runtime = {key:r.get("provenance", {}).get(key) for key in ("python", "packages", "platform")}
        # Recompute learning-stage evidence instead of trusting a saved coverage flag.
        # Older/synthetic accounting fixtures may contain no policy-stage evidence.
        from .coverage import lifecycle_coverage
        try:coverage=lifecycle_coverage(r)
        except (ValueError,TypeError,KeyError,IndexError):coverage=None
        basic.update(status=status, reason=r.get("censoring_reason"), queries_used=t,
                     evidence_path=str(evidence_path),
                     bounds=[prefix, high], terminal=terminal,
                     elapsed_seconds=r.get("elapsed_seconds"), cpu_seconds=r.get("cpu_seconds"),
                     segments=segments if retain_segments else None,
                     completed_qme_calls=r.get("ledger", {}).get("completed_qme_calls"),
                     runtime=runtime, runtime_signature=digest(runtime),
                     instance_id=r.get("evaluation", {}).get("instance_id"),
                     trajectory=trajectory,coverage=coverage)
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError, UnicodeError) as error:
        basic.update(status="invalid_result", evidence_path=str(evidence_path),
                     reason=("invalid_checkpoint: " if checkpoint_only else "")+str(error))
    return basic


def _paired(comparison_id, family, T, baseline, numerator_records, baseline_records,
            diagnostic_only=False):
    proposed = "pb" if '"geometry":"cube"' in family else "pdr"
    common = sorted(set(numerator_records) & set(baseline_records))
    unmatched_num = sorted(set(numerator_records)-set(baseline_records))
    unmatched_den = sorted(set(baseline_records)-set(numerator_records))
    zeros = Counter()
    logs = []
    complete_ids, positive_ids, incomplete_ids, invalid_pair_ids = [], [], [], []
    pairing_errors = []
    pair_bounds = []
    for trial in common:
        a, b = numerator_records[trial], baseline_records[trial]
        pair_bounds.append({"trial_id": trial,
                            "numerator_regret_bounds": list(map(str, a["bounds"])),
                            "denominator_regret_bounds": list(map(str, b["bounds"])),
                            "numerator_instance_id": a.get("instance_id"),
                            "denominator_instance_id": b.get("instance_id")})
        if a["terminal"] is None or b["terminal"] is None:
            incomplete_ids.append(trial)
            continue
        complete_ids.append(trial)
        if a.get("instance_id") is not None and b.get("instance_id") is not None and a["instance_id"] != b["instance_id"]:
            invalid_pair_ids.append(trial)
            pairing_errors.append({"trial_id":trial, "reason":"complete_endpoints_have_different_instance_ids",
                "numerator_instance_id":a["instance_id"], "denominator_instance_id":b["instance_id"]})
            continue
        aa, bb = a["terminal"], b["terminal"]
        if aa == 0 or bb == 0:
            zeros["both_zero" if aa == bb == 0 else "numerator_zero_only" if aa == 0 else "denominator_zero_only"] += 1
            continue
        with localcontext() as ctx:
            ctx.prec = 80
            logs.append(float(aa.ln()-bb.ln()))
        positive_ids.append(trial)
    pairing_complete = bool(common) and len(complete_ids) == len(common) and not invalid_pair_ids
    positive_pairs_complete = pairing_complete and len(positive_ids) == len(common)
    diagnostic_only = diagnostic_only or len(common) < 2
    primary_valid = positive_pairs_complete and not diagnostic_only
    out = {"comparison_id": comparison_id, "family": family, "T": T,
           "numerator": proposed, "denominator": baseline,
           "planned_pair_trial_ids": common, "planned_pairs": len(common),
           "unpaired_numerator_trial_ids": unmatched_num,
           "unpaired_denominator_trial_ids": unmatched_den,
           "completed_pair_trial_ids": complete_ids, "incomplete_pair_trial_ids": incomplete_ids,
           "invalid_pair_trial_ids": invalid_pair_ids, "pairing_errors": pairing_errors,
           "positive_completed_pair_trial_ids": positive_ids, "zero_cases": dict(zeros),
           "pair_regret_bounds": pair_bounds,
           "pairing_complete": pairing_complete,
           "positive_pairs_complete": positive_pairs_complete,
           "diagnostic_only": diagnostic_only,
           "primary_inference_valid": primary_valid,
           "inference_scope": "diagnostic only; no overall advantage inference" if diagnostic_only else
               "all predefined common pairs" if primary_valid else
               "descriptive completed positive subset; no overall advantage inference",
           "bootstrap": {"generator": "PCG64", "root": BOOTSTRAP_ROOT,
                         "seed_sequence": [BOOTSTRAP_ROOT, comparison_id, 3],
                         "repetitions": BOOTSTRAP_REPETITIONS, "confidence": .95},
           "mean_log_ratio": None, "geometric_mean_ratio": None,
           "log_ratio_confidence_interval": None, "ratio_confidence_interval": None}
    if logs:
        data = np.array(logs)
        point = float(data.mean())
        with localcontext() as ctx:
            ctx.prec = 50
            ratio = str(Decimal(str(point)).exp())
        out.update(mean_log_ratio=point, geometric_mean_ratio=ratio)
        if not diagnostic_only and len(logs) >= 2:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([BOOTSTRAP_ROOT, comparison_id, 3])))
            means = data[rng.integers(len(data), size=(BOOTSTRAP_REPETITIONS, len(data)))].mean(axis=1)
            lo, hi = np.quantile(means, [.025, .975])
            with localcontext() as ctx:
                ctx.prec = 50
                interval = [str(Decimal(str(float(x))).exp()) for x in (lo, hi)]
            out.update(log_ratio_confidence_interval=[float(lo), float(hi)],
                       ratio_confidence_interval=interval)
    return out


def _crossovers(comparisons):
    by_family = defaultdict(list)
    for comparison in comparisons:
        by_family[(comparison["family"], comparison["denominator"])].append(comparison)
    answer = []
    for (family, baseline), rows in sorted(by_family.items()):
        rows.sort(key=lambda row: row["T"])
        qualifying = [r["primary_inference_valid"] and
                      r["log_ratio_confidence_interval"] is not None and
                      r["log_ratio_confidence_interval"][1] < 0 for r in rows]
        windows = []
        for i in range(2, len(rows)):
            if all(qualifying[i-2:i+1]):
                windows.append([r["T"] for r in rows[i-2:i+1]])
        diagnostic_only = bool(rows) and all(r.get("diagnostic_only", False) for r in rows)
        answer.append({"family": family, "denominator": baseline,
            "predefined_horizons": [r["T"] for r in rows],
            "criterion": "upper 95% paired ratio interval below 1 at three adjacent predefined horizons",
            "status": "diagnostic_only" if diagnostic_only else
                "observed_three_horizon_evidence" if windows else "right_censored",
            "evidence_windows": windows,
            "right_censored_at": None if windows or diagnostic_only else max((r["T"] for r in rows), default=None)})
    return answer


def _plot(summary, records, destination):
    if summary.get('trajectory_groups'):
        return _plot_fixed_trajectories(summary,records,destination)
    os.environ.setdefault("MPLCONFIGDIR", str(destination / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    families = sorted(set(row["family"] for row in summary["groups"]))
    paths = {"endpoint": [], "trajectories": []}
    # Every fixed family gets a panel; sorted pagination is determined by the
    # manifest and never by measured regret or completion.
    for page, start in enumerate(range(0, max(len(families), 1), 6)):
        selected = families[start:start+6]
        count = max(len(selected), 1)
        fig, axs = plt.subplots(math.ceil(count/2), min(count, 2), squeeze=False,
                                figsize=(12, 3.8*math.ceil(count/2)))
        for ax, family in zip(axs.flat, selected):
            rows = [r for r in summary["groups"] if r["family"] == family]
            for method in sorted(set(r["method"] for r in rows)):
                rr = sorted((r for r in rows if r["method"] == method), key=lambda r:r["T"])
                xx = np.array([r["T"] for r in rr], dtype=float)
                low = np.array([float(r["all_planned_mean_regret_bounds"][0]) for r in rr])
                high = np.array([float(r["all_planned_mean_regret_bounds"][1]) for r in rr])
                line, = ax.plot(xx, low, ":", alpha=.45)
                ax.fill_between(xx, low, high, color=line.get_color(), alpha=.09)
                completed = [(r["T"], r["completed_statistics"]["mean"]) for r in rr
                             if r["completed_statistics"]["mean"] is not None]
                if completed:
                    ax.plot([float(x) for x, _ in completed], [float(y) for _, y in completed],
                            "o-", color=line.get_color(), markersize=3, label=method)
                else:
                    ax.plot([], [], color=line.get_color(), label=method+" (no endpoint)")
            import json
            spec = json.loads(family)
            i = spec["instance"]
            ax.set_title(f'{i["geometry"]}, d={i["d"]}, s0={i["s0"]}, norm={i["norm"]}, H={i["reward_half_range"]}')
            ax.set_xscale("log")
            ax.set_xlabel("Independent restart target T")
            ax.set_ylabel("Endpoint pseudo-regret")
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        for ax in list(axs.flat)[len(selected):]:
            ax.set_visible(False)
        fig.suptitle("Endpoints: dots = completed-subset mean; shaded region = all-planned deterministic mean bounds", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .97))
        name = "endpoint.png" if page == 0 else f"endpoint-{page+1:03d}.png"
        fig.savefig(destination/name, dpi=150)
        paths["endpoint"].append(name)
        plt.close(fig)

        fig, axs = plt.subplots(math.ceil(count/2), min(count, 2), squeeze=False,
                                figsize=(12, 3.8*math.ceil(count/2)))
        for ax, family in zip(axs.flat, selected):
            selected_records = [r for r in records if r["family"] == family and r["trial_id"] == 0]
            for method in sorted(set(r["method"] for r in selected_records)):
                rr = [r for r in selected_records if r["method"] == method]
                record = max(rr, key=lambda r:r["T"])
                segs = record["segments"] or []
                xx = [0.0]+[float(s["end_t"]) for s in segs]
                yy = [0.0]+[float(s["cumulative_regret"]) for s in segs]
                ax.plot(xx, yy, "o", markersize=2,
                        label=f'{method}; T={record["T"]}; {record["status"]}')
            ax.set_title("Fixed trial 0, largest predefined T per method")
            ax.set_xlabel("Queries within one fixed policy trajectory")
            ax.set_ylabel("Cumulative pseudo-regret")
            ax.grid(alpha=.2)
            ax.legend(fontsize=6)
        for ax in list(axs.flat)[len(selected):]:
            ax.set_visible(False)
        fig.suptitle("Recorded batch endpoints only; no interpolation inside random exploration batches", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .97))
        name = "trajectories.png" if page == 0 else f"trajectories-{page+1:03d}.png"
        fig.savefig(destination/name, dpi=150)
        paths["trajectories"].append(name)
        plt.close(fig)
    return paths


def summarize(manifest: dict | str | Path, output: Path, destination: Path) -> dict:
    if not isinstance(manifest, dict):
        manifest = load_json(manifest)
    output, destination = Path(output), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tasks = manifest["tasks"]
    seen = set();quantum_protocols=defaultdict(set)
    for task in tasks:
        identity = (task["config_hash"], _method(task["config"]), int(task["trial_id"]))
        if identity in seen:
            raise ValueError("duplicate task in manifest")
        seen.add(identity)
        if task["config_hash"] != digest(task["config"]):
            raise ValueError("manifest configuration hash mismatch")
        c=task['config'];b=c['backend']
        if b['backend_id'].startswith('bounded'):
            quantum_protocols[_family(c)].add((b['backend_id'],b.get('budget_profile'),b.get('arithmetic_mode')))
    if any(len(values)>1 for values in quantum_protocols.values()):
        raise ValueError('mixed quantum execution/price protocols in one comparison family; use separate manifests and output roots')
    expected_source = manifest.get("provenance", {}).get("source_sha256")
    largest_T = defaultdict(int)
    for task in tasks:
        c = task["config"]
        key = (_family(c), _method(c))
        largest_T[key] = max(largest_T[key], int(c["public"]["T"]))
    records = [_read_record(t, output, expected_source,
        retain_segments=int(t["trial_id"]) == 0 and
            int(t["config"]["public"]["T"]) == largest_T[(_family(t["config"]), _method(t["config"]))])
        for t in tasks]
    runtime_registry = {}
    family_runtimes = defaultdict(set)
    for record in records:
        if record["runtime_signature"] is not None:
            runtime_registry[record["runtime_signature"]] = record["runtime"]
            family_runtimes[record["family"]].add(record["runtime_signature"])
    for family, signatures in family_runtimes.items():
        if len(signatures) > 1:
            raise ValueError("mixed actual runtime signatures within one instance family; "
                "use separate output directories for software/platform comparisons: " + family)
    by_config = defaultdict(list)
    configs = {}
    for task, record in zip(tasks, records):
        by_config[task["config_hash"]].append(record)
        configs[task["config_hash"]] = task["config"]
    groups = []
    for config_hash, rr in sorted(by_config.items()):
        config = configs[config_hash]
        complete = [r["terminal"] for r in rr if r["terminal"] is not None]
        bounds = [str(_mean_bound([r["bounds"][side] for r in rr], upper=bool(side))) for side in (0, 1)]
        statuses = Counter(r["status"] for r in rr)
        groups.append({"config_hash": config_hash, "family": _family(config),
            "method": _method(config), "T": int(config["public"]["T"]),
            "planned": len(rr), "completed": len(complete),
            "censored": sum(r["status"] in ("resource_censored", "numerically_unresolved") for r in rr),
            "missing": statuses.get("missing", 0), "status_counts": dict(statuses),
            "reason_counts": dict(Counter(r["reason"] for r in rr if r["reason"])),
            "resource_settings": config["resources"],
            "actual_runtime_signatures": sorted({r["runtime_signature"] for r in rr if r["runtime_signature"] is not None}),
            "all_planned_mean_regret_bounds": bounds,
            "completed_statistics": _complete_statistics(complete, len(rr)),
            "elapsed_seconds_observed": [r["elapsed_seconds"] for r in rr if r["elapsed_seconds"] is not None],
            "cpu_seconds_observed": [r["cpu_seconds"] for r in rr if r["cpu_seconds"] is not None],
            "theory_applicability": "consult per-task public preflight; execution status does not imply guarantee coverage"})
    # Register comparisons before drawing bootstrap randomness.
    pairing = defaultdict(dict)
    for r in records:
        key = (r["family"], r["T"], r["method"])
        if r["trial_id"] in pairing[key]:
            raise ValueError("ambiguous pairing: same instance/trial/method in multiple configs")
        pairing[key][r["trial_id"]] = r
    comparison_keys = []
    families = sorted(set(r["family"] for r in records))
    for family in families:
        proposed = "pb" if '"geometry":"cube"' in family else "pdr"
        methods = sorted(set(r["method"] for r in records if r["family"] == family)-{proposed})
        horizons = sorted(set(r["T"] for r in records if r["family"] == family))
        for baseline in methods:
            for T in horizons:
                comparison_keys.append((family, T, baseline))
    comparison_keys.sort(key=canonical)
    metadata = manifest.get("metadata", {})
    diagnostic_only = metadata.get("diagnostic_only") is True or metadata.get("purpose") in {
        "local-one-trial-pilot", "diagnostic-only", "pilot", "diagnostic"
    }
    comparisons = [_paired(i, family, T, method,
                          pairing[(family, T, "pb" if '"geometry":"cube"' in family else "pdr")],
                          pairing[(family, T, method)], diagnostic_only=diagnostic_only)
                   for i, (family, T, method) in enumerate(comparison_keys)]
    report = {"schema_version": 1, "manifest_metadata": manifest.get("metadata", {}),
        "provenance": manifest.get("provenance", {}), "planned_tasks": len(tasks),
        "status_counts": dict(Counter(r["status"] for r in records)), "groups": groups,
        "resource_summary": {
            "censoring_reason_counts": dict(Counter(r["reason"] for r in records
                if r["status"] in ("resource_censored", "numerically_unresolved"))),
            "elapsed_seconds_observed_total": sum(r["elapsed_seconds"] for r in records
                if r["elapsed_seconds"] is not None),
            "cpu_seconds_observed_total": sum(r["cpu_seconds"] for r in records
                if r["cpu_seconds"] is not None)},
        "comparison_registry": [[f, T, m] for f, T, m in comparison_keys],
        "paired_comparisons": comparisons, "crossovers": _crossovers(comparisons),
        "bootstrap_root": BOOTSTRAP_ROOT,
        "actual_runtime_registry": runtime_registry,
        "statistical_rules": {"missing_bounds": "[0,2 Rmax T], never a fabricated zero endpoint",
            "censored_bounds": "[observed prefix, prefix + 2 Rmax (T-t)]",
            "primary_ratio": "proposed method / baseline; paired positive complete endpoints",
            "incomplete_pairs": "no overall inference from completed subset",
            "zero_cases": "reported separately without additive offsets"},
        "tasks": [{k: ([str(x) for x in v] if k == "bounds" else v)
                   for k, v in r.items() if k not in ("segments", "terminal")}
                  for r in records]}
    report['trajectory_groups']=_trajectory_groups(records,configs,diagnostic_only)
    report['paired_trajectory_differences']=_paired_trajectory_differences(records,configs,diagnostic_only)
    report['endpoint_table']=_endpoint_table(report['groups'],records,configs,diagnostic_only)
    import csv
    table_path=destination/'endpoints.csv'
    with table_path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(report['endpoint_table'][0]) if report['endpoint_table'] else
                              ['geometry','d','s0','T','method','planned','full_budget_endpoints'])
        writer.writeheader();writer.writerows(report['endpoint_table'])
    report['tables']={'endpoints':table_path.name}
    if metadata.get('trajectory_semantics'):
        report['crossovers']={'status':'not_applicable_single_fixed_horizon',
            'reason':'R(t;T_star) prefixes are not independent horizon restarts'}
    report["plots"] = _plot(report, records, destination)
    atomic_json(destination / "summary.json", report)
    return report


def _endpoint_table(groups,records,configs,diagnostic_only):
    """Flat, missing-aware rows for main and fixed-d sparsity comparisons."""
    answer=[]
    for group in groups:
        key=group['config_hash'];c=configs[key]
        rr=[r for r in records if r['config_hash']==key]
        complete=[r for r in rr if r['terminal'] is not None]
        answer.append({'geometry':c['public']['geometry'],'d':c['public']['d'],'s0':c['instance']['s0'],
            'T':c['public']['T'],'method':_method(c),'noise':canonical(c['backend'].get('noise',{})),
            'planned':len(rr),'full_budget_endpoints':len(complete),
            'target_stage_endpoints':sum(bool((r.get('coverage') or {}).get('lifecycle_passed')) for r in complete),
            'stage_evidence_missing':sum(r.get('coverage') is None for r in rr),
            'missing':group['missing'],'censored':group['censored'],
            'all_planned_endpoints_observed':len(complete)==len(rr),
            'completed_subset_mean_regret':group['completed_statistics']['mean'],
            'all_planned_mean_regret_lower':group['all_planned_mean_regret_bounds'][0],
            'all_planned_mean_regret_upper':group['all_planned_mean_regret_bounds'][1],
            'single_trial_descriptive_only':len(rr)==1,'diagnostic_only':diagnostic_only})
    return sorted(answer,key=lambda r:(r['geometry'],r['d'],r['T'],r['s0'],r['method'],r['noise']))


def _trajectory_groups(records,configs,diagnostic_only):
    answer=[]
    for key,c in configs.items():
        grid=c['resources'].get('evaluation_grid',[])
        if not grid:continue
        rr=[r for r in records if r['config_hash']==key]
        lookups=[{p['t']:p['regret'] for p in (r.get('trajectory') or {}).get('points',[])}
                 if r['status']!='invalid_result' else {} for r in rr]
        points=[]
        for t in grid:
            values=[Decimal(values[t]) for values in lookups if t in values]
            stats=_complete_statistics(values,len(rr))
            complete=len(values)==len(rr)
            points.append({'t':t,'available':len(values),'planned':len(rr),
                'all_planned_observed':complete,
                'mean':stats['mean'] if complete else None,
                'median':stats['median'] if complete else None,
                'percentile_05':stats.get('percentile_05') if complete and len(rr)>1 else None,
                'percentile_95':stats.get('percentile_95') if complete and len(rr)>1 else None,
                'observed_subset_mean':stats['mean'],
                'inference_valid':complete and len(rr)>1 and not diagnostic_only})
        answer.append({'config_hash':key,'family':_family(c),'method':_method(c),
            'T_star':c['public']['T'],'planned_trials':len(rr),'points':points,
            'single_trial_descriptive_only':len(rr)==1,
            'band':'5th--95th trial percentiles, not a mean confidence interval',
            'semantics':'R(t;T_star); no interpolation of random exploration'})
    return answer


def _paired_trajectory_differences(records,configs,diagnostic_only):
    answer=[];families=sorted({r['family'] for r in records})
    for family in families:
        parent='pb' if '"geometry":"cube"' in family else 'pdr'
        rr=[r for r in records if r['family']==family]
        parents={r['trial_id']:r for r in rr if r['method']==parent}
        for method in sorted({r['method'] for r in rr}-{parent}):
            others={r['trial_id']:r for r in rr if r['method']==method}
            ids=sorted(set(parents)&set(others))
            if not ids:continue
            grid=configs[others[ids[0]]['config_hash']]['resources'].get('evaluation_grid',[])
            if not grid:continue
            lookups={}
            for trial in ids:
                a,b=parents[trial],others[trial]
                if a.get('instance_id')!=b.get('instance_id') or a['status']=='invalid_result' or b['status']=='invalid_result':continue
                aa={p['t']:Decimal(p['regret']) for p in (a.get('trajectory') or {}).get('points',[])}
                bb={p['t']:Decimal(p['regret']) for p in (b.get('trajectory') or {}).get('points',[])}
                lookups[trial]={t:float(aa[t]-bb[t]) for t in set(aa)&set(bb)}
            seed=int(digest({'family':family,'method':method})[:8],16)
            rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([BOOTSTRAP_ROOT,seed,7])))
            indices=rng.integers(len(ids),size=(BOOTSTRAP_REPETITIONS,len(ids))) if len(ids)>1 and not diagnostic_only else None
            points=[]
            for t in grid:
                available=[trial for trial in ids if t in lookups.get(trial,{})]
                values=np.array([lookups[trial][t] for trial in available])
                valid=len(available)==len(ids)
                ci=None
                if valid and indices is not None:
                    ci=np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()
                points.append({'t':t,'available_pairs':len(values),'planned_pairs':len(ids),
                    'mean_parent_minus_comparator':float(values.mean()) if valid else None,
                    'pointwise_95_mean_difference_ci':ci})
            answer.append({'family':family,'parent':parent,'comparator':method,'trial_ids':ids,
                'points':points,'interval_scope':'pointwise, not simultaneous',
                'single_trial_descriptive_only':len(ids)==1})
    return answer


def _plot_fixed_trajectories(summary,records,destination):
    os.environ.setdefault('MPLCONFIGDIR',str(destination/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['pdf.fonttype']=42
    rows=summary['trajectory_groups'];paths={'trajectories':[],'endpoint':[]}
    families=sorted({r['family'] for r in rows})
    for mode in ('main',):
        fig,axes=plt.subplots(max(1,len(families)),1,squeeze=False,
                              figsize=(10,4*max(1,len(families))))
        for ax,family in zip(axes.flat,families):
            geometry='cube' if '"geometry":"cube"' in family else 'ball'
            parent='pb' if geometry=='cube' else 'pdr'
            selected=[r for r in rows if r['family']==family and
                r['method'] in (parent,'estc','warm-popart')]
            for row in sorted(selected,key=lambda r:(r['method']!=parent,r['method'])):
                pp=row['points'];xx=[p['t'] for p in pp]
                yy=[float(p['mean']) if p['mean'] is not None else np.nan for p in pp]
                line,=ax.plot(xx,yy,label=row['method']+f" (n={row['planned_trials']})")
                if row['planned_trials']>1:
                    low=[p['percentile_05'] if p['percentile_05'] is not None else np.nan for p in pp]
                    high=[p['percentile_95'] if p['percentile_95'] is not None else np.nan for p in pp]
                    ax.fill_between(xx,low,high,color=line.get_color(),alpha=.14)
                    for record in records:
                        if record['config_hash']==row['config_hash'] and record['status']!='invalid_result':
                            points=(record.get('trajectory') or {}).get('points',[])
                            ax.plot([p['t'] for p in points],[float(p['regret']) for p in points],
                                    color=line.get_color(),alpha=.06,lw=.5)
            ax.set_xscale('symlog',linthresh=1)
            ax.set_xlim(left=0)
            ax.set_xlabel('Cumulative source queries t (one fixed T_star policy)')
            ax.set_ylabel('Cumulative pseudo-regret')
            import json
            instance=json.loads(family)['instance']
            ax.set_title(f"{geometry}, d={instance['d']}, s={instance['s0']}")
            ax.grid(alpha=.2);ax.legend(fontsize=8)
        single=all(r['planned_trials']==1 for r in rows)
        fig.suptitle('Single trial per method; descriptive only, no confidence bands' if single else
                     'Mean trajectories; bands show 5th--95th trial percentiles')
        fig.tight_layout(rect=(0,0,1,.96))
        for extension in ('png','svg'):
            name=f'trajectories-{mode}.{extension}'
            fig.savefig(destination/name,dpi=160)
            paths['trajectories'].append(name)
        plt.close(fig)
    return paths
