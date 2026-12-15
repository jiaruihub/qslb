from decimal import Decimal, localcontext
from pathlib import Path
import copy
import pytest

from Experiments.banditbench.config import base_config, freeze_tasks as _freeze_tasks
from Experiments.banditbench.statistics import summarize
from Experiments.banditbench.storage import atomic_json


def freeze_tasks(*args, **kwargs):
    result = _freeze_tasks(*args, **kwargs)
    result["provenance"]["source_sha256"] = "statistics-fixture-source"
    return result


def result_for(task, output, regret, *, status="completed", t=None, reason=None):
    c=task["config"]
    T=c["public"]["T"]
    if t is None:
        t=T
    obj={"trial_id":task["trial_id"],"config_hash":task["config_hash"],
        "provenance":{"source_sha256":"statistics-fixture-source"},
        "config":c,"queries_used":t,"run_status":status,"censoring_reason":reason,
        "terminal_regret":str(regret) if status in ("completed","completed_budget_prefix") else None,
        "ledger":{"regret":str(regret),"completed_qme_calls":1,
                  "segments":[{"end_t":t,"cumulative_regret":str(regret)}]},
        "elapsed_seconds":1.5,"cpu_seconds":1.0}
    p=output/task["config_hash"]/c["algorithm"]["variant"]/f'{task["trial_id"]}.json'
    atomic_json(p,obj)
    return p


def test_censored_missing_bounds_all_planned_and_stray_result_exclusion(tmp_path):
    c=base_config("ball",4,1,10,"pdr")
    manifest=freeze_tasks([c],[3])
    output=tmp_path/"results"
    result_for(manifest["tasks"][0],output,10)
    result_for(manifest["tasks"][1],output,4,status="resource_censored",t=5,reason="wall_seconds")
    atomic_json(output/"stray"/"rogue.json",{"terminal_regret":"0"})
    report=summarize(manifest,output,tmp_path/"summary")
    group=report["groups"][0]
    assert (group["planned"],group["completed"],group["censored"],group["missing"])==(3,1,1,1)
    low,high=map(Decimal,group["all_planned_mean_regret_bounds"])
    with localcontext() as ctx:
        ctx.prec=100
        assert low*3 <= 14
        assert high*3 >= 44
    assert group["completed_statistics"]["mean"]=="10"
    assert group["completed_statistics"]["selection"].endswith("1/3 planned trials")
    assert group["reason_counts"]=={"wall_seconds":1,"result_file_missing":1}
    missing=[r for r in report["tasks"] if r["status"]=="missing"][0]
    assert missing["bounds"]==["0","20"]
    assert (tmp_path/"summary"/"summary.json").exists()
    assert (tmp_path/"summary"/"endpoint.png").exists()
    assert (tmp_path/"summary"/"trajectories.png").exists()


def paired_manifest():
    configs=[]
    for T in (10,100,1000):
        for method in ("pdr","estc"):
            configs.append(base_config("ball",4,1,T,method))
    return freeze_tasks(configs,[3]*len(configs))


def test_paired_bootstrap_frozen_registry_and_three_adjacent_rule(tmp_path):
    manifest=paired_manifest()
    output=tmp_path/"results"
    for task in manifest["tasks"]:
        method=task["config"]["algorithm"]["variant"]
        # Same trial multiplicative factors cancel in the instance-paired log ratio.
        result_for(task,output,(task["trial_id"]+1)*(.25 if method=="pdr" else 1))
    a=summarize(manifest,output,tmp_path/"a")
    b=summarize(manifest,output,tmp_path/"b")
    assert a["paired_comparisons"]==b["paired_comparisons"]
    assert len(a["paired_comparisons"])==3
    for row in a["paired_comparisons"]:
        assert row["planned_pairs"]==3
        assert row["primary_inference_valid"]
        assert float(row["geometric_mean_ratio"])==pytest.approx(.25)
        assert row["bootstrap"]["repetitions"]==2000
        assert row["bootstrap"]["seed_sequence"]==[2026102603,row["comparison_id"],3]
        assert row["log_ratio_confidence_interval"][1]<0
    assert a["crossovers"][0]["status"]=="observed_three_horizon_evidence"
    assert a["crossovers"][0]["evidence_windows"]==[[10,100,1000]]


def test_incomplete_middle_horizon_prevents_crossover_claim(tmp_path):
    manifest=paired_manifest()
    output=tmp_path/"results"
    for task in manifest["tasks"]:
        c=task["config"]
        if c["public"]["T"]==100 and c["algorithm"]["variant"]=="estc" and task["trial_id"]==1:
            continue
        result_for(task,output,.25 if c["algorithm"]["variant"]=="pdr" else 1)
    report=summarize(manifest,output,tmp_path/"summary")
    middle=[x for x in report["paired_comparisons"] if x["T"]==100][0]
    assert middle["incomplete_pair_trial_ids"]==[1]
    assert not middle["primary_inference_valid"]
    assert "no overall" in middle["inference_scope"]
    assert report["crossovers"][0]["status"]=="right_censored"
    assert report["crossovers"][0]["right_censored_at"]==1000


def test_zero_regret_cases_never_get_additive_offset(tmp_path):
    configs=[base_config("cube",4,1,100,m) for m in ("pb","estc")]
    manifest=freeze_tasks(configs,[3,3])
    for task in manifest["tasks"]:
        method=task["config"]["algorithm"]["variant"]
        values=[0,0,1] if method=="pb" else [0,1,0]
        result_for(task,tmp_path/"results",values[task["trial_id"]])
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    pair=report["paired_comparisons"][0]
    assert pair["zero_cases"]=={"both_zero":1,"numerator_zero_only":1,"denominator_zero_only":1}
    assert pair["mean_log_ratio"] is None
    assert pair["ratio_confidence_interval"] is None
    assert not pair["primary_inference_valid"]


def test_corrupt_endpoint_identity_is_not_silently_used(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,"pdr")],[1])
    path=result_for(manifest["tasks"][0],tmp_path/"results",5)
    from Experiments.banditbench.storage import load_json
    r=load_json(path)
    r["trial_id"]=2
    atomic_json(path,r)
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    assert report["status_counts"]=={"invalid_result":1}
    assert report["groups"][0]["all_planned_mean_regret_bounds"]==["0","200"]


def test_nonmonotone_fixed_trajectory_is_reported_invalid(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,"pdr")],[1])
    path=result_for(manifest["tasks"][0],tmp_path/"results",5)
    from Experiments.banditbench.storage import load_json
    r=load_json(path)
    r["ledger"]["segments"]=[{"end_t":10,"cumulative_regret":"6"},
                                  {"end_t":100,"cumulative_regret":"5"}]
    atomic_json(path,r)
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    assert report["status_counts"]=={"invalid_result":1}
    assert "nonmonotone" in report["tasks"][0]["reason"]


def test_killed_task_checkpoint_retains_last_atomic_charged_prefix(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,"pdr")],[1])
    task=manifest["tasks"][0]
    checkpoint=tmp_path/"results"/task["config_hash"] / "pdr" / "0.checkpoint.json"
    saved={"trial_id":0,"config_hash":task["config_hash"],"config":task["config"],
           "provenance":{"source_sha256":"statistics-fixture-source"},
           "ledger":{"T":100,"queries_used":20,"regret":"7",
                     "segments":[{"end_t":20,"cumulative_regret":"7"}]},
           "elapsed_seconds":2,"cpu_seconds":1}
    atomic_json(checkpoint,saved)
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    assert report["status_counts"]=={"resource_censored":1}
    row=report["tasks"][0]
    assert row["reason"]=="interrupted_without_final_result"
    assert row["queries_used"]==20
    assert row["bounds"]==["7","167"]
    assert row["evidence_path"]==str(checkpoint)
    assert report["groups"][0]["all_planned_mean_regret_bounds"]==["7","167"]
    assert report["groups"][0]["missing"]==0
    assert report["groups"][0]["completed"]==0


def test_invalid_checkpoint_cannot_supply_prefix_bounds(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,"pdr")],[1])
    task=manifest["tasks"][0]
    checkpoint=tmp_path/"results"/task["config_hash"] / "pdr" / "0.checkpoint.json"
    atomic_json(checkpoint,{"trial_id":1,"config_hash":task["config_hash"],"config":task["config"],
        "provenance":{"source_sha256":"statistics-fixture-source"},
        "ledger":{"T":100,"queries_used":20,"regret":"7","segments":[]}})
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    assert report["status_counts"]=={"invalid_result":1}
    assert report["tasks"][0]["reason"].startswith("invalid_checkpoint:")
    assert report["groups"][0]["all_planned_mean_regret_bounds"]==["0","200"]


def test_mixed_actual_runtime_in_one_family_is_explicit_error(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,m) for m in ("pdr","estc")],[1,1])
    from Experiments.banditbench.storage import load_json
    for task,platform in zip(manifest["tasks"],["Windows-11","Linux-6"]):
        path=result_for(task,tmp_path/"results",1)
        r=load_json(path)
        r["provenance"].update(python="3.12.11",packages={"numpy":"2.3.5"},platform=platform)
        atomic_json(path,r)
    with pytest.raises(ValueError,match="mixed actual runtime"):
        summarize(manifest,tmp_path/"results",tmp_path/"summary")


def test_actual_runtime_can_differ_from_manifest_creator(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,m) for m in ("pdr","estc")],[1,1])
    manifest["provenance"].update(platform="Windows-creator",python="3.12.10")
    from Experiments.banditbench.storage import load_json
    for task in manifest["tasks"]:
        path=result_for(task,tmp_path/"results",1)
        r=load_json(path)
        r["provenance"].update(python="3.12.11",packages={"numpy":"2.3.5"},platform="Linux-node")
        r["evaluation"]={"instance_id":"same-theta"}
        atomic_json(path,r)
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    assert list(report["actual_runtime_registry"].values())[0]["platform"]=="Linux-node"
    pair = report["paired_comparisons"][0]
    assert pair["pairing_complete"]
    assert not pair["primary_inference_valid"]
    assert pair["ratio_confidence_interval"] is None
    assert all(row["instance_id"]=="same-theta" for row in report["tasks"])


def test_different_non_null_instance_ids_invalidate_pair(tmp_path):
    manifest=freeze_tasks([base_config("ball",4,1,100,m) for m in ("pdr","estc")],[1,1])
    from Experiments.banditbench.storage import load_json
    for task,instance_id in zip(manifest["tasks"],["theta-A","theta-B"]):
        path=result_for(task,tmp_path/"results",1)
        r=load_json(path)
        r["evaluation"]={"instance_id":instance_id}
        atomic_json(path,r)
    report=summarize(manifest,tmp_path/"results",tmp_path/"summary")
    pair=report["paired_comparisons"][0]
    assert pair["invalid_pair_trial_ids"]==[0]
    assert pair["pairing_errors"][0]["reason"]=="complete_endpoints_have_different_instance_ids"
    assert not pair["primary_inference_valid"]
    assert pair["mean_log_ratio"] is None


@pytest.mark.parametrize("repetitions,purpose", [
    (1, None), (3, "local-one-trial-pilot"), (3, "diagnostic-only")
])
def test_pilot_never_turns_three_small_ratios_into_crossover(tmp_path, repetitions, purpose):
    configs = [base_config("ball", 4, 1, T, method)
               for T in (10, 100, 1000) for method in ("pdr", "estc")]
    manifest = freeze_tasks(configs, [repetitions]*len(configs))
    if purpose:
        manifest["metadata"]["purpose"] = purpose
    for task in manifest["tasks"]:
        result_for(task, tmp_path/"results",
                   .5 if task["config"]["algorithm"]["variant"] == "pdr" else 1)
    report = summarize(manifest, tmp_path/"results", tmp_path/"summary")
    for pair in report["paired_comparisons"]:
        assert pair["pairing_complete"]
        assert pair["diagnostic_only"]
        assert not pair["primary_inference_valid"]
        assert float(pair["geometric_mean_ratio"]) == pytest.approx(.5)
        assert pair["ratio_confidence_interval"] is None
        assert pair["log_ratio_confidence_interval"] is None
    assert report["crossovers"][0]["status"] == "diagnostic_only"
    assert report["crossovers"][0]["evidence_windows"] == []
    assert report["crossovers"][0]["right_censored_at"] is None
