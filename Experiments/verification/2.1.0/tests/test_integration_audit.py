"""Fresh small-task integration checks; no archived result is read."""
import copy
from pathlib import Path

import pytest

from banditbench.config import base_config,digest
from banditbench.runner import preflight,run_task,request_plan,make_policy
from banditbench.config import stream
from banditbench.storage import load_json


def task(method,geometry,T=1000000):
    c=base_config(geometry,4,1,T,method)
    return {"task_id":0,"trial_id":0,"config_hash":digest(c),"config":c}




def test_first_request_budget_prefix_does_not_deliver_observation(tmp_path):
    t=task("pb","cube",T=100)
    result=load_json(run_task(t,tmp_path)["path"])
    assert result["run_status"]=="completed_budget_prefix"
    assert result["queries_used"]==100
    assert result["ledger"]["completed_qme_calls"]==0
    assert result["policy_state"]["support"]==[]
    assert result["pending_request"]["prefix_execution"]=="ledger-equivalent"
    assert result["pending_request"]["command"]==result["policy_state"]["pending_command"]




