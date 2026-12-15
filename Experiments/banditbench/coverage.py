"""Public circuit forecasts and outcome-based lifecycle checks, without retuning."""
from .numerical import rational
from .runtime import exceeds


def circuit_forecast(plan, resources, noise=None):
    M = int(plan['M']); m = M.bit_length()-1 if M else 0
    n = m+1 if M else 1
    noise = noise or {}; noisy = any(rational(noise.get(k, 0)) for k in ('p1','p2','p_oracle'))
    state_bytes = 16*((4**n) if noisy else (2**n))
    gate_upper = 64*M+8*m*m+100 if M else 4
    memory = 8*state_bytes+1000*gate_upper
    checks = {'phase_qubits':not exceeds(resources,'max_phase_qubits',m,8),
              'total_qubits':not exceeds(resources,'max_circuit_qubits',n,9),
              'density_qubits':not noisy or not exceeds(resources,'max_density_qubits',n,9),
              'memory_forecast':not exceeds(resources,'memory_bytes',memory),
              'source_calls_per_vote':not exceeds(resources,'max_circuit_source_calls',2*M-1 if M else 0,100000),
              'gate_upper_bound_within_cap':not exceeds(resources,'max_circuit_gates',gate_upper,100000)}
    return {'required_phase_qubits':m,'required_total_qubits':n,'state_bytes':state_bytes,
            'working_memory_forecast_bytes':memory,'gate_count_upper_bound':gate_upper,
            'checks':checks,'initial_request_resource_forecast_passed':all(checks.values()),
            'numerical_certificate':'computed at execution; not established by this engineering forecast',
            'complete_adaptive_stages':'unknown from first request; verify observed lifecycle',
            'accuracy_repetitions_and_price_unchanged':True}


def lifecycle_coverage(result):
    c=result['config']; state=result.get('policy_state') or {}; family=c['algorithm']['algo_id']
    phases={}
    for segment in result.get('ledger',{}).get('segments',[]):
        phases[segment['phase']]=phases.get(segment['phase'],0)+segment['queries']
    normal=result['run_status'] in ('completed','completed_budget_prefix') and result['queries_used']==c['public']['T']
    commit=phases.get('commit',0)>0
    dense_commit=state.get('stage')=='committed' and len(state.get('support',[]))==c['public']['d'] and commit
    profile=c['resources'].get('coverage_profile','dense-branch')
    if family=='pb':
        target=dense_commit if profile=='dense-branch' else bool(state.get('support',[])) and phases.get('detection',0)>0
    elif family=='pdr':
        target=state.get('initialization_complete') is True and state.get('extra_remaining')==0
        target=target and state.get('k',0)>=1
    elif family=='estc':target='lasso' in state.get('numerical',{}) and commit
    elif family=='warm-popart':target=all(k in state.get('numerical',{}) for k in ('block_A','block_B')) and commit
    else:target=commit
    estimates=[d['estimator'] for d in result.get('diagnostics',[])]
    quantum=c['backend']['backend_id'].startswith('bounded')
    gate= c['backend']['backend_id']=='bounded-qae-circuit-v1'
    applied=sum(e.get('circuit',{}).get('simulator',{}).get('basis_gate_applications',0) for e in estimates)
    certificates=all(e.get('statistical_guarantee') in ('certified_bounded_QME_interface','deterministic_range_certificate') for e in estimates)
    gate_valid=not quantum or (gate and applied>0 and certificates and bool(estimates))
    ideal=c['backend']['backend_id']=='bounded-qae-spectral-v1'
    noise_mode=c['backend'].get('arithmetic_mode')=='gate-floating-diagnostic'
    execution_valid=(not quantum or (ideal and all(e.get('kernel_tv_bound') in ('0','0 (certified interval random-bit sampler)') for e in estimates))
                     or gate_valid or (gate and noise_mode and applied>0 and bool(estimates)))
    evaluation=result.get('evaluation',{});truth=evaluation.get('theta')
    support_diagnostic=None
    if family=='pb' and truth is not None:
        true_support={i for i,x in enumerate(truth) if rational(x)!=0}
        detected=set(state.get('support',[]))
        incumbent=state.get('incumbent',[])
        support_diagnostic={'evaluation_only':True,'true_support_size':len(true_support),
            'certified_count':len(detected),'missing_count':len(true_support-detected),
            'false_positive_count':len(detected-true_support),
            'support_exact':detected==true_support,
            'certified_sign_errors':sum(1 for i in detected if rational(truth[i])*rational(incumbent[i])<=0)}
    return {'normal_budget_endpoint':normal,'target_stages_reached':bool(target),
            'coverage_profile':profile,'dense_commit_branch_reached':bool(dense_commit) if family=='pb' else None,
            'observed_stage_state':{key:state.get(key) for key in ('stage','k','initialization_complete','extra_remaining')},
            'certified_support_size':len(state.get('support',[])),
            'support_recovery_diagnostic':support_diagnostic,
            'actual_computed_basis_gate_applications':applied,
            'certified_gate_execution':gate_valid,'phase_queries':phases,
            'estimator_execution_valid':bool(execution_valid),
            'actual_circuit_execution_observed':applied>0,
            'noiseless_estimator_guarantee':not noise_mode,
            'budget_execution_valid':bool(normal and execution_valid),
            'lifecycle_passed':bool(normal and target and execution_valid),
            'algorithm':c['algorithm']['variant'],'geometry':c['public']['geometry']}




def check_coverage(manifest, output):
    """Read all frozen tasks, retaining missing and failed cases explicitly."""
    from .config import digest, provenance
    from .storage import load_json
    from .statistics import _read_record
    from pathlib import Path
    output=Path(output)
    current=provenance(); expected=manifest['provenance']['source_sha256']; rows=[]
    for task in manifest['tasks']:
        path=output/task['config_hash']/task['config']['algorithm']['variant']/f"{task['trial_id']}.json"
        row={'task_id':task['task_id'],'trial_id':task['trial_id'],'config_hash':task['config_hash'],
             'algorithm':task['config']['algorithm']['variant'],'geometry':task['config']['public']['geometry'],
             'path':str(path),'lifecycle_passed':False,'identity_matches':False,
             'budget_execution_valid':False,'target_stages_reached':False,
             'instance_id':None,'accounting_valid':False}
        if not path.exists():row['run_status']='missing'
        else:
            try:
                r=load_json(path)
                identity=(digest(r['config'])==task['config_hash']==digest(task['config']) and
                          r['trial_id']==task['trial_id'] and r['provenance']==manifest['provenance'])
                accounting=_read_record(task,output,expected)
                row.update(lifecycle_coverage(r),run_status=r['run_status'],identity_matches=identity)
                row['accounting_valid']=accounting['status']!='invalid_result'
                row['instance_id']=r.get('evaluation',{}).get('instance_id')
                valid=identity and row['accounting_valid']
                row['budget_execution_valid']=row['budget_execution_valid'] and valid
                row['lifecycle_passed']=row['lifecycle_passed'] and valid
                if not identity:row['evidence_status']='configuration_or_provenance_mismatch'
                elif not row['accounting_valid']:
                    row['evidence_status']='invalid_endpoint_accounting'
                    row['reason']=accounting.get('reason')
            except (OSError,ValueError,KeyError,TypeError) as e:
                row.update(run_status='unreadable_evidence',reason=str(e),lifecycle_passed=False)
        rows.append(row)
    sparse=manifest.get('metadata',{}).get('suite') in ('main','noise','sparsity')
    budget_passed=bool(rows) and current['source_sha256']==expected and all(r['budget_execution_valid'] for r in rows)
    matrix=_completion_matrix(manifest,rows)
    return {'provenance':current,'manifest_source_sha256':expected,
            'current_source_matches':current['source_sha256']==expected,
            'passed':budget_passed if sparse else bool(rows) and current['source_sha256']==expected and all(r['lifecycle_passed'] for r in rows),
            'budget_execution_passed':budget_passed,
            'stage_coverage_passed':bool(rows) and all(r['lifecycle_passed'] for r in rows),
            'counts':{'planned_tasks':len(rows),'normal_budget_endpoints':sum(r.get('normal_budget_endpoint',False) for r in rows),
                'valid_budget_endpoints':sum(r['budget_execution_valid'] for r in rows),
                'observed_target_stages':sum(r['target_stages_reached'] for r in rows),
                'valid_target_stage_endpoints':sum(r['lifecycle_passed'] for r in rows),
                'missing_tasks':sum(r['run_status']=='missing' for r in rows)},
            'repetition_policy':manifest.get('metadata',{}).get('repetition_policy'),
            'completion_matrix':matrix,
            'planned_matrix_complete':bool(matrix) and all(r['planned_matrix_complete'] for r in matrix),
            'stage_interpretation':'target stages describe observed learning coverage; a finite-budget stage miss is not an execution failure',
            'tasks':rows,'inference':'budget validity and stage coverage are separate; single trials establish no algorithm advantage or confidence interval'}


def _completion_matrix(manifest, rows):
    """Report paired endpoint and stage evidence for each exact declared setting."""
    from collections import defaultdict
    from .statistics import _family
    groups=defaultdict(list)
    for task,row in zip(manifest['tasks'],rows):
        groups[(_family(task['config']),task['config']['public']['T'])].append((task,row))
    metadata=manifest.get('metadata',{})
    declared_ids=metadata.get('repetition_policy',{}).get('trial_ids')
    answer=[]
    for (family,T),items in sorted(groups.items()):
        c=items[0][0]['config'];geometry=c['public']['geometry']
        by_method=defaultdict(dict)
        for task,row in items:
            method=task['config']['algorithm']['variant'];trial=task['trial_id']
            if trial in by_method[method]:raise ValueError('duplicate method/trial in coverage setting')
            by_method[method][trial]=row
        expected=metadata.get('expected_methods_by_geometry',{}).get(geometry,sorted(by_method))
        missing_methods=sorted(set(expected)-set(by_method))
        method_counts=[]
        for method in sorted(set(expected)|set(by_method)):
            trials=by_method.get(method,{})
            method_counts.append({'method':method,'planned_trial_ids':sorted(trials),
                'declared_trial_ids':declared_ids,'repetition_policy_matches':declared_ids is None or sorted(trials)==declared_ids,
                'planned':len(trials),'valid_budget_endpoints':sum(r['budget_execution_valid'] for r in trials.values()),
                'target_stage_endpoints':sum(r['lifecycle_passed'] for r in trials.values()),
                'missing_result_trials':[t for t,r in sorted(trials.items()) if r['run_status']=='missing']})
        parent='pb' if geometry=='cube' else 'pdr';pairs=[]
        for baseline in sorted(set(expected)-{parent}):
            aa=by_method.get(parent,{});bb=by_method.get(baseline,{})
            ids=sorted(set(aa)&set(bb));valid=[];stages=[];mismatched=[]
            for trial in ids:
                a,b=aa[trial],bb[trial]
                paired=a.get('instance_id') is not None and a.get('instance_id')==b.get('instance_id')
                if a['budget_execution_valid'] and b['budget_execution_valid']:
                    if paired:
                        valid.append(trial)
                        if a['lifecycle_passed'] and b['lifecycle_passed']:stages.append(trial)
                    else:mismatched.append(trial)
            pairs.append({'parent':parent,'baseline':baseline,'planned_pair_trial_ids':ids,
                'unpaired_parent_trial_ids':sorted(set(aa)-set(bb)),
                'unpaired_baseline_trial_ids':sorted(set(bb)-set(aa)),
                'valid_endpoint_pair_trial_ids':valid,'target_stage_pair_trial_ids':stages,
                'unverified_instance_pair_trial_ids':mismatched})
        answer.append({'family':family,'geometry':geometry,'d':c['public']['d'],'s0':c['instance']['s0'],'T':T,
            'noise':c['backend'].get('noise'),'expected_methods':expected,'missing_methods':missing_methods,
            'planned_matrix_complete':not missing_methods and all(r['repetition_policy_matches'] for r in method_counts),
            'methods':method_counts,'paired_targets':pairs})
    return answer
