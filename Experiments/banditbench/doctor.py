"""Read-only portability checks. No job submission, sampling or circuit evolution."""
import os
import psutil
from .config import provenance
from .runtime import allocated_cpus


def inspect_environment(manifest=None):
    current=provenance();report={'provenance':current,
        'physical_memory_bytes':psutil.virtual_memory().total,
        'available_memory_bytes':psutil.virtual_memory().available,
        'allocated_cpus':allocated_cpus(),
        'capabilities':{'CPU_task_parallelism':True,'GPU_kernels':False,
            'multi_node_single_circuit':False,'cross_platform_checkpoint_resume':False},
        'scheduler':{k:os.environ.get(k) for k in ('SLURM_JOB_ID','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE')},
        'passed':all(current['packages'].values()),'experiments_executed':False}
    if manifest is not None:
        from .config import digest
        expected=manifest['provenance'];same=all(current[k]==expected.get(k) for k in ('source_sha256','implementation_version','python','packages','platform'))
        circuit=manifest.get('kind')=='gate-circuit-noise-experiments'
        configurations={}
        for task in manifest['tasks']:
            h=task['config_hash'];c=task['config']
            try:
                if h!=digest(c):raise ValueError('configuration hash mismatch')
                if not circuit and h in configurations:continue
                if circuit:
                    from fractions import Fraction
                    from .circuit_experiments import _request_plan, BACKEND_ID
                    from .circuits import normalize_noise
                    if c['backend_id']!=BACKEND_ID or c['kind'] not in ('kernel','request'):
                        raise ValueError('unknown circuit request schema')
                    if c['arithmetic_mode']!='gate-floating-diagnostic':raise ValueError('incorrect circuit experiment arithmetic mode')
                    if c['budget_profile']!='qae-source-calls-v1':raise ValueError('unsupported circuit source price')
                    if type(c['repetitions']) is not int or c['repetitions']<1:raise ValueError('positive repetition count required')
                    if type(c['phase_qubits']) is not int or c['phase_qubits']<1:raise ValueError('positive phase register required')
                    H=Fraction(c['H'])
                    if not Fraction(c['sigma_bound'])>=H>0 or abs(Fraction(c['private_mean']))>H:
                        raise ValueError('invalid bounded reward source')
                    normalize_noise(c['noise'])
                    if c['kind']=='request' and not (0<Fraction(c['epsilon'])<H and 0<Fraction(c['alpha'])<=Fraction(1,2)):
                        raise ValueError('invalid estimator accuracy or failure probability')
                    plan=_request_plan(c)
                    if plan!=task['plan'] or (1<<c['phase_qubits'])!=plan['M']:
                        raise ValueError('frozen circuit plan mismatch')
                    seed=[c['seed_root'],*[int(h[j:j+8],16) for j in range(0,32,8)],2]
                    if task['seed_sequence']!=seed:raise ValueError('circuit seed identity mismatch')
                    if any(type(c['resources'][k]) is not int or c['resources'][k]<1 for k in ('cpus','blas_threads')):
                        raise ValueError('invalid circuit CPU allocation')
                    configurations[h]={'definition_ready':True,'kind':c['kind'],
                        'planned_repetitions':c['repetitions'],'votes_per_repetition':plan['R'],
                        'source_calls_per_repetition':plan['q'],'circuit_evolution_executed':False}
                else:
                    from .runner import preflight
                    configurations[h]=preflight(c)
            except (KeyError,TypeError,ValueError,ArithmeticError) as error:
                configurations[h]={'definition_ready':False,'reason':str(error)}
        report.update(task_count=len(manifest['tasks']),manifest_environment_matches=same,
            manifest_kind='circuit' if circuit else 'bandit',configurations=configurations,
            manifest_advice='matched' if same else 'generate a fresh manifest on this target environment; do not edit old provenance')
        report['passed']=report['passed'] and same and all(p['definition_ready'] for p in report['configurations'].values())
    return report
