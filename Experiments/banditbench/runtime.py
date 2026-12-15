"""Optional engineering limits and cooperative job pauses, independent of T."""
from contextlib import contextmanager
import os
import signal
import threading
import time

from .numerical import ResourceLimit


class PauseRequested(ResourceLimit):
    run_status = 'paused'


def exceeds(resources, key, value, default=None):
    cap = resources.get(key, default)
    return cap is not None and value > cap


def cap_value(resources, key, default=None):
    value = resources.get(key, default)
    return None if value is None else int(value)


@contextmanager
def job_control(session_seconds=None):
    """Signal handlers only set a flag; durable writes are never interrupted."""
    if session_seconds is not None and session_seconds <= 0:
        raise ValueError('session_seconds must be positive or None')
    requested = []; previous = {}; start = time.monotonic()
    def handler(number, frame):
        requested.append(number)
    if threading.current_thread() is threading.main_thread():
        for name in ('SIGTERM', 'SIGUSR1', 'SIGINT'):
            number = getattr(signal, name, None)
            if number is not None:
                previous[number] = signal.getsignal(number)
                signal.signal(number, handler)
    def check():
        if requested: raise PauseRequested('scheduler_signal_'+str(requested[0]))
        if session_seconds is not None and time.monotonic()-start >= session_seconds:
            raise PauseRequested('job_session_seconds')
    try: yield check
    finally:
        for number, old in previous.items():signal.signal(number, old)


def session_metadata(session_seconds=None):
    import socket
    return {'hostname':socket.gethostname(), 'pid':os.getpid(),
            'session_seconds':session_seconds,
            'scheduler':{k:os.environ.get(k) for k in (
                'SLURM_JOB_ID','SLURM_ARRAY_JOB_ID','SLURM_ARRAY_TASK_ID',
                'SLURM_RESTART_COUNT','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE')}}


def allocated_cpus():
    limits=[os.cpu_count() or 1]
    if hasattr(os,'sched_getaffinity'):limits.append(len(os.sched_getaffinity(0)))
    value=os.environ.get('SLURM_CPUS_PER_TASK')
    if value and value.isdigit():limits.append(int(value))
    return max(1,min(limits))
