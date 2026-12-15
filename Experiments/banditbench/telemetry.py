"""Process-local inclusive timings, kept outside scientific policy/RNG state."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import copy
import time


_ACTIVE = ContextVar('banditbench_telemetry', default=None)


class Telemetry:
    def __init__(self):
        self.timings = {}
        self.io_bytes = {}
        self.peak_rss_bytes = 0

    def restore(self, saved):
        if saved:
            self.timings = copy.deepcopy(saved.get('timings', {}))
            self.io_bytes = copy.deepcopy(saved.get('io_bytes', {}))
            self.peak_rss_bytes = int(saved.get('peak_rss_bytes', 0))

    def snapshot(self):
        return {'schema_version':1, 'timing_semantics':'inclusive; nested categories overlap; excludes final result publication',
                'timings':copy.deepcopy(self.timings), 'io_bytes':copy.deepcopy(self.io_bytes),
                'io_semantics':'observed JSON stream bytes; not physical disk traffic; saved checkpoint telemetry precedes its own write',
                'peak_rss_bytes':self.peak_rss_bytes,
                'rss_semantics':'maximum observed at cooperative resource checks; not an OS high-water mark'}


@contextmanager
def collect_timings():
    telemetry = Telemetry()
    token = _ACTIVE.set(telemetry)
    try:
        yield telemetry
    finally:
        _ACTIVE.reset(token)


def start_timer():
    return (time.perf_counter(), time.process_time()) if _ACTIVE.get() is not None else None


def record_bytes(name, size):
    telemetry = _ACTIVE.get()
    if telemetry is not None:
        row = telemetry.io_bytes.setdefault(name, {'writes':0,'total_bytes':0,'max_write_bytes':0})
        row['writes'] += 1
        row['total_bytes'] += size
        row['max_write_bytes'] = max(row['max_write_bytes'],size)


def record_timer(name, started):
    telemetry = _ACTIVE.get()
    if telemetry is not None and started is not None:
        wall, cpu = time.perf_counter()-started[0], time.process_time()-started[1]
        row = telemetry.timings.setdefault(name, {'calls':0, 'wall_seconds':0.0, 'cpu_seconds':0.0})
        row['calls'] += 1
        row['wall_seconds'] += wall
        row['cpu_seconds'] += cpu


@contextmanager
def timed(name):
    started = start_timer()
    try:
        yield
    finally:
        record_timer(name, started)


def timed_function(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _ACTIVE.get() is None:
                return function(*args, **kwargs)
            with timed(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate
