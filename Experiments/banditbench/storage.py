"""Atomic JSON snapshots and per-task append events with crash rollback."""
import json
import os
import socket
import time
import uuid
import psutil
from pathlib import Path
from .config import jsonable
from .telemetry import timed, record_bytes

def io_path(path):
    """Use Windows extended-length paths without changing stored relative IDs."""
    path=Path(path)
    if os.name=='nt':
        absolute=str(path.absolute())
        if len(absolute)>=240 and not absolute.startswith('\\\\?\\'):
            return Path('\\\\?\\UNC\\'+absolute[2:] if absolute.startswith('\\\\') else '\\\\?\\'+absolute)
    return path

def sync_parent(path):
    """Persist directory publication where the platform exposes directory fsync."""
    if os.name=='posix':
        fd=os.open(str(Path(path).parent),os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try:os.fsync(fd)
        finally:os.close(fd)


def atomic_json(path,value,*,shared=False):
    path=io_path(path); path.parent.mkdir(parents=True,exist_ok=True)
    # Identical immutable gate laws can be published by independent trials.
    # Unique temp files avoid concurrent writers sharing a partially written file.
    tmp=io_path(path.with_suffix(path.suffix+('.'+uuid.uuid4().hex if shared else '')+'.tmp'))
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        with timed('checkpoint_json_encode_write'):
            json.dump(jsonable(value),f,sort_keys=True,ensure_ascii=False,allow_nan=False)
            f.write('\n')
            record_bytes('checkpoint_json',f.tell())
        with timed('checkpoint_flush_fsync'):
            f.flush(); os.fsync(f.fileno())
    # Windows antivirus/indexers can briefly retain a handle without delete
    # sharing. Retry the same durable temp file; never fall back to a torn copy.
    with timed('checkpoint_atomic_replace'):
        for attempt in range(9):
            try:
                os.replace(tmp,path);break
            except PermissionError:
                if attempt==8:raise
                time.sleep(min(.2,.01*2**attempt))
        sync_parent(path)

def load_json(path,*,hydrate=True):
    with io_path(path).open(encoding='utf-8') as f:value=json.load(f)
    if hydrate and isinstance(value,dict) and 'checkpoint_storage' in value:
        from .persistence import restore_checkpoint
        return restore_checkpoint(path,value)
    return value


def recover_task_lock(path):
    """Explicit caller attestation for a former remote lock; never evict live local work."""
    path=Path(path)
    if not path.exists():return
    old=load_json(path)
    if (old.get('hostname')==socket.gethostname() and psutil.pid_exists(old['pid'])
            and abs(psutil.Process(old['pid']).create_time()-old['process_started'])<.01):
        raise ValueError('refusing to remove a live same-host task lock')
    path.unlink()

class TaskLock:
    def __init__(self,path):self.path=Path(path)
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.exists():
            try:
                old=load_json(self.path)
                if old['hostname']==socket.gethostname():
                    alive=psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['process_started'])<.01
                    if not alive:self.path.unlink()
                elif (os.environ.get('SLURM_JOB_ID') and old.get('slurm_job_id')==os.environ['SLURM_JOB_ID']
                      and old.get('slurm_array_task_id')==os.environ.get('SLURM_ARRAY_TASK_ID')
                      and int(os.environ.get('SLURM_RESTART_COUNT','0'))>int(old.get('slurm_restart_count',0))):
                    # A later allocation of the same Slurm array task owns a
                    # new execution generation; the former node lease expired.
                    self.path.unlink()
            except (ValueError,KeyError,psutil.Error):pass
        self.fd=os.open(str(self.path),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        self.token={'pid':os.getpid(),'hostname':socket.gethostname(),'process_started':psutil.Process().create_time(),
                    'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                    'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID'),
                    'slurm_restart_count':int(os.environ.get('SLURM_RESTART_COUNT','0'))}
        os.write(self.fd,json.dumps(self.token).encode()); return self
    def __exit__(self,*exc):
        os.close(self.fd); self.path.unlink(missing_ok=True)

class EventLog:
    def __init__(self,path,offset=0,*,buffered=False):
        self.path=io_path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open('a+b')
        if not 0<=offset<=self.path.stat().st_size:
            self.file.close();raise ValueError('event log is shorter than its committed offset')
        self.file.truncate(offset); self.file.seek(offset)
        self.buffered=buffered;self.dirty=False
    def write(self,event):
        with timed('event_json_encode_write'):
            written=self.file.write((json.dumps(jsonable(event),sort_keys=True,allow_nan=False)+'\n').encode())
            record_bytes('event_json',written)
        self.dirty=True
        if not self.buffered:self.sync()
        return self.file.tell()
    def sync(self):
        if not self.dirty:return
        with timed('event_flush_fsync'):
            self.file.flush(); os.fsync(self.file.fileno())
        self.dirty=False
    def close(self): self.file.close()
