"""Grouped restart transactions and append-only, checksum-verified history.

History and event bytes become durable before the small checkpoint publishes
their offsets. Recovery reads only those prefixes, then truncates any later
bytes under the task lock. Ordinary results retain their original full schema.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import time
from .config import canonical,jsonable
from .storage import EventLog,atomic_json,io_path,load_json
from .telemetry import timed,record_bytes

ZERO='0'*64
BANDIT_FIELDS={'diagnostics':'append','ledger.segments':'tail'}
MICRO_FIELDS={'votes':'append','values':'append',**{key:'constant' for key in
    ('probabilities','reference_kernel','decoded_values','circuit','distance_from_noiseless_kernel')}}
ALLOWED={**BANDIT_FIELDS,**MICRO_FIELDS}


def _get(state,path):
    value=state
    for key in path.split('.'):
        if not isinstance(value,dict) or key not in value:return None
        value=value[key]
    return value


def _set(state,path,value):
    keys=path.split('.');target=state
    for key in keys[:-1]:target=target[key]
    target[keys[-1]]=value


def _history_name(checkpoint):return Path(checkpoint).stem+'.history.jsonl'


def _read_history(checkpoint,reference):
    if reference['name']!=_history_name(checkpoint):raise ValueError('invalid checkpoint history reference')
    fields=reference['fields']
    if any(ALLOWED.get(path)!=spec['mode'] or type(spec['count']) is not int or spec['count']<0
           for path,spec in fields.items()):raise ValueError('invalid checkpoint history fields')
    offset=reference['offset'];path=io_path(Path(checkpoint).parent/reference['name'])
    if type(offset) is not int or not 0<=offset<=path.stat().st_size:
        raise ValueError('checkpoint history is shorter than its committed offset')
    with path.open('rb') as stream:raw=stream.read(offset)
    if raw and not raw.endswith(b'\n'):raise ValueError('incomplete committed history record')
    values={key:[] for key in fields};previous=ZERO
    for line in raw.splitlines():
        row=json.loads(line);checksum=row.pop('sha256');field=row['field']
        if (field not in fields or row['previous']!=previous or row['index']!=len(values[field])
                or hashlib.sha256(canonical(row).encode()).hexdigest()!=checksum):
            raise ValueError('checkpoint history checksum/index mismatch')
        values[field].append(row['value']);previous=checksum
    if previous!=reference['sha256'] or any(len(values[p])!=spec['count'] for p,spec in fields.items()):
        raise ValueError('checkpoint history committed prefix mismatch')
    return values


def restore_checkpoint(path,packed):
    state=dict(packed);storage=state.pop('checkpoint_storage')
    if storage['version']!=1:raise ValueError('unsupported checkpoint storage version')
    values=_read_history(path,storage['history'])
    for field,spec in storage['history']['fields'].items():
        prefix=values[field]
        if spec['mode']=='constant':
            if len(prefix)!=1:raise ValueError('invalid immutable history field')
            _set(state,field,prefix[0])
        else:
            inline=_get(state,field)
            if not isinstance(inline,list) or (spec['mode']=='append' and inline) or len(inline)>1:
                raise ValueError('invalid checkpoint history tail')
            _set(state,field,prefix+inline)
    return state


class CheckpointStore:
    def __init__(self,checkpoint,event_path,resources,*,resume=False,event_offset=0,fields=None):
        self.checkpoint=Path(checkpoint);self.fields=fields or BANDIT_FIELDS
        self.interval=float(resources.get('checkpoint_interval_seconds',10))
        self.policy=resources.get('checkpoint_policy','periodic')
        if not math.isfinite(self.interval) or self.interval<=0 or self.policy not in ('periodic','per-batch'):
            raise ValueError('invalid checkpoint durability policy')
        raw=load_json(checkpoint,hydrate=False) if resume and io_path(checkpoint).exists() else {}
        storage=raw.get('checkpoint_storage');self.counts={};self.constants={};self.checksum=ZERO;offset=0
        if storage:
            values=_read_history(checkpoint,storage['history']);ref=storage['history']
            if any(self.fields.get(p)!=s['mode'] for p,s in ref['fields'].items()):
                raise ValueError('checkpoint history schema differs')
            self.counts={p:s['count'] for p,s in ref['fields'].items()}
            self.constants={p:canonical(v[0]) for p,v in values.items() if self.fields[p]=='constant'}
            self.checksum=ref['sha256'];offset=ref['offset']
        path=io_path(self.checkpoint.parent/_history_name(checkpoint));path.parent.mkdir(parents=True,exist_ok=True)
        self.history=path.open('a+b');self.history.truncate(offset);self.history.seek(offset)
        try:self.events=EventLog(event_path,event_offset,buffered=True)
        except BaseException:
            self.history.close();raise
        self.last=time.monotonic();self.dirty=False

    def due(self,force=False):
        return force or self.policy=='per-batch' or time.monotonic()-self.last>=self.interval

    def _append(self,path,index,value):
        row=jsonable({'field':path,'index':index,'previous':self.checksum,'value':value})
        checksum=hashlib.sha256(canonical(row).encode()).hexdigest();row['sha256']=checksum
        with timed('history_json_encode_write'):
            raw=(canonical(row)+'\n').encode();self.history.write(raw);record_bytes('history_json',len(raw))
        self.checksum=checksum;self.counts[path]=index+1;self.dirty=True

    def publish(self,state):
        # Copy containers only; immutable old entries are never serialized again.
        packed=dict(state)
        if 'ledger' in state:packed['ledger']=dict(state['ledger'])
        for path,mode in self.fields.items():
            value=_get(state,path)
            if value is None:continue
            count=self.counts.get(path,0)
            if mode=='constant':
                identity=canonical(value)
                if count:
                    if self.constants[path]!=identity:raise ValueError('immutable history field changed')
                else:self._append(path,0,value);self.constants[path]=identity
                _set(packed,path,None)
            else:
                limit=len(value)-(1 if mode=='tail' and value else 0)
                if count>limit:raise ValueError('checkpoint append history moved backwards')
                for index in range(count,limit):self._append(path,index,value[index])
                _set(packed,path,value[limit:])
        reference={'name':_history_name(self.checkpoint),'offset':self.history.tell(),
                   'sha256':self.checksum,'fields':{p:{'mode':self.fields[p],'count':n} for p,n in self.counts.items()}}
        packed['checkpoint_storage']={'version':1,'history':reference}
        if self.dirty:
            with timed('history_flush_fsync'):
                self.history.flush();os.fsync(self.history.fileno())
            self.dirty=False
        self.events.sync()
        atomic_json(self.checkpoint,packed)
        self.last=time.monotonic()
        return True  # acknowledgement used before retiring immutable gate arrays

    def close(self):
        try:self.events.close()
        finally:self.history.close()
