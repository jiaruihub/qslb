"""Durable intermediate gate states; no observations or RNG are regenerated."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
import numpy as np
from .storage import io_path,sync_parent


def file_sha256(path):
    h=hashlib.sha256()
    with io_path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


class EvolutionStore:
    def __init__(self,circuit,resources):
        self.resources=resources;self.state=resources.setdefault('evolution_state',{})
        self.directory=resources.get('evolution_dir');self.last=time.monotonic()
        self.seconds=resources.get('evolution_checkpoint_seconds',60)
        self.every=resources.get('checkpoint_every_gates')
        self.identity=None
        if self.directory:
            h=hashlib.sha256()
            for piece in json.JSONEncoder(sort_keys=True,separators=(',',':'),allow_nan=False).iterencode(circuit):
                h.update(piece.encode())
            self.identity=h.hexdigest()
            if self.state.get('circuit_identity',self.identity)!=self.identity:
                raise ValueError('evolution_circuit_identity_mismatch')

    def load(self,shape):
        ref=self.state.get('array')
        if not ref:return None
        if not self.directory:raise ValueError('missing evolution directory')
        name=ref['name']
        if Path(name).name!=name or not name.startswith('state-'):raise ValueError('invalid evolution reference')
        path=io_path(Path(self.directory)/name)
        if file_sha256(path)!=ref['sha256']:raise ValueError('evolution_state_checksum_mismatch')
        with path.open('rb') as stream:array=np.load(stream,allow_pickle=False)
        if array.shape!=shape or array.dtype!=np.dtype('complex128'):raise ValueError('evolution_state_shape_mismatch')
        return array

    def due(self,index):
        return self.directory and ((self.every and index and index%self.every==0) or
            (self.seconds is not None and time.monotonic()-self.last>=self.seconds))

    def save(self,array,index,counters,verifier=None):
        if not self.directory:return
        directory=io_path(self.directory);directory.mkdir(parents=True,exist_ok=True)
        path=io_path(directory/('state-'+uuid.uuid4().hex+'.npy'))
        temporary=io_path(path.with_suffix('.tmp'))
        with temporary.open('wb') as stream:
            np.save(stream,array,allow_pickle=False);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
        sync_parent(path)
        previous=self.state.get('array')
        self.state.update(circuit_identity=self.identity,next_gate_index=index,counters=counters,
                          array={'name':path.name,'sha256':file_sha256(path)})
        if verifier is not None:
            self.state['roundoff']={'rounded_gates':verifier.rounded_gates,
                'maximum_coefficient_error':str(verifier.maximum_coefficient_error)}
        callback=self.resources.get('on_evolution_checkpoint')
        acknowledged=callback(self.state) if callback is not None else False
        # Only remove a superseded cache created by this same execution path,
        # after the owning JSON checkpoint acknowledges the new reference.
        if previous and acknowledged is True:
            old=directory/previous['name']
            if old.parent==directory and old.name.startswith('state-'):io_path(old).unlink(missing_ok=True)
        self.last=time.monotonic()


def retire_evolution(resources,state):
    """After durable law publication, its intermediate array is redundant."""
    evolution=state.pop('evolution',None)
    callback=resources.get('on_law_ready')
    acknowledged=callback() if callback is not None else False
    if evolution and acknowledged is True and resources.get('evolution_dir'):
        name=evolution.get('array',{}).get('name','')
        if name.startswith('state-') and Path(name).name==name:
            io_path(Path(resources['evolution_dir'])/name).unlink(missing_ok=True)
