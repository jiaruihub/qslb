"""Independent current statistical-scale numerical-allocation checks."""
import json
from fractions import Fraction

import numpy as np
import pytest

from Experiments.banditbench.config import base_config, public_view, validate
from Experiments.banditbench.classical import lasso, design, _contexts


@pytest.mark.parametrize('geometry',['cube','ball'])
def test_estc_statistical_accuracy_and_horizon_independence(geometry,record_property):
    c=base_config(geometry,8,2,10**16,'estc')
    public=public_view(c);rows=design(8,geometry)
    counts=10**10
    theta=[Fraction(1,2),Fraction(1,4)]+[Fraction(0)]*6
    means=[sum(Fraction(int(a))*b for a,b in zip(row,theta)) for row in rows]
    hist={'n':counts*len(rows),'K':[counts]*len(rows),'J':[0]*len(rows),
          'D':[int(counts*(Fraction(1,2)+mu/4)) for mu in means]}
    out,cert=lasso(hist,rows,public)
    altered={**public,'T':public['T']*10**20}
    other,other_cert=lasso(hist,rows,altered)
    assert other==out and other_cert['bits']==cert['bits']
    assert [i for i,x in enumerate(out) if Fraction(x)]==[0,1]
    _,ctx=_contexts(424)
    def upper(record):
        sign,mantissa,exponent=record['dyadic_upper']
        return (-1 if sign else 1)*ctx.mpf(mantissa)*ctx.power(2,exponent)
    # Equal row counts make the empirical Gram exactly I (cube) or I/d
    # (ball), so an independent closed-form Lasso solution is available.
    lam=8*ctx.sqrt(ctx.log(8)/hist['n'])
    inverse_gram=8 if geometry=='ball' else 1
    expected=[max(ctx.mpf(str(value))-inverse_gram*lam/2,0) for value in theta]
    distance=ctx.sqrt(sum((ctx.mpf(value)-reference)**2 for value,reference in zip(out,expected)))
    assert distance<=upper(cert['parameter_error_bound'])+ctx.mpf('1e-100')
    if geometry=='cube':assert upper(cert['subgradient_norm_upper'])<=ctx.mpf('0.001')*lam
    record_property('numerical_certificate',json.dumps(cert,sort_keys=True))


def test_estc_configuration_requires_current_numerical_allocation():
    c=base_config(method='estc')
    assert c['algorithm']['lasso_numerical_mode']=='statistical-scale'
    c['algorithm']['lasso_numerical_mode']='unsupported'
    with pytest.raises(ValueError,match='numerical mode'):validate(c)


def test_inactive_python_is_not_a_current_source_input(tmp_path,monkeypatch):
    import Experiments.banditbench.config as config
    (tmp_path/'Experiments').mkdir()
    (tmp_path/'Experiments/requirements.lock.txt').write_text('locked')
    (tmp_path/'Experiments/PROTOCOL.md').write_text('protocol')
    monkeypatch.setattr(config,'ROOT',tmp_path)
    before=config.provenance()['source_sha256']
    output=tmp_path/'Experiments/results/generated';output.mkdir(parents=True)
    (output/'generated.py').write_text('generated = True')
    unselected=tmp_path/'Experiments/verification/unselected';unselected.mkdir(parents=True)
    (unselected/'test_snapshot.py').write_text('snapshot = True')
    assert config.provenance()['source_sha256']==before
    (tmp_path/'Experiments/current.py').write_text('current = True')
    assert config.provenance()['source_sha256']!=before
