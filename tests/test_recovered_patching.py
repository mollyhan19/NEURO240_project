"""R4 readout and baseline-stratification checks; no model download."""
import numpy as np
import pandas as pd
import pytest
from src.run_recovered_patching import cluster_summary, close
from src.probing import fit, raw_direction


def test_raw_coordinates_reproduce_recovered_logistic():
    rng=np.random.default_rng(4)
    X=rng.normal(size=(80,8))*np.arange(1,9)+np.arange(8)*4
    y=(X[:,0]+X[:,1]>4).astype(int)
    scaler,clf=fit(X,y,.1);w,b=raw_direction((scaler,clf))
    np.testing.assert_allclose(X@w+b,clf.decision_function(scaler.transform(X)),atol=1e-12)


def test_condition_baseline_and_flip_denominator():
    g=pd.DataFrame(dict(recipient_lemma=['a','b','b'],recipient_id=['a0','b0','b1'],
        baseline_correct=[True,True,False],correct=[0.,1.,0.],margin_loss=[2.,1.,3.],
        adjusted_margin_loss=[1.,.5,2.],control_loss=[1.,.5,1.],flip=[1.,0.,0.],
        edit_l2=[1.,1.,1.],logit_diff=[-1.,1.,-4.],acc_change=[-1.,0.,0.]))
    q=cluster_summary(g)
    assert q['flip_given_correct']==.5
    assert q['accuracy']==1/3 and q['margin_loss']==2.
    assert q['n_clusters']==2
    g['control_loss']=np.nan;g['adjusted_margin_loss']=np.nan
    q=cluster_summary(g)
    assert np.isnan(q['adjusted_margin_loss_lo']) and np.isnan(q['adjusted_margin_loss_hi'])


def test_failed_numerical_gate_is_not_waived():
    checks={}
    with pytest.raises(AssertionError):close(checks,'identity',[0.],[.01],.001)
    assert not checks['identity']['passed']
