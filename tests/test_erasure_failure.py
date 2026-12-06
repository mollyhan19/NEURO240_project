"""Integrity and cluster-bootstrap checks for saved-score failure analysis."""
import numpy as np
import pandas as pd
import pytest
from src.erasure_failure import validate, summarize


def fixture_scores():
    t=pd.DataFrame(dict(item_id=[1,2],split=['test']*2,condition=['pp','rc'],
        subject_lemma=['dog','cat'],subject_number=[0,1],attractor_number=[0,0],congruent=[True,False]))
    rows=[]
    for pos in ['subj','last']:
        for L in range(13):
            for r in t.to_dict('records'):
                rows.append(dict(**r,position=pos,layer=L,erasure='leace',logit_diff=.5 if r['congruent'] else -.5,
                                 correct=r['congruent'],baseline_logit_diff=2.,baseline_correct=True))
    return pd.DataFrame(rows),t


def test_rejects_missing_duplicate_and_unmatched_rows():
    d,t=fixture_scores();validate(d,t)
    with pytest.raises(AssertionError,match='Incomplete'):validate(d.iloc[1:],t)
    with pytest.raises(AssertionError,match='Duplicate'):validate(pd.concat([d,d.iloc[:1]]),t)
    broken=d.copy();broken.loc[0,'baseline_logit_diff']=3
    with pytest.raises(AssertionError,match='Unmatched'):validate(broken,t)
    broken=d.copy();broken.loc[0,'congruent']=False
    with pytest.raises(AssertionError,match='Metadata'):validate(broken,t)


def test_cluster_summary_is_reproducible_and_keeps_margin_sign():
    d,t=fixture_scores();d=validate(d,t)
    a=summarize(d,n_boot=30,seed=4);b=summarize(d,n_boot=30,seed=4)
    pd.testing.assert_frame_equal(a,b)
    assert (a.loc[a.congruent,'mean_margin']==.5).all()
    assert (a.loc[~a.congruent,'mean_margin']==-.5).all()
    assert np.allclose(a.margin_change,a.mean_margin-a.baseline_margin)
