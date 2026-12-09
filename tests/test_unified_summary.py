"""Cohort and cluster-weighting checks for the inference-free R2 synthesis."""
import numpy as np
import pandas as pd
from src.unified_summary import prepare, interval


def test_saved_cohorts_remain_separate():
    _, probe, erased, patch, heads, rank = prepare()
    assert len(probe) == 26
    assert erased.n.eq(224).all() and len(erased) == 26
    assert patch.n.eq(448).all() and heads.n_recipients.eq(448).all()
    assert rank[0] == 'L7H4'
    final_subject = erased.query("position == 'subj' and layer == 12").iloc[0]
    assert abs(final_subject.margin_loss) < .005  # distinct PP/RC positions, no downstream block


def test_bootstrap_keeps_cluster_size_weights():
    frame = pd.DataFrame({'subject_lemma':['a','b','b','b'], 'loss':[0.,4.,4.,4.]})
    # Enumerate the 2-cluster draws: aa=0, ab/ba=3, bb=4.
    lo, hi = interval(frame, n_boot=10000, seed=0)
    np.testing.assert_allclose([lo, hi], [0., 4.])
    np.testing.assert_array_equal(interval(frame), interval(frame))
