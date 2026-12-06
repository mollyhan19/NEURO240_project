import numpy as np
import pandas as pd
import pytest
from src.residual_diagnostics import align_labels, moments


def test_alignment_reorders_and_rejects_missing_or_duplicate_ids():
    data = pd.DataFrame({'item_id':[2,1], 'label':['b','a']})
    assert align_labels(data, [1,2]).label.tolist() == ['a','b']
    for ids in [[1], [1,1]]:
        with pytest.raises(ValueError):
            align_labels(data, ids)


def test_equal_means_do_not_imply_equal_variance_or_norm():
    x = np.array([[-1.,0], [1.,0], [-2.,0], [2.,0]])
    stats, _, _ = moments(x, [0,0,1,1])
    assert stats['mean_gap_l2'] == 0
    assert stats['relative_variance_difference'] > 0
    assert stats['relative_norm_difference'] > 0
    shifted, _, _ = moments(x + [10,3], [0,0,1,1])
    assert shifted['relative_variance_difference'] == pytest.approx(stats['relative_variance_difference'])
    with pytest.raises(ValueError):
        moments(x * np.nan, [0,0,1,1])
