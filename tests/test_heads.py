"""Helpers used by the H2/H3 head analysis (src/run_heads.py)."""
import numpy as np

from src.run_heads import SOURCES, gap, role_masks


def test_role_masks_pool_prepositions_and_cover_tokens():
    rec = dict(roles=['bos:0', 'subject_det:0', 'subject:0', 'prep_0:0', 'prep_1:0', 'attractor_det:0',
                      'attractor:0', 'attractor:1'])
    masks = role_masks([rec], 9, SOURCES[:-1])
    assert masks['prep'][0].tolist()[:8] == [0, 0, 0, 1, 1, 0, 0, 0]
    assert masks['attractor'][0, 6:8].all()
    covered = np.sum([m for m in masks.values()], axis=0)[0]
    assert covered[:8].tolist() == [1] * 8 and covered[8] == 0      # padding slot uncovered


def test_gap_is_plural_minus_singular():
    P = np.array([[1.0], [3.0], [10.0], [14.0]])
    assert gap(P, np.array([0, 0, 1, 1]))[0] == 10.0
