"""Small CPU tests; no downloaded model or activation cache required."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.erasure import fit_direction_ablation, fit_leace
from src.interventions import AffineEdit, align_templates, fit_edit, intervene


class Block(nn.Module):
    def forward(self, h):
        return (h + 1, 'preserved')


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(20, 4)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.gpt_neox = SimpleNamespace(layers=self.blocks)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask):
        h = self.embedding(input_ids)
        for block in self.blocks:
            h, marker = block(h)
            assert marker == 'preserved'
        return h


@pytest.mark.parametrize('layer', [0, 1, 2])
def test_last_only_and_cleanup(layer):
    torch.manual_seed(0)
    model = Toy()
    ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    base = model(input_ids=ids, attention_mask=mask)
    with intervene(model, layer, lambda h: h + 5) as stats:
        result = model(input_ids=ids, attention_mask=mask)
    expected = base.clone(); expected[0, 1] += 5; expected[1, 2] += 5
    torch.testing.assert_close(result, expected)
    assert stats['edit_l2'] == [10., 10.]
    torch.testing.assert_close(model(input_ids=ids, attention_mask=mask), base)
    assert not model._forward_pre_hooks
    assert not model.embedding._forward_hooks
    assert all(not b._forward_hooks for b in model.blocks)


def test_exception_cleanup_and_padding():
    model = Toy()
    with pytest.raises(ValueError, match='right padding'):
        with intervene(model, 1, lambda h: h):
            model(input_ids=torch.tensor([[0, 1]]), attention_mask=torch.tensor([[0, 1]]))
    assert not model._forward_pre_hooks and not model.blocks[0]._forward_hooks
    with pytest.raises(ValueError, match='Nonfinite'):
        with intervene(model, 1, lambda h: h * float('nan')):
            model(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[1]]))
    assert not model._forward_pre_hooks and not model.blocks[0]._forward_hooks


@pytest.mark.parametrize('method', ['leace', 'probe_dir', 'random_dir'])
def test_cached_math_and_reproducibility(method):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8)).astype(np.float32)
    y = np.arange(60) % 2; u = rng.normal(size=8)
    edit = fit_edit(X[:40], y[:40], method, u, 2)
    other = fit_edit(X[:40], y[:40], method, u, 2)
    if method == 'leace':
        reference = fit_leace(X[:40], y[:40])
    else:
        direction = u if method == 'probe_dir' else np.random.default_rng(2).standard_normal(8)
        reference = fit_direction_ablation(X[:40], direction)
    np.testing.assert_allclose(edit.numpy(X), reference(X), atol=1e-6)
    np.testing.assert_array_equal(edit.numpy(X), other.numpy(X))


def test_alignment():
    df = pd.DataFrame({'item_id': [2, 1], 'source': ['template'] * 2, 'subject_number': [0, 1]})
    assert align_templates(df, [1, 2]).subject_number.tolist() == [1, 0]
    for ids in [[1, 1], [1], [1, 3]]:
        with pytest.raises(ValueError):
            align_templates(df, ids)


def test_saved_eraser(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 8)).astype(np.float32)
    edit = fit_edit(X[:20], np.arange(20) % 2, 'leace')
    edit.save(tmp_path / 'eraser.npz')
    np.testing.assert_array_equal(edit.numpy(X), AffineEdit.load(tmp_path / 'eraser.npz').numpy(X))


def test_paired_cluster_bootstrap():
    from src.run_interventions import bootstrap
    g = pd.DataFrame(dict(item_id=[1, 2, 3, 4], subject_lemma=['a', 'a', 'b', 'b'],
                          baseline_logit_diff=[2.] * 4, logit_diff=[1.] * 4,
                          baseline_correct=[True] * 4, correct=[True] * 4))
    assert bootstrap(g)['effect_ci_low'] == .5
    assert bootstrap(g)['effect_ci_high'] == .5
    assert bootstrap(g)['acc_change_ci_low'] == 0
