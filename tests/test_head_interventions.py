"""Coordinate, indexing, scope and training-only selection checks."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from src.head_interventions import HeadEdit,replace_chunks
from src.run_head_validation import random_heads,selection


def model_fixture():
    blocks=[SimpleNamespace(attention=SimpleNamespace(dense=torch.nn.Linear(4,4))) for _ in range(7)]
    return SimpleNamespace(gpt_neox=SimpleNamespace(layers=blocks),config=SimpleNamespace(num_attention_heads=2))


def test_last_token_chunk_only_and_raw_output_projection():
    torch.manual_seed(0);m=model_fixture();x=torch.randn(2,4,4);last=torch.tensor([3,1]);heads=[1]
    cache=np.ones((2,7,2,2),np.float32)*2;mean=np.zeros((7,2,2),np.float32)
    dense=m.gpt_neox.layers[6].attention.dense;before=dense(x)
    with HeadEdit(m,[(7,1)],cache,mean,'patch') as edit:
        edit.set_batch(torch.zeros(2,4,dtype=torch.long),torch.tensor([[1,1,1,1],[1,1,0,0]]),[0,1])
        after=dense(x)
        # Head 1 occupies pre-W_O dimensions 2:4, not head 0 or block index 7.
        expected=x.clone();expected[torch.arange(2),last,2:4]=2
        torch.testing.assert_close(after,torch.nn.functional.linear(expected,dense.weight,dense.bias))
        diff=after-before;allowed=torch.zeros(2,4,dtype=torch.bool);allowed[torch.arange(2),last]=True
        assert torch.equal(diff[~allowed],torch.zeros_like(diff[~allowed]))
        torch.testing.assert_close(torch.tensor(edit.magnitude()),diff[torch.arange(2),last].norm(dim=-1))
        assert not m.gpt_neox.layers[5].attention.dense._forward_pre_hooks
    assert not dense._forward_pre_hooks


def test_hook_cleanup_on_exception():
    m=model_fixture()
    with pytest.raises(RuntimeError):
        with HeadEdit(m,[(7,1)],None,None,'identity'):raise RuntimeError('stop')
    assert not m.gpt_neox.layers[6].attention.dense._forward_pre_hooks


def test_random_controls_keep_layers_and_exclusions():
    heads=[(7,4),(12,7),(12,11)]
    a=random_heads(heads,2,set(heads));assert a==random_heads(heads,2,set(heads))
    assert sorted(L for L,h in a)==[7,12,12] and len(set(a))==3 and not set(a)&set(heads)


def test_selection_does_not_depend_on_test_ranking():
    s=pd.DataFrame(dict(head=['L7H4','L2H1'],layer=[7,2],head_index=[4,1],gap_ref_train=[2.,1.],gap_ref=[-9.,100.],rank=[2,1]))
    a,_=selection(s);s['rank']=[1,2];s['gap_ref']=[100.,-100.];b,_=selection(s)
    assert a['head'].tolist()==b['head'].tolist()==['L7H4','L2H1']
