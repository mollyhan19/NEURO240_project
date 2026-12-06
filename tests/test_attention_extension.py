"""Scope checks for the query × layer factorial attention experiment."""
import pytest
from src.run_attention_extension import layer_set
from src.run_followups import block_pairs


def test_cumulative_endpoints_and_single_layer():
    assert layer_set('last_from',1)==list(range(1,13))
    assert layer_set('last_from',12)==layer_set('last_single',12)==[12]
    assert layer_set('after_single',7)==[7]
    with pytest.raises(ValueError):layer_set('last_from',0)


def test_query_scope_subject_subtokens_and_no_padding_or_self_cut():
    spans=[dict(subj=[2,3],det=[1],last=7),dict(subj=[2],det=[1],last=2)]
    last=block_pairs('last','subj')(spans,10)
    after=block_pairs('after','subj')(spans,10)
    assert set(map(tuple,last[0].nonzero().tolist()))=={(7,2),(7,3)}
    assert set(map(tuple,after[0].nonzero().tolist()))=={(q,k) for q in range(4,8) for k in [2,3]}
    assert not last[1].any() and not after[1].any()
    assert not after[:,8:,:].any() and not after[:,:,8:].any()
    assert (last & ~after).sum()==0
