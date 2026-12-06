"""Source masks isolate one head/query and distinguish PP self/attractor overlap."""
import torch
from src.source_heads import source_keys,head_allowed


def test_partition_overlap_and_intermediate_roles():
    r=dict(last=7,roles=['bos:0','subject_det:0','subject:0','prep_0:0','prep_1:0','attractor_det:0','attractor:0','attractor:1'])
    assert source_keys(r,'subject')==[2]
    assert source_keys(r,'intermediate')==[3,4]
    assert source_keys(r,'opening_determiner')==[1]
    assert source_keys(r,'attractor')==[6,7]
    assert source_keys(r,'self')==[7]


def test_one_head_last_query_mask_only_and_causal_padding():
    r=dict(last=4,roles=['bos:0','subject_det:0','subject:0','relative_marker:0','relative_verb:0'])
    mask=torch.tensor([[1,1,1,1,1,0]])
    before=head_allowed(mask,[r],'none',4,12);after=head_allowed(mask,[r],'subject',4,12)
    changes=(before^after).nonzero().tolist()
    assert changes==[[0,4,4,2]]
    assert not after[:,:,:,5].any()
    assert not after[0,4,0,1]  # causal future key remains masked
    assert after[0,3,4,2] and after[0,4,4,4]
