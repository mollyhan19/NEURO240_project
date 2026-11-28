"""Algebraic component, norm-control and recovery attention tests without downloads."""
import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
from src.mechanisms import DirectionalPatch,recovery_mask,paired_interaction,cluster_interval
from src.run_followups import AttentionKnockout
from src.interventions import intervene
import pandas as pd


def test_directional_patch_coordinate_and_complement():
    rng=np.random.default_rng(4);vectors=rng.normal(size=(3,8)).astype(np.float32)
    original=vectors.copy()
    h=torch.from_numpy(rng.normal(size=(2,8)).astype(np.float32));u=rng.normal(size=8)
    seqs=[[1,2],[3,4],[5,6]];ids=torch.tensor([[1,2],[3,4]]);mask=torch.ones_like(ids)
    out={}
    for method in ['probe','complement']:
        p=DirectionalPatch(vectors,seqs,[1]*3,u,method);p.set_batch([0,1],[1,2]);p.positions(ids,mask);out[method]=p(h)
    donor=torch.from_numpy(vectors[[1,2]]);unit=torch.from_numpy((u/np.linalg.norm(u)).astype(np.float32))
    torch.testing.assert_close(out['probe']@unit,donor@unit,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(out['complement']@unit,h@unit,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(out['probe']+out['complement']-h,donor,atol=1e-6,rtol=1e-6)
    np.testing.assert_array_equal(vectors,original)
    p=DirectionalPatch(vectors,seqs,[1]*3,u,'random',random=rng.normal(size=8))
    p.set_batch([0,1],[1,2]);p.positions(ids,mask)
    torch.testing.assert_close((p(h)-h).norm(dim=1),(out['probe']-h).norm(dim=1))
    with pytest.raises(ValueError):DirectionalPatch(vectors,seqs,[1]*3,np.zeros(8))


def test_recovery_mask_roles_self_and_padding():
    spans=[dict(subj=[2,3],det=[1],last=6),dict(subj=[2],det=[1],last=2)]
    subj=recovery_mask('subject')(spans,8)
    assert subj.sum()==2 and subj[0,6,2] and subj[0,6,3]
    assert not subj[1].any() and not subj[:,:,:1].any()
    allprior=recovery_mask('all_prior')(spans,8)
    assert allprior.sum()==8 and allprior[0,6,:6].all()
    assert not allprior.diagonal(dim1=1,dim2=2).any() and not allprior[:,:,7].any()
    assert recovery_mask('determiner')(spans,8).sum()==2


def test_attention_knockout_zero_weights_timing_and_cleanup():
    torch.manual_seed(0)
    cfg=GPTNeoXConfig(vocab_size=20,hidden_size=16,num_hidden_layers=2,num_attention_heads=2,
        intermediate_size=24,max_position_embeddings=32,rotary_pct=.5,attention_dropout=0.,hidden_dropout=0.)
    model=GPTNeoXForCausalLM(cfg).eval();model.set_attn_implementation('eager')
    ids=torch.tensor([[1,2,3,4],[1,2,3,0]]);mask=torch.tensor([[1,1,1,1],[1,1,1,0]])
    spans=[dict(subj=[1],det=[0],last=3),dict(subj=[1],det=[0],last=2)]
    with torch.no_grad():base=model(input_ids=ids,attention_mask=mask).logits
    record={}
    with AttentionKnockout(model,layers=[2],blocked=recovery_mask('all_prior'),record=record) as ko:
        ko.set_batch(spans,4,'cpu')
        with intervene(model,1,lambda h:h):
            result=model(input_ids=ids,attention_mask=mask).logits
    for j,sp in enumerate(spans):
        assert (record[2][0][j,:,sp['last'],:sp['last']]==0).all()
        torch.testing.assert_close(record[2][0][j,:,sp['last'],sp['last']],torch.ones(2))
    assert not model._forward_pre_hooks
    assert all(not b.attention._forward_pre_hooks and not b.attention._forward_hooks and not b._forward_hooks for b in model.gpt_neox.layers)
    torch.testing.assert_close(model(input_ids=ids,attention_mask=mask).logits,base)
    record0={}
    with AttentionKnockout(model,record=record0) as ko:
        ko.set_batch(spans,4,'cpu');model(input_ids=ids,attention_mask=mask)
    torch.testing.assert_close(record[1][0],record0[1][0])  # no upstream masking
    with pytest.raises(RuntimeError):
        with AttentionKnockout(model,layers=[2],blocked=recovery_mask('subject')) as ko:
            raise RuntimeError('failure')
    assert not model._forward_pre_hooks and not model.gpt_neox.layers[1].attention._forward_pre_hooks


def test_paired_interaction_and_cluster_reproducibility():
    np.testing.assert_allclose(paired_interaction([4,4],[3,3],[2,2],[1,0]),[0,1])
    df=pd.DataFrame(dict(subject_lemma=['a','a','b','b'],contrast=[0.,2.,2.,4.]))
    assert cluster_interval(df,'contrast')==cluster_interval(df,'contrast')
    assert cluster_interval(df,'contrast')['ci_low']<=2<=cluster_interval(df,'contrast')['ci_high']
