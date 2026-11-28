"""Strict counterfactual pairing, donor controls and per-batch patch alignment."""
import re
import numpy as np
import pandas as pd
import pytest
import torch

from src.patching import ActivationPatch,build_pairs,strict_difference
from src.interventions import intervene
from tests.test_interventions import Toy


class WordTokenizer:
    bos_token_id=0
    def __init__(self):self.vocab={}
    def __call__(self,text,**kwargs):return {'offset_mapping':[(m.start(),m.end()) for m in re.finditer(r'\S+',text)]}
    def encode(self,text,**kwargs):
        return [self.vocab.setdefault(word,len(self.vocab)+1) for word in text.split()]


def source():
    rows=[]
    for lemma,plural in [('dog','dogs'),('cat','cats'),('teacher','teachers'),('doctor','doctors')]:
        for number,word in enumerate([lemma,plural]):
            rows.append(dict(item_id=len(rows),source='template',split='test',condition='pp',
                prefix=f'The {word} near the rivers',subject_lemma=lemma,subject_number=number,
                subj_char_start=4,subj_char_end=4+len(word),attractor_number=1,
                good_word='is' if number==0 else 'are',bad_word='are' if number==0 else 'is'))
    return pd.DataFrame(rows)


def test_strict_bidirectional_and_same_number_pairs():
    tok=WordTokenizer();pairs,cases,pool,excluded=build_pairs(tok,source())
    assert len(pairs)==4 and cases.recipient_id.nunique()==8 and len(cases)==32 and excluded.empty
    assert cases.case_id.is_unique and pool.prefix.is_unique
    opposite=cases[cases.donor_type=='opposite_number'];same=cases[cases.donor_type=='same_number']
    assert len(opposite)==8 and opposite.groupby('recipient_number').size().tolist()==[4,4]
    assert (opposite.recipient_lemma==opposite.donor_lemma).all()
    assert (opposite.recipient_number!=opposite.donor_number).all()
    assert (same.recipient_number==same.donor_number).all()
    assert (same.recipient_lemma!=same.donor_lemma).all()
    assert (same.groupby('recipient_id').donor_lemma.nunique()==3).all()
    for r in cases.itertuples():
        assert r.recipient_prefix.split()[2:]==r.donor_prefix.split()[2:]
        assert strict_difference(tok,r.recipient_prefix,r.donor_prefix)


def test_patch_duplicate_recipients_reordering_and_cache_immutability():
    model=Toy();seqs=[[1,2],[3,4],[5,6],[7,8]]
    vectors=np.arange(16,dtype=np.float32).reshape(4,4);original=vectors.copy()
    patch=ActivationPatch(vectors,seqs,[1]*4)
    ids=torch.tensor([[1,2],[1,2]]);mask=torch.ones_like(ids)
    base=model(input_ids=ids,attention_mask=mask)
    patch.set_batch([0,0],[2,3])
    with intervene(model,2,patch,positions=patch.positions) as stats:
        result=model(input_ids=ids,attention_mask=mask)
    torch.testing.assert_close(result[:,0],base[:,0])
    torch.testing.assert_close(result[:,1],torch.from_numpy(vectors[[2,3]]))
    patch.set_batch([0,0],[3,2])
    with intervene(model,2,patch,positions=patch.positions):
        swapped=model(input_ids=ids,attention_mask=mask)
    torch.testing.assert_close(result[:,1],swapped.flip(0)[:,1])
    np.testing.assert_array_equal(vectors,original)
    assert stats['n_edited_tokens']==[1,1]
    torch.testing.assert_close(model(input_ids=ids,attention_mask=mask),base)


def test_patch_alignment_failure_removes_hooks():
    model=Toy();patch=ActivationPatch(np.zeros((2,4),np.float32),[[1,2],[3,4]],[1,1])
    patch.set_batch([1],[0])
    with pytest.raises(ValueError,match='Recipient token order'):
        with intervene(model,1,patch,positions=patch.positions):
            model(input_ids=torch.tensor([[1,2]]),attention_mask=torch.tensor([[1,1]]))
    assert not model._forward_pre_hooks and not model.blocks[0]._forward_hooks
