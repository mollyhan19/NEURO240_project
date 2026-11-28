"""Role alignment and factorial checks; no checkpoint or forward inference needed."""
import re
import pandas as pd
import numpy as np
import pytest
import torch

from src.factorial import interactions,summarize
from src.token_roles import align_tokens,coverage
from src.interventions import intervene_many
from tests.test_interventions import Toy


class Tokenizer:
    bos_token_id=0
    def __call__(self,text,**kwargs):
        offsets=[]
        for w in re.finditer(r'\S+',text):
            if w.group()=='geese': offsets += [(w.start(),w.start()+2),(w.start()+2,w.end())]
            else:offsets.append((w.start(),w.end()))
        return {'offset_mapping':offsets}
    def encode(self,text,**kwargs):return list(range(1,len(self(text)['offset_mapping'])+1))


def test_role_alignment_and_single_class_coverage():
    df=pd.DataFrame([dict(item_id=0,prefix='The dog next to the rivers',condition='pp',split='train',subject_number=0,subj_char_start=4,subj_char_end=7),
                     dict(item_id=1,prefix='The geese that the boys like',condition='rc',split='test',subject_number=1,subj_char_start=4,subj_char_end=9)])
    records=align_tokens(Tokenizer(),df)
    assert records[0]['roles']==['bos:0','subject_det:0','subject:0','prep_0:0','prep_1:0','attractor_det:0','attractor:0']
    assert records[1]['roles'][2:4]==['subject:0','subject:1']
    tokens,counts=coverage(records)
    assert len(tokens)==15 and not counts.train_supported.any()
    assert (counts[counts.condition=='rc'].train_0==0).all()


def test_factorial_sign_pairing_and_bootstrap():
    rows=[]
    for i in range(4):
        for pos,margin in [('subj',7.),('last',8.),('subj+last',3.)]:
            rows.append(dict(layer=1,item_id=i,subject_lemma=str(i),condition='pp' if i<2 else 'rc',position=pos,erasure='leace',logit_diff=margin,baseline_logit_diff=10.))
    d=pd.DataFrame(rows).sample(frac=1,random_state=0)
    values=interactions(d);np.testing.assert_array_equal(values.interaction,2.)
    s=summarize(values,n_boot=50)
    assert (s.ci_low==2.).all() and (s.ci_high==2.).all()
    d.loc[d.position=='subj+last','logit_diff']=5.
    assert (interactions(d).interaction==0.).all()
    with pytest.raises(ValueError,match='Duplicate'):interactions(pd.concat([d,d.iloc[:1]]))
    d.loc[d.index[0],'baseline_logit_diff']=11.
    with pytest.raises(ValueError,match='baseline'):interactions(d)


def test_all_real_tokens_edited_once():
    model=Toy();ids=torch.tensor([[1,2,3],[4,5,6]]);mask=torch.ones_like(ids)
    base=model(input_ids=ids,attention_mask=mask)
    maps={str(j):lambda h,j=j:h+j+1 for j in range(3)}
    select=lambda ids,mask:{str(j):torch.full((len(mask),),j) for j in range(3)}
    with intervene_many(model,1,maps,select) as stats:
        result=model(input_ids=ids,attention_mask=mask)
    torch.testing.assert_close(result,base+torch.tensor([1.,2.,3.])[None,:,None])
    assert stats['n_edited_tokens']==[3,3]
    torch.testing.assert_close(model(input_ids=ids,attention_mask=mask),base)


def test_linear_selection_does_not_use_test_labels():
    from src.run_all_tokens import linear_probe
    rng=np.random.default_rng(0)
    X=rng.standard_normal((60,4)).astype(np.float32)
    labels=np.arange(60)%2
    df=pd.DataFrame({'subject_number':labels,'split':['train']*30+['val']*14+['test']*16})
    a=linear_probe(X,df)
    changed=df.copy();changed.loc[changed.split=='test','subject_number']=1-changed.loc[changed.split=='test','subject_number']
    b=linear_probe(X,changed)
    assert a['C']==b['C'] and a['val_selected_threshold']==b['val_selected_threshold']
    assert a['coef_norm']==b['coef_norm'] and a['intercept']==b['intercept']
