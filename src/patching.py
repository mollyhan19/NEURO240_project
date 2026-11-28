"""Strict number minimal pairs and batch-aligned whole-activation replacement."""
import json

import numpy as np
import pandas as pd
import torch

from .data import SUBJECTS,TARGET_VERBS
from .scoring import encode_prefix,token_positions


def strict_difference(tok,a,b):
    """Only the final subject subtoken may differ; all other token IDs match."""
    ia,ib=encode_prefix(tok,a),encode_prefix(tok,b)
    sa,_=token_positions(tok,a,4,len(a.split()[1])+4)
    sb,_=token_positions(tok,b,4,len(b.split()[1])+4)
    return len(ia)==len(ib) and sa==sb and [i for i,(x,y) in enumerate(zip(ia,ib)) if x!=y]==[sa]


def build_pairs(tok,template,n_controls=3,seed=0):
    """Union of test-item contexts; each context receives both subject numbers.

    Only existing held-out subject lemmas supply opposite/same-number donors.
    No model outputs enter pair construction, donor selection or exclusions.
    """
    test=template[(template.source=='template')&(template.split=='test')].copy()
    forms={s:(s,p) for s,p in SUBJECTS}
    lemmas=sorted(test.subject_lemma.unique())
    order=np.random.default_rng(seed).permutation(lemmas).tolist()
    groups={}
    for r in test.itertuples():
        verbs=(r.good_word,r.bad_word) if r.subject_number==0 else (r.bad_word,r.good_word)
        if verbs not in TARGET_VERBS:raise ValueError('Unexpected target verb pair')
        if r.prefix[:r.subj_char_start]!='The ':raise ValueError('Unexpected prefix')
        suffix=r.prefix[int(r.subj_char_end):]
        key=json.dumps([r.condition,r.subject_lemma,suffix,*verbs],ensure_ascii=False)
        groups.setdefault(key,[]).append(r)
    pairs,cases,excluded=[],[],[]
    for key,anchors in sorted(groups.items()):
        first=anchors[0];condition,lemma,suffix,sgverb,plverb=json.loads(key)
        prefixes=[f'The {forms[lemma][n]}{suffix}' for n in [0,1]]
        if any(a.prefix!=prefixes[int(a.subject_number)] for a in anchors):raise ValueError('Source item does not match lemma/number annotation')
        if not strict_difference(tok,*prefixes):
            excluded.append(dict(key=key,reason='Opposite-number prefixes not aligned at exactly one subject token'));continue
        index=order.index(lemma)
        candidates=[order[(index+i)%len(order)] for i in range(1,len(order))]
        candidates=[other for other in candidates if all(strict_difference(tok,prefixes[n],f'The {forms[other][n]}{suffix}') for n in [0,1])]
        if len(candidates)<n_controls:
            excluded.append(dict(key=key,reason='Insufficient distinct same-number donors with matched tokenization'));continue
        donors=candidates[:n_controls]
        pair_id=f'p{len(pairs):04d}'
        attr=None if pd.isna(first.attractor_number) else int(first.attractor_number)
        pairs.append(dict(pair_id=pair_id,subject_lemma=lemma,condition=condition,suffix=suffix,
            singular_prefix=prefixes[0],plural_prefix=prefixes[1],singular_verb=sgverb,plural_verb=plverb,
            attractor_number=attr,source_item_ids=json.dumps(sorted(int(a.item_id) for a in anchors)),
            source_numbers=json.dumps(sorted(set(int(a.subject_number) for a in anchors))),
            same_number_donor_lemmas=json.dumps(donors)))
        for recipient in [0,1]:
            choices=[('opposite_number',-1,lemma,1-recipient)]
            choices += [('same_number',i,other,recipient) for i,other in enumerate(donors)]
            for kind,control,donor,number in choices:
                cases.append(dict(case_id=f'{pair_id}_r{recipient}_{kind}_{control}',pair_id=pair_id,
                    recipient_id=f'{pair_id}_r{recipient}',condition=condition,recipient_lemma=lemma,
                    recipient_number=recipient,donor_lemma=donor,donor_number=number,donor_type=kind,
                    control_index=control,direction=f'{"sg" if number==0 else "pl"}_donor_to_{"sg" if recipient==0 else "pl"}_recipient',
                    recipient_prefix=prefixes[recipient],donor_prefix=f'The {forms[donor][number]}{suffix}',
                    subject=forms[lemma][recipient],donor_subject=forms[donor][number],
                    good_word=[sgverb,plverb][recipient],bad_word=[plverb,sgverb][recipient],
                    singular_verb=sgverb,plural_verb=plverb,attractor_number=attr,
                    congruent=None if attr is None else recipient==attr))
    pairs=pd.DataFrame(pairs);cases=pd.DataFrame(cases)
    prefix_set=sorted(set(cases.recipient_prefix)|set(cases.donor_prefix))
    pool=pd.DataFrame([dict(prefix_id=i,item_id=i,prefix=p,subj_char_start=4,subj_char_end=4+len(p.split()[1])) for i,p in enumerate(prefix_set)])
    ids=dict(zip(pool.prefix,pool.prefix_id))
    cases['recipient_prefix_id']=cases.recipient_prefix.map(ids)
    cases['donor_prefix_id']=cases.donor_prefix.map(ids)
    for r in cases.itertuples():
        if not strict_difference(tok,r.recipient_prefix,r.donor_prefix):raise ValueError('Non-minimal donor')
        if r.donor_type=='opposite_number':assert r.recipient_lemma==r.donor_lemma and r.recipient_number!=r.donor_number
        else:assert r.recipient_lemma!=r.donor_lemma and r.recipient_number==r.donor_number
    return pairs,cases,pool,pd.DataFrame(excluded,columns=['key','reason'])


class ActivationPatch:
    """One immutable donor vector per batch row; duplicate recipients are allowed.

    set_batch is called explicitly before each forward. The position callback
    checks input tokens and padding, preventing donor/recipient row-order errors.
    """
    def __init__(self,donor_vectors,pool_sequences,pool_positions):
        self.vectors=np.asarray(donor_vectors)
        self.sequences=pool_sequences
        self.positions_by_prefix=pool_positions
        if self.vectors.dtype!=np.float32 or not np.isfinite(self.vectors).all():
            raise ValueError('Donor activations must be finite unquantized float32')
        self.batch=None

    def set_batch(self,recipient_ids,donor_ids):
        self.batch=(list(map(int,recipient_ids)),list(map(int,donor_ids)))

    def positions(self,ids,mask):
        if self.batch is None:raise ValueError('Set the donor batch before forward')
        recipients,donors=self.batch
        if len(ids)!=len(recipients) or len(donors)!=len(recipients):raise ValueError('Patch batch length mismatch')
        actual=[row[:n] for row,n in zip(ids.detach().cpu().tolist(),mask.sum(1).long().cpu().tolist())]
        if actual!=[self.sequences[i] for i in recipients]:raise ValueError('Recipient token order does not match patch batch')
        self.current=torch.as_tensor(self.vectors[donors],device=ids.device)
        return [self.positions_by_prefix[i] for i in recipients]

    def __call__(self,h):
        if not hasattr(self,'current') or self.current.shape!=h.shape:raise ValueError('Patch donor shape mismatch')
        return self.current.to(device=h.device,dtype=h.dtype)
