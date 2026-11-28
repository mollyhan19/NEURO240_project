"""Role- and subtoken-aligned prefix slots for all-token interventions."""
import re
import numpy as np
import pandas as pd

from .scoring import encode_prefix


def align_tokens(tok,df):
    """Return row-aligned role frames; every real token, including BOS, appears once.

    A frame is the complete sequence of semantic roles and within-word subtoken
    indices. Thus each (condition, frame, slot) fixes the absolute token index,
    role and tokenization length, rather than pooling variable positions.
    """
    records=[]
    for r in df.itertuples():
        words=list(re.finditer(r'\S+',r.prefix))
        subject=[i for i,w in enumerate(words) if w.start()<r.subj_char_end and w.end()>r.subj_char_start]
        if subject!=[1] or words[0].group()!='The':raise ValueError('Unexpected subject template')
        if r.condition=='pp':
            roles=['subject_det','subject']+[f'prep_{i}' for i in range(len(words)-4)]+['attractor_det','attractor']
        elif r.condition=='rc':
            roles=['subject_det','subject','relative_marker','attractor_det','attractor','relative_verb']
        else:raise ValueError('All-token mechanism analysis uses PP/RC only')
        if len(roles)!=len(words):raise ValueError('Unrecognized template structure')
        offsets=tok(r.prefix,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
        slots=['bos:0'];counter={}
        for a,b in offsets:
            overlap=[max(0,min(b,w.end())-max(a,w.start())) for w in words]
            if max(overlap)<=0:raise ValueError('Token has no word alignment')
            if sum(v>0 for v in overlap)!=1:raise ValueError('Token crosses semantic word roles')
            index=int(np.argmax(overlap));role=roles[index]
            sub=counter.get(index,0);counter[index]=sub+1
            slots.append(f'{role}:{sub}')
        if len(slots)!=len(encode_prefix(tok,r.prefix)):raise ValueError('BOS/token alignment mismatch')
        frame=f'{r.condition}/'+','.join(slots)
        records.append(dict(item_id=int(r.item_id),condition=r.condition,split=r.split,
            subject_number=int(r.subject_number),frame=frame,roles=slots,
            input_ids=encode_prefix(tok,r.prefix)))
    return records


def coverage(records):
    rows=[]
    for rec in records:
        for slot,role in enumerate(rec['roles']):
            rows.append({k:rec[k] for k in ['item_id','condition','split','subject_number','frame']} | dict(slot=slot,role=role))
    tokens=pd.DataFrame(rows)
    counts=tokens.groupby(['condition','frame','slot','role','split','subject_number']).size().unstack(['split','subject_number'],fill_value=0)
    for split in ['train','val','test']:
        for y in [0,1]:
            if (split,y) not in counts:counts[(split,y)]=0
    counts=counts.reindex(columns=pd.MultiIndex.from_product([['train','val','test'],[0,1]]))
    counts.columns=[f'{s}_{y}' for s,y in counts.columns]
    counts=counts.reset_index()
    counts['train_supported']=(counts.train_0>=10)&(counts.train_1>=10)
    return tokens,counts
