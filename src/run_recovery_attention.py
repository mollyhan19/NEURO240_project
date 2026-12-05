"""LEACE x downstream last-query attention knockout, with fresh recovery probes."""
import argparse
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from threadpoolctl import threadpool_limits
from .activations import get_blocks,item_ids
from .config import ROOT,load_config
from .data import load_data
from .interventions import AffineEdit,align_templates,intervene_many
from .mechanisms import recovery_mask,paired_interaction,cluster_interval
from .run_all_tokens import linear_probe
from .run_followups import AttentionKnockout,REVISION,token_spans
from .run_interventions import hash_file
from .run_subject import SubjectPositions,dump
from .scoring import encode_prefix,load_model

LAYERS=[1,4,6,7,9,12]


@torch.no_grad()
def collect(model,tok,df,spans,ko,layers,batch_size):
    """One forward yields behavior and raw last-position states at requested layers."""
    dev=next(model.parameters()).device;captured={};handles=[];values={L:[] for L in layers};margins=[]
    try:
        for L in layers:
            handles.append(get_blocks(model)[L-1].register_forward_hook(
                lambda mod,args,out,L=L:captured.__setitem__(L,out[0] if isinstance(out,tuple) else out)))
        for start in range(0,len(df),batch_size):
            b=df.iloc[start:start+batch_size];seqs=[encode_prefix(tok,p) for p in b.prefix]
            T=max(map(len,seqs));ids=torch.full((len(b),T),tok.eos_token_id,dtype=torch.long,device=dev);mask=torch.zeros_like(ids)
            for j,seq in enumerate(seqs):ids[j,:len(seq)]=torch.tensor(seq,device=dev);mask[j,:len(seq)]=1
            ko.set_batch(spans[start:start+batch_size],T,dev)
            logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
            rows=torch.arange(len(b),device=dev);cols=mask.sum(1)-1
            last=logits[rows,cols].float()
            good=torch.tensor([tok.encode(' '+w,add_special_tokens=False)[0] for w in b.good_word],device=dev)
            bad=torch.tensor([tok.encode(' '+w,add_special_tokens=False)[0] for w in b.bad_word],device=dev)
            margins.extend((last[rows,good]-last[rows,bad]).cpu().tolist())
            for L in layers:values[L].append(captured[L][rows,cols].float().cpu().numpy())
    finally:
        for h in reversed(handles):h.remove()
    scores=df[['item_id','subject_lemma','condition','subject_number','split']].copy()
    scores['logit_diff']=margins;scores['correct']=scores.logit_diff>0
    return scores,{L:np.concatenate(v) for L,v in values.items()}


def summaries(items):
    rows=[];contrasts=[]
    for (L,mode,target),g in items.groupby(['erase_layer','erase_mode','knockout']):
        for cond,q in [('pp_rc',g),*list(g.groupby('condition'))]:
            q=q.copy();q['margin_loss']=q.baseline_logit_diff-q.logit_diff
            rows.append(dict(erase_layer=L,erase_mode=mode,knockout=target,condition=cond,n=len(q),
                accuracy=q.correct.mean(),mean_margin=q.logit_diff.mean(),margin_loss=q.margin_loss.mean(),
                **cluster_interval(q,'margin_loss')))
    for L,g in items.groupby('erase_layer'):
        cells={(m,k):q.set_index('item_id') for (m,k),q in g.groupby(['erase_mode','knockout'])}
        base=cells[('none','none')]
        for mode in ['last','joint']:
            erased=cells[(mode,'none')].loc[base.index]
            for target in ['subject','determiner','all_prior']:
                ko=cells[('none',target)].loc[base.index];joint=cells[(mode,target)].loc[base.index]
                q=base[['subject_lemma','condition']].copy().reset_index()
                q['interaction']=paired_interaction(base.logit_diff,erased.logit_diff,ko.logit_diff,joint.logit_diff)
                q['extra_ko_loss_after_erasure']=erased.logit_diff.to_numpy()-joint.logit_diff.to_numpy()
                q=q.assign(erase_layer=L,erase_mode=mode,knockout=target)
                contrasts.append(q)
    contrasts=pd.concat(contrasts,ignore_index=True);cr=[]
    for (L,mode,target),g in contrasts.groupby(['erase_layer','erase_mode','knockout']):
        for cond,q in [('pp_rc',g),*list(g.groupby('condition'))]:
            cr.append(dict(erase_layer=L,erase_mode=mode,knockout=target,condition=cond,n=len(q),
                interaction=q.interaction.mean(),extra_ko_loss_after_erasure=q.extra_ko_loss_after_erasure.mean(),
                **cluster_interval(q,'interaction')))
    return pd.DataFrame(rows),contrasts,pd.DataFrame(cr)


def plot(out):
    import matplotlib.pyplot as plt
    from .plots import AQUA,BLUE,GRAY,ORANGE,LINE
    s=pd.read_csv(out/'recovery_attention_summary.csv');c=pd.read_csv(out/'recovery_attention_contrasts.csv')
    label={'none':'no knockout','subject':'block → subject','determiner':'block → "The" (control)',
           'all_prior':'block → all earlier tokens'}
    title={'last':'last-token LEACE','joint':'subject + last-token LEACE'}
    fig,axes=plt.subplots(2,2,figsize=(8,6),constrained_layout=True)
    for j,mode in enumerate(['last','joint']):
        for target,color in [('none',AQUA),('subject',BLUE),('determiner',GRAY),('all_prior',ORANGE)]:
            g=s[(s.condition=='pp_rc')&(s.erase_mode==mode)&(s.knockout==target)]
            axes[0,j].plot(g.erase_layer,g.accuracy,color=color,label=label[target],**LINE)
        axes[0,j].set(title=f'{"ab"[j]}  {title[mode]}',ylabel='agreement accuracy',xlabel='erasure layer',ylim=(0,1.05))
        for target,color in [('subject',BLUE),('determiner',GRAY),('all_prior',ORANGE)]:
            g=c[(c.condition=='pp_rc')&(c.erase_mode==mode)&(c.knockout==target)]
            axes[1,j].plot(g.erase_layer,g.interaction,color=color,label=label[target],**LINE)
            axes[1,j].fill_between(g.erase_layer,g.ci_low,g.ci_high,color=color,alpha=.1)
        axes[1,j].axhline(0,color=GRAY,ls='--',lw=.8)
        axes[1,j].set(title=f'{"cd"[j]}  extra loss from knockout after erasure',xlabel='erasure layer',
                      ylabel='interaction (logits)')
    axes[0,0].legend(fontsize=7,title='attention knockout (last token, after erasure)',title_fontsize=7)
    fig.text(0,-.04,'PP + RC test cohort (n = 224). Interaction = margin loss from erasure with the knockout minus margin loss '
             'from erasure without it; positive = attention was compensating for erasure. Bands: noun-cluster bootstrap 95% intervals.',
             color=GRAY,fontsize=6.5)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_recovery_attention.{ext}',dpi=200)
    plt.close(fig)


def run(out,batch_size):
    os.chdir(ROOT);out=Path(out)
    if (out/'recovery_attention_metadata.json').exists():raise FileExistsError('Use a new output directory')
    (out/'figures').mkdir(parents=True,exist_ok=True)
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    cfg=load_config();path=snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,
        allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(path);model.set_attn_implementation('eager')
    df=align_templates(load_data(cfg['data_dir']),item_ids(cfg,cfg['model'],'template'))
    df=df[df.condition!='simple'].reset_index(drop=True);test=df.split.to_numpy()=='test'
    spans=token_spans(tok,df);selector=SubjectPositions(tok,df);checks={}
    def close(name,a,b,tol=.005):
        err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        checks[name]=dict(max_abs_error=err,tolerance=tol,passed=err<=tol)
        if err>tol:raise AssertionError(f'{name}: {err}')
    def select(ids,mask):return dict(subj=selector(ids,mask),last=mask.sum(1).long()-1)
    splitsets=[set(df.loc[df.split==s,'subject_lemma']) for s in ['train','val','test']]
    assert all(not splitsets[i]&splitsets[j] for i in range(3) for j in range(i))
    with AttentionKnockout(model) as ko:baseline,baseline_x=collect(model,tok,df,spans,ko,LAYERS,batch_size)
    saved=pd.read_csv('results/mechanism/non_simple/joint_baseline_scores.csv').set_index('item_id').loc[df.loc[test,'item_id']]
    close('saved_e2a_baseline',baseline.loc[test,'logit_diff'],saved.logit_diff)
    baseline.to_csv(out/'baseline_scores.csv',index=False)
    # Explicitly inspect blocked attention probabilities, including heads and padding.
    small=df.iloc[:8];smallsp=spans[:8];record={}
    with AttentionKnockout(model,layers=range(7,13),blocked=recovery_mask('all_prior'),record=record) as ko:
        a,_=collect(model,tok,small,smallsp,ko,[12],8)
    maxblocked=max(float(w[j,:,sp['last'],:sp['last']].abs().max()) for L,batches in record.items() if L>=7 for w in batches for j,sp in enumerate(smallsp))
    close('blocked_attention_probability',maxblocked,0,1e-7)
    close('attention_row_normalization',np.concatenate([w.sum(-1).numpy().ravel() for batches in record.values() for w in batches]),1,2e-6)
    with AttentionKnockout(model,layers=range(7,13),blocked=recovery_mask('all_prior')) as ko:
        b,_=collect(model,tok,small,smallsp,ko,[12],1)
    close('knockout_batched_unbatched',a.logit_diff,b.logit_diff)
    baseprobes={L:linear_probe(x,df) for L,x in baseline_x.items()}
    items=[];probe_rows=[];eraser_hashes={}
    for L in LAYERS:
        maps={p:AffineEdit.load(Path('results/mechanism/non_simple/erasers')/f'layer{L:02d}_{p}_float32fit_leace.npz') for p in ['subj','last']}
        for p in maps:
            f=f'results/mechanism/non_simple/erasers/layer{L:02d}_{p}_float32fit_leace.npz';eraser_hashes[f]=hash_file(f)
        for target in ['none','subject','determiner','all_prior']:
            for mode in ['none','last','joint']:
                if target=='none' and mode=='none':scores,x=baseline,baseline_x
                else:
                    with ExitStack() as stack:
                        if mode!='none':
                            chosen={'last':maps['last']} if mode=='last' else maps
                            stack.enter_context(intervene_many(model,L,chosen,
                                (lambda ids,mask:{'last':mask.sum(1).long()-1}) if mode=='last' else select))
                        ko=stack.enter_context(AttentionKnockout(model,layers=range(L+1,13),
                            blocked=None if target=='none' else recovery_mask(target)))
                        scores,x=collect(model,tok,df,spans,ko,sorted(set([L,12])),batch_size)
                # Save fresh train-fitted/validation-selected recovery readouts at edit and final layers.
                for depth in sorted(set([L,12])):
                    stats=baseprobes[depth] if mode=='none' and target=='none' else linear_probe(x[depth],df)
                    probe_rows.append(dict(erase_layer=L,erase_mode=mode,knockout=target,probe_layer=depth,**stats))
                q=scores.loc[test].copy().reset_index(drop=True)
                q['baseline_logit_diff']=baseline.loc[test,'logit_diff'].to_numpy()
                q['baseline_correct']=baseline.loc[test,'correct'].to_numpy()
                q=q.assign(erase_layer=L,erase_mode=mode,knockout=target)
                items.append(q)
                if L==12 and target!='none':
                    other=next(z for z in items if z.erase_layer.iloc[0]==L and z.erase_mode.iloc[0]==mode and z.knockout.iloc[0]=='none')
                    close(f'empty_window_{mode}_{target}',q.logit_diff,other.logit_diff,1e-5)
                print(f'erase {L}, {mode}, KO {target}: acc={q.correct.mean():.4f}',flush=True)
        pd.concat(items,ignore_index=True).to_csv(out/'recovery_attention_items.csv',index=False)
        pd.DataFrame(probe_rows).to_csv(out/'recovery_attention_probes.csv',index=False)
        dump(out/'recovery_attention_validation.json',checks)
    items=pd.concat(items,ignore_index=True);s,c,cs=summaries(items)
    s.to_csv(out/'recovery_attention_summary.csv',index=False);c.to_csv(out/'recovery_attention_interactions.csv',index=False)
    cs.to_csv(out/'recovery_attention_contrasts.csv',index=False)
    with AttentionKnockout(model) as ko:end,_=collect(model,tok,df.iloc[:16],spans[:16],ko,[12],batch_size)
    close('hooks_removed',end.logit_diff,baseline.logit_diff.iloc[:16])
    dump(out/'recovery_attention_validation.json',checks);plot(out)
    dump(out/'recovery_attention_metadata.json',dict(model=cfg['model'],revision=REVISION,device=str(next(model.parameters()).device),
        dtype='float32',layers=LAYERS,seed=0,batch_size=batch_size,n_train=int((df.split=='train').sum()),
        n_val=int((df.split=='val').sum()),n_test=int(test.sum()),knockout='All heads, last query only, blocks L+1 through 12; self always allowed',
        erasers='Existing E2a train-only float32-fit maps; both positions fitted on PP/RC train rows',
        probe='Fresh logistic probe per condition/depth; train fit, validation C and threshold, held-out noun test',
        repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','scikit-learn','concept-erasure']},
        source_hashes={f:hash_file(f) for f in ['src/run_recovery_attention.py','src/mechanisms.py','src/interventions.py','src/run_followups.py','src/run_all_tokens.py','data/agreement_template.jsonl']},
        eraser_hashes=eraser_hashes,bootstrap='2000 paired noun clusters, seed 0; 7 test clusters',status='complete'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/mechanism/recovery_attention'))
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=4):
        if a.plot_only:plot(a.output)
        else:run(a.output,a.batch_size)
if __name__=='__main__':main()
