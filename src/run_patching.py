"""Bidirectional activation patching with context-matched same-number donors.

Run: python -m src.run_patching --output results/mechanism/patching
"""
import argparse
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

from .activations import extract
from .config import ROOT,load_config
from .data import load_data,TARGET_VERBS
from .interventions import intervene
from .patching import ActivationPatch,build_pairs
from .run_followups import REVISION,last_logprobs,collateral_stats
from .run_interventions import hash_file
from .run_subject import dump
from .scoring import load_model,encode_prefix,token_positions


@torch.no_grad()
def evaluate(model,tok,cases,patch,baseline_lp,baseline_index,batch_size):
    """One forward per batch supplies margins and distributional collateral."""
    rows=[];dev=next(model.parameters()).device
    verbs=[tok.encode(' '+w,add_special_tokens=False)[0] for pair in TARGET_VERBS for w in pair]
    for start in range(0,len(cases),batch_size):
        g=cases.iloc[start:start+batch_size]
        seqs=[encode_prefix(tok,p) for p in g.recipient_prefix]
        ids=torch.full((len(g),max(map(len,seqs))),tok.eos_token_id,device=dev,dtype=torch.long)
        mask=torch.zeros_like(ids)
        for j,seq in enumerate(seqs):ids[j,:len(seq)]=torch.tensor(seq,device=dev);mask[j,:len(seq)]=1
        patch.set_batch(g.recipient_prefix_id,g.donor_prefix_id)
        logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
        last=logits[torch.arange(len(g),device=dev),mask.sum(1)-1].float()
        good=torch.tensor([tok.encode(' '+w,add_special_tokens=False)[0] for w in g.good_word])
        bad=torch.tensor([tok.encode(' '+w,add_special_tokens=False)[0] for w in g.bad_word])
        lp=last.log_softmax(-1).cpu();idx=torch.arange(len(g))
        ref=baseline_lp[[baseline_index[x] for x in g.recipient_id]]
        c=collateral_stats(ref,lp,verbs,good,bad)
        scored=g.reset_index(drop=True).copy()
        scored['logit_diff']=(last.cpu()[idx,good]-last.cpu()[idx,bad]).numpy()
        scored['correct']=scored.logit_diff>0
        rows.append(pd.concat([scored,c],axis=1))
    return pd.concat(rows,ignore_index=True)


@torch.no_grad()
def pool_readout(model,tok,last_activations,batch_size):
    norm=model.gpt_neox.final_layer_norm
    dev=next(model.parameters()).device
    words=torch.tensor([[tok.encode(' '+w,add_special_tokens=False)[0] for w in pair] for pair in TARGET_VERBS],device=dev)
    result=[]
    for start in range(0,len(last_activations),batch_size):
        h=torch.tensor(last_activations[start:start+batch_size],device=dev)
        logits=model.get_output_embeddings()(norm(h)).float()
        result.append((logits[:,words[:,0]]-logits[:,words[:,1]]).cpu().numpy())
    return np.concatenate(result)


def pair_controls(items):
    """One paired opposite-versus-mean-control record for each recipient."""
    opposite=items[items.donor_type=='opposite_number'].copy()
    controls=items[items.donor_type=='same_number'].groupby(['layer','position','recipient_id']).agg(
        control_margin_loss=('margin_loss','mean'),control_abs_margin_change=('abs_margin_change','mean'),
        control_flip=('flip_from_baseline','mean'),control_kl_full=('kl_full','mean'),
        control_kl_other=('kl_other','mean'),control_edit_l2=('edit_l2','mean'),
        control_margin_loss_sd=('margin_loss','std'),n_controls=('case_id','size')).reset_index()
    d=opposite.merge(controls,on=['layer','position','recipient_id'],validate='one_to_one')
    d['adjusted_margin_loss']=d.margin_loss-d.control_margin_loss
    return d


def summarize(paired,n_boot=2000,seed=0):
    result=[]
    for (L,pos),df in paired.groupby(['layer','position']):
        subsets=[('pp_rc',df[df.condition!='simple']),*list(df.groupby('condition'))]
        for condition,g in subsets:
            for number,q in [(-1,g),(0,g[g.recipient_number==0]),(1,g[g.recipient_number==1])]:
                clusters=q.groupby('recipient_lemma').agg(n=('case_id','size'),
                    opposite=('margin_loss','sum'),control=('control_margin_loss','sum'),
                    adjusted=('adjusted_margin_loss','sum'),flips=('flip_from_baseline','sum'),
                    control_flips=('control_flip','sum'),eligible=('baseline_correct','sum'))
                values=clusters.to_numpy();rng=np.random.default_rng(seed)
                draw=values[rng.integers(len(values),size=(n_boot,len(values)))].sum(1)
                raw=draw[:,1]/draw[:,0];adjusted=draw[:,3]/draw[:,0]
                flip=np.divide(draw[:,4],draw[:,6],out=np.full(n_boot,np.nan),where=draw[:,6]>0)
                eligible=q.baseline_correct.sum()
                result.append(dict(layer=L,position=pos,condition=condition,recipient_number=number,n_recipients=len(q),
                    n_pairs=q.pair_id.nunique(),n_lemmas=q.recipient_lemma.nunique(),baseline_acc=q.baseline_correct.mean(),
                    opposite_acc=q.correct.mean(),opposite_mean_margin=q.logit_diff.mean(),
                    opposite_margin_loss=q.margin_loss.mean(),same_number_margin_loss=q.control_margin_loss.mean(),
                    adjusted_margin_loss=q.adjusted_margin_loss.mean(),margin_loss_ci_low=np.quantile(raw,.025),margin_loss_ci_high=np.quantile(raw,.975),
                    adjusted_ci_low=np.quantile(adjusted,.025),adjusted_ci_high=np.quantile(adjusted,.975),
                    opposite_flip_given_correct=q.flip_from_baseline.sum()/eligible if eligible else np.nan,
                    same_flip_given_correct=q.control_flip.sum()/eligible if eligible else np.nan,
                    flip_ci_low=np.nanquantile(flip,.025),flip_ci_high=np.nanquantile(flip,.975),
                    opposite_abs_margin_change=q.abs_margin_change.mean(),same_abs_margin_change=q.control_abs_margin_change.mean(),
                    opposite_kl_full=q.kl_full.mean(),same_kl_full=q.control_kl_full.mean(),
                    opposite_kl_other=q.kl_other.mean(),same_kl_other=q.control_kl_other.mean(),
                    opposite_edit_l2=q.edit_l2.mean(),same_edit_l2=q.control_edit_l2.mean()))
    return pd.DataFrame(result)


def plot(out):
    import matplotlib.pyplot as plt
    from .plots import AQUA,BLUE,GRAY,LINE,_layers
    s=pd.read_csv(out/'patch_summary.csv');fig,axes=plt.subplots(2,3,figsize=(10,5),constrained_layout=True)
    # Direction labels explicitly mean donor -> recipient.
    for j,(number,title) in enumerate([(-1,'Both directions'),(1,'Singular donor → plural recipient'),(0,'Plural donor → singular recipient')]):
        for pos,color in [('subj',AQUA),('last',BLUE)]:
            g=s[(s.condition=='pp_rc')&(s.recipient_number==number)&(s.position==pos)]
            axes[0,j].plot(g.layer,g.opposite_flip_given_correct,color=color,label=pos,**LINE)
            axes[0,j].plot(g.layer,g.same_flip_given_correct,color=color,ls='--',label=pos+' same-number',**LINE)
            axes[1,j].plot(g.layer,g.adjusted_margin_loss,color=color,label=pos,**LINE)
            axes[1,j].fill_between(g.layer,g.adjusted_ci_low,g.adjusted_ci_high,color=color,alpha=.1)
        axes[0,j].set(title=title,ylim=(-.03,1.03));axes[1,j].axhline(0,color=GRAY,ls='--',lw=.8)
        for ax in axes[:,j]:_layers(ax)
    axes[0,0].set_ylabel('flip rate | baseline correct');axes[1,0].set_ylabel('control-adjusted margin loss (logits)')
    axes[0,0].legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_patching.{ext}')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7,2.7),constrained_layout=True)
    for ax,condition in zip(axes,['pp','rc']):
        for pos,color in [('subj',AQUA),('last',BLUE)]:
            g=s[(s.condition==condition)&(s.recipient_number==-1)&(s.position==pos)]
            ax.plot(g.layer,g.opposite_flip_given_correct,color=color,label=pos,**LINE)
            ax.plot(g.layer,g.same_flip_given_correct,color=color,ls='--',label=pos+' same-number',**LINE)
        ax.set(title=condition.upper(),ylim=(-.03,1.03));_layers(ax)
    axes[0].set_ylabel('flip rate | baseline correct');axes[0].legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'fig_patching_conditions.{ext}')
    plt.close(fig)


def run(out,batch_size):
    os.chdir(ROOT);torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(4)
    out=Path(out)
    if (out/'patch_metadata.json').exists():raise FileExistsError('Use a new output directory')
    (out/'figures').mkdir(parents=True,exist_ok=True)
    cfg=load_config();path=snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,
        allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(path)
    pairs,cases,pool,excluded=build_pairs(tok,load_data(cfg['data_dir']))
    for name,df in [('minimal_pairs',pairs),('patch_cases',cases),('prefix_pool',pool),('excluded_pairs',excluded)]:df.to_csv(out/f'{name}.csv',index=False)
    cache=Path(cfg['acts_dir'])/'pythia-160m'/'patching_float32';cache.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(revision=REVISION,prefix_pool_hash=hash_file(out/'prefix_pool.csv'),dataset_hash=hash_file('data/agreement_template.jsonl'))
    manifest=cache/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=fingerprint:raise ValueError('Patching cache provenance mismatch')
    dump(manifest,fingerprint)
    paths={pos:cache/f'{pos}.npy' for pos in ['subj','last']}
    if not all(p.exists() for p in paths.values()):
        if any(p.exists() for p in paths.values()):raise ValueError('Incomplete donor cache; inspect before overwriting')
        acts=extract(model,tok,pool,['subj','last'],batch_size)
        for pos,p in paths.items():np.save(p,acts[pos])
    acts={pos:np.load(p,mmap_mode='r') for pos,p in paths.items()}
    assert all(a.dtype==np.float32 and a.shape==(13,len(pool),768) and np.isfinite(a).all() for a in acts.values())
    readout=pool_readout(model,tok,acts['last'][12],batch_size)
    pd.DataFrame(readout,columns=['is_minus_are','was_minus_were','has_minus_have']).assign(prefix_id=pool.prefix_id).to_csv(out/'donor_readouts.csv',index=False)
    recipients=cases.drop_duplicates('recipient_id').reset_index(drop=True)
    recipient_df=recipients.rename(columns={'recipient_prefix':'prefix'})
    baseline_lp=last_logprobs(model,tok,recipient_df,batch_size)
    baseline_index={x:i for i,x in enumerate(recipients.recipient_id)}
    good=[tok.encode(' '+w,add_special_tokens=False)[0] for w in recipients.good_word]
    bad=[tok.encode(' '+w,add_special_tokens=False)[0] for w in recipients.bad_word]
    base_margin=(baseline_lp[torch.arange(len(recipients)),good]-baseline_lp[torch.arange(len(recipients)),bad]).numpy()
    baseline=recipients[['recipient_id','pair_id','condition','recipient_lemma','recipient_number','recipient_prefix_id','good_word','bad_word']].assign(logit_diff=base_margin,correct=base_margin>0)
    baseline.to_csv(out/'baseline_scores.csv',index=False);base=baseline.set_index('recipient_id')
    pair_index={pair:i for i,pair in enumerate(TARGET_VERBS)}
    cases=cases.assign(verb_pair=[pair_index[(r.singular_verb,r.plural_verb)] for r in cases.itertuples()])
    donor_margin=(1-2*cases.recipient_number.to_numpy())*readout[cases.donor_prefix_id,cases.verb_pair]
    cases=cases.assign(donor_margin_in_recipient_coordinates=donor_margin)
    sequences=[encode_prefix(tok,p) for p in pool.prefix]
    positions={'subj':[token_positions(tok,r.prefix,r.subj_char_start,r.subj_char_end)[0] for r in pool.itertuples()],
               'last':[len(s)-1 for s in sequences]}
    checks={}
    def close(name,a,b,tol):
        err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));checks[name]=dict(max_abs_error=err,tolerance=tol,passed=err<=tol)
        if err>tol:raise AssertionError(f'{name}: {err} > {tol}')
    expected=(1-2*recipients.recipient_number.to_numpy())*readout[recipients.recipient_prefix_id,[pair_index[(r.singular_verb,r.plural_verb)] for r in recipients.itertuples()]]
    close('cached_readout_vs_forward',expected,base_margin,.005)
    for pos in ['subj','last']:
        for L in [0,7,12]:
            small=cases.iloc[:12].copy();small['donor_prefix_id']=small.recipient_prefix_id
            patch=ActivationPatch(acts[pos][L],sequences,positions[pos])
            with intervene(model,L,patch,positions=patch.positions):score=evaluate(model,tok,small,patch,baseline_lp,baseline_index,batch_size)
            close(f'{pos}_layer{L}_self_patch',score.logit_diff,base.loc[score.recipient_id].logit_diff,.005)
        patch=ActivationPatch(acts[pos][7],sequences,positions[pos])
        small=cases.iloc[:12]
        with intervene(model,7,patch,positions=patch.positions):a=evaluate(model,tok,small,patch,baseline_lp,baseline_index,batch_size)
        with intervene(model,7,patch,positions=patch.positions):b=evaluate(model,tok,small,patch,baseline_lp,baseline_index,1)
        close(f'{pos}_batching',a.logit_diff,b.logit_diff,.005)
    print(f'Validated {len(pairs)} minimal pairs; {len(cases)} donor cases',flush=True)
    items=[]
    for L in range(13):
        for pos in ['subj','last']:
            patch=ActivationPatch(acts[pos][L],sequences,positions[pos])
            with intervene(model,L,patch,positions=patch.positions) as stats:
                scored=evaluate(model,tok,cases,patch,baseline_lp,baseline_index,batch_size)
            b=base.loc[scored.recipient_id]
            scored=scored.assign(layer=L,position=pos,baseline_logit_diff=b.logit_diff.to_numpy(),
                baseline_correct=b.correct.to_numpy(),edit_l2=stats['edit_l2'],relative_edit_l2=stats['relative_edit_l2'])
            scored['margin_loss']=scored.baseline_logit_diff-scored.logit_diff
            scored['abs_margin_change']=scored.margin_loss.abs()
            scored['flip_from_baseline']=scored.baseline_correct & (scored.logit_diff<0)
            scored['plural_preference']=(2*scored.recipient_number-1)*scored.logit_diff
            scored['donor_aligned_shift']=(2*scored.donor_number-1)*(2*scored.recipient_number-1)*(-scored.margin_loss)
            gap=scored.baseline_logit_diff-scored.donor_margin_in_recipient_coordinates
            transfer=np.full(len(scored),np.nan)
            np.divide(scored.margin_loss.to_numpy(),gap.to_numpy(),out=transfer,where=((scored.donor_type=='opposite_number')&(gap.abs()>1e-6)).to_numpy())
            scored['opposite_number_transfer_fraction']=transfer
            if pos=='subj' and L==0:close('embedding_subject_reproduces_donor',scored.logit_diff,scored.donor_margin_in_recipient_coordinates,.005)
            if pos=='last' and L==0:
                non_simple=scored.condition!='simple'
                close('embedding_last_identity_pp_rc',scored.loc[non_simple,'logit_diff'],scored.loc[non_simple,'baseline_logit_diff'],.005)
            if pos=='last' and L==12:close('final_last_reproduces_donor',scored.logit_diff,scored.donor_margin_in_recipient_coordinates,.005)
            if pos=='subj' and L==12:
                non_simple=scored.condition!='simple'
                close('final_subject_identity_pp_rc',scored.loc[non_simple,'logit_diff'],scored.loc[non_simple,'baseline_logit_diff'],.005)
            items.append(scored)
        pd.concat(items).to_csv(out/'patch_item_scores.csv',index=False)
        dump(out/'patch_validation.json',checks)
        print(f'layer {L}: both positions and directions complete',flush=True)
    items=pd.concat(items,ignore_index=True)
    simple=items[items.condition=='simple'].pivot(index=['layer','case_id'],columns='position',values='logit_diff')
    close('simple_positions_identical',simple['subj'],simple['last'],1e-5)
    close('hooks_removed',last_logprobs(model,tok,recipient_df.iloc[:min(batch_size,len(recipient_df))],batch_size).numpy(),baseline_lp[:min(batch_size,len(recipient_df))].numpy(),.005)
    dump(out/'patch_validation.json',checks)
    paired=pair_controls(items);paired.to_csv(out/'patch_paired_controls.csv',index=False)
    summarize(paired).to_csv(out/'patch_summary.csv',index=False)
    plot(out)
    dump(out/'patch_metadata.json',dict(model=cfg['model'],revision=REVISION,seed=0,same_number_donors=3,
        layers=list(range(13)),n_pairs=len(pairs),n_recipients=len(recipients),n_cases=len(cases),
        condition_pair_counts=pairs.condition.value_counts().to_dict(),test_lemmas=sorted(pairs.subject_lemma.unique()),
        pairing='Same lemma/context/verb pair; only one aligned subject token differs; both donor-to-recipient directions',
        controls='Three distinct other held-out lemmas; same number/context/verb pair/token length; selection independent of model outputs',
        activations='Unquantized float32; layer 0 embeddings, layer L raw block L-1 output, last subject subtoken or last prefix token',
        device=str(next(model.parameters()).device),batch_size=batch_size,bootstrap=2000,
        uncertainty='Paired recipient-lemma bootstrap, 7 clusters; donor reuse creates crossed dependence not fully represented',
        repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas']},
        source_hashes={p:hash_file(p) for p in ['src/patching.py','src/run_patching.py','src/interventions.py','src/activations.py','src/run_followups.py','data/agreement_template.jsonl']},
        cache_manifest_hash=hash_file(manifest),status='complete'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/mechanism/patching'))
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--plot-only',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=4):
        if a.plot_only:plot(a.output)
        else:run(a.output,a.batch_size)


if __name__=='__main__':main()
