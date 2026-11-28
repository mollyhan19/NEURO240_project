"""Full-precision subject/last LEACE, joint erasure and downstream recovery.

Run: python -m src.run_joint --output results/mechanism
"""
import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from threadpoolctl import threadpool_limits

from .activations import extract, item_ids
from .config import ROOT, load_config
from .data import load_data
from .interventions import align_templates, fit_edit, intervene_many, score_templates
from .probing import CS, accuracy, fit
from .run_followups import NormMatched, REVISION, token_spans
from .run_interventions import bootstrap, hash_file
from .run_subject import SubjectPositions, dump
from .scoring import load_model


def probe(X, df):
    """Fit on train, select C on validation; retain held-out item predictions."""
    tr, va, te = [df.split.to_numpy() == s for s in ['train', 'val', 'test']]
    y = df.subject_number.to_numpy(int)
    values = {C: accuracy(fit(X[tr], y[tr], C), X[va], y[va]) for C in CS}
    C = max(CS, key=lambda c: (values[c], -c))
    scaler, clf = fit(X[tr], y[tr], C)
    pred = clf.predict(scaler.transform(X[te]))
    test = df.loc[te, ['item_id', 'condition', 'subject_number']].reset_index(drop=True)
    test['prediction'] = pred
    test['probe_correct'] = pred == y[te]
    rows = [dict(condition=condition, n=len(g), test_acc=g.probe_correct.mean(), C=C,
                 train_acc=accuracy((scaler, clf), X[tr], y[tr]), val_acc=values[C])
            for condition, g in [('all', test), *list(test.groupby('condition'))]]
    return rows, test


def selections(df):
    return [('all', df), *list(df.groupby('condition'))]


def summary(items):
    rows = []
    for (L, mode, method), group in items.groupby(['layer', 'position', 'erasure']):
        for cond, g in selections(group):
            per = g.groupby(['item_id', 'subject_lemma']).agg(
                logit_diff=('logit_diff', 'mean'), baseline_logit_diff=('baseline_logit_diff', 'first'),
                correct=('correct', 'mean'), baseline_correct=('baseline_correct', 'first')).reset_index()
            seed_effects = g.groupby('seed').apply(lambda a: 1-a.logit_diff.mean()/a.baseline_logit_diff.mean(), include_groups=False)
            rows.append(dict(layer=L, position=mode, erasure=method, condition=cond, n=len(per),
                n_seeds=g.seed.nunique(), baseline_acc=per.baseline_correct.mean(), acc=per.correct.mean(),
                acc_change=per.correct.mean()-per.baseline_correct.mean(),
                baseline_mean_logit_diff=per.baseline_logit_diff.mean(), mean_logit_diff=per.logit_diff.mean(),
                logit_diff_change=(per.logit_diff-per.baseline_logit_diff).mean(),
                effect=1-per.logit_diff.mean()/per.baseline_logit_diff.mean(),
                effect_seed_sd=seed_effects.std(ddof=1) if len(seed_effects)>1 else 0.,
                mean_edit_l2=g.edit_l2.mean(), **bootstrap(per)))
    return pd.DataFrame(rows)


def precision_rows(scored, primary):
    """Per-item and structural comparisons to the preserved cache-fitted run."""
    old = primary[(primary.layer == scored.layer.iloc[0]) &
                  (primary.position == scored.position.iloc[0]) & (primary.erasure == 'leace')]
    merged = scored.merge(old[['item_id','logit_diff','correct']], on='item_id', validate='one_to_one',
                          suffixes=('_float32fit','_cachefit'))
    rows = []
    for cond, g in selections(merged):
        base = g.baseline_logit_diff.mean()
        delta = g.logit_diff_float32fit-g.logit_diff_cachefit
        rows.append(dict(layer=g.layer.iloc[0], position=g.position.iloc[0], condition=cond, n=len(g),
            cachefit_mean_logit_diff=g.logit_diff_cachefit.mean(),
            float32fit_mean_logit_diff=g.logit_diff_float32fit.mean(),
            mean_margin_difference=delta.mean(), mean_abs_item_margin_difference=delta.abs().mean(),
            max_abs_item_margin_difference=delta.abs().max(),
            cachefit_effect=1-g.logit_diff_cachefit.mean()/base,
            float32fit_effect=1-g.logit_diff_float32fit.mean()/base,
            effect_difference=-delta.mean()/base,
            accuracy_difference=g.correct_float32fit.mean()-g.correct_cachefit.mean()))
    return rows


def plot(out):
    import matplotlib.pyplot as plt
    from .plots import AQUA, BLUE, ORANGE, GRAY, LINE, _layers
    d = pd.read_csv(out/'joint_summary.csv')
    colors = {'subj':AQUA, 'last':BLUE, 'subj+last':ORANGE}
    fig, axes = plt.subplots(2, 3, figsize=(10,5), constrained_layout=True)
    for col, condition in enumerate(['all','pp','rc']):
        for mode, color in colors.items():
            g=d[(d.condition==condition)&(d.position==mode)&(d.erasure=='leace')]
            for ax, metric in zip(axes[:,col], ['acc','effect']):
                ax.plot(g.layer,g[metric],color=color,label=mode,**LINE)
            axes[1,col].fill_between(g.layer,g.effect_ci_low,g.effect_ci_high,color=color,alpha=.08)
        g=d[(d.condition==condition)&(d.erasure=='norm_random')]
        for ax, metric in zip(axes[:,col],['acc','effect']):
            ax.plot(g.layer,g[metric],color=GRAY,label='joint norm-matched random',**LINE)
        axes[0,col].set_title(f'{chr(97+col)}  {condition.upper() if condition!="all" else "All items"}')
        axes[0,col].axhline(.5,color=GRAY,ls='--',lw=.8)
        axes[0,col].set_ylim(.25,1.03)
        for ax in axes[:,col]: _layers(ax)
    axes[0,0].set_ylabel('agreement accuracy'); axes[1,0].set_ylabel('fraction of margin removed')
    axes[0,0].legend(loc='lower left',fontsize=6)
    for ext in ['png','pdf']: fig.savefig(out/'figures'/f'fig_joint.{ext}')
    plt.close(fig)
    r=pd.read_csv(out/'joint_recovery.csv')
    fig, axes=plt.subplots(1,3,figsize=(10,2.8),constrained_layout=True)
    for ax,mode in zip(axes,['subj','last','subj+last']):
        g=r[(r.position==mode)&(r.probe_position=='last')&(r.condition=='all')]
        matrix=g.pivot(index='erase_layer',columns='probe_layer',values='test_acc').reindex(index=range(13),columns=range(13))
        im=ax.imshow(matrix,vmin=.5,vmax=1,cmap='viridis',origin='upper',aspect='equal')
        ax.set(title=mode,xlabel='probe layer',xticks=range(0,13,2),yticks=range(0,13,2))
        ax.grid(False)
    axes[0].set_ylabel('erasure layer')
    fig.colorbar(im,ax=axes,shrink=.85,label='fresh-probe test accuracy at last token')
    for ext in ['png','pdf']: fig.savefig(out/'figures'/f'fig_joint_recovery.{ext}')
    plt.close(fig)


def run(out,batch_size,non_simple=False):
    os.chdir(ROOT); torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
    out=Path(out)
    if (out/'joint_metadata.json').exists(): raise FileExistsError('Use a new output directory')
    (out/'erasers').mkdir(parents=True,exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    cfg=load_config()
    path=snapshot_download(cfg['model'],revision=REVISION,local_files_only=True,
                           allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    tok,model=load_model(path)
    tmpl=align_templates(load_data(cfg['data_dir']),item_ids(cfg,cfg['model'],'template'))
    if non_simple:
        tmpl=tmpl[tmpl.condition!='simple'].reset_index(drop=True)
    test=tmpl[tmpl.split=='test'].reset_index(drop=True)
    tr=tmpl.split.to_numpy()=='train'; y=tmpl.subject_number.to_numpy(int)
    sets=[set(tmpl.loc[tmpl.split==s,'subject_lemma']) for s in ['train','val','test']]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    subj=SubjectPositions(tok,tmpl)
    def choose(mode):
        def positions(ids,mask):
            p={}
            if mode in ['subj','subj+last']: p['subj']=subj(ids,mask)
            if mode in ['last','subj+last']: p['last']=mask.sum(1).long()-1
            return p
        return positions
    spans=token_spans(tok,tmpl)
    assert all((s['subj'][-1]==s['last'])==(c=='simple') for s,c in zip(spans,tmpl.condition))
    live=extract(model,tok,tmpl,['subj','last'],batch_size)  # never quantized before fitting
    baseline=score_templates(model,tok,test,batch_size)
    oldbase=pd.read_csv('results/mechanism/baseline_scores.csv').set_index('item_id').loc[test.item_id].reset_index()
    assert baseline.item_id.tolist()==oldbase.item_id.tolist()
    checks={}
    def close(name,a,b,tol):
        error=float(np.abs(np.asarray(a)-np.asarray(b)).max())
        checks[name]=dict(max_abs_error=error,tolerance=tol,passed=error<=tol)
        if error>tol: raise AssertionError(f'{name}: {error} > {tol}')
    close('baseline',baseline.logit_diff,oldbase.logit_diff,.005)
    baseline.to_csv(out/'joint_baseline_scores.csv',index=False)
    primary=pd.read_csv('results/mechanism/subject_item_scores.csv')
    items,recovery,predictions,precision=[],[],[],[]
    for L in range(13):
        edits={p:fit_edit(live[p][L,tr],y[tr],'leace') for p in ['subj','last']}
        for p,e in edits.items(): e.save(out/'erasers'/f'layer{L:02d}_{p}_float32fit_leace.npz')
        if L==7:
            small=test.iloc[:12]
            unedited=extract(model,tok,small,['subj','last'],batch_size)
            with intervene_many(model,L,{p:lambda h:h for p in edits},choose('subj+last')):
                identity=score_templates(model,tok,small,batch_size)
            close('joint_identity',identity.logit_diff,baseline.logit_diff.iloc[:12],1e-5)
            with intervene_many(model,L,edits,choose('subj+last')):
                changed=extract(model,tok,small,['subj','last'],batch_size)
            for p in edits:
                expected=edits[p].numpy(unedited[p][L])
                if p=='last':
                    overlap=small.condition.to_numpy()=='simple'
                    expected[overlap]=edits['subj'].numpy(unedited['subj'][L][overlap])
                close(f'joint_online_math_{p}',changed[p][L],expected,.002)
                close(f'joint_earlier_layers_{p}',changed[p][:L],unedited[p][:L],1e-5)
            with intervene_many(model,L,edits,choose('subj+last')):
                a=score_templates(model,tok,small,batch_size)
            with intervene_many(model,L,edits,choose('subj+last')):
                b=score_templates(model,tok,small,1)
            close('joint_batching',a.logit_diff,b.logit_diff,.005)
            close('hooks_removed',score_templates(model,tok,small,batch_size).logit_diff,baseline.logit_diff.iloc[:12],1e-5)
        for mode in ['subj','last','subj+last']:
            maps={p:e for p,e in edits.items() if p==mode or mode=='subj+last'}
            with intervene_many(model,L,maps,choose(mode)) as stats:
                scored=score_templates(model,tok,test,batch_size)
            assert scored.item_id.tolist()==baseline.item_id.tolist()
            scored=scored.assign(layer=L,position=mode,erasure='leace',seed=0,
                baseline_logit_diff=baseline.logit_diff,baseline_correct=baseline.correct,
                edit_l2=stats['edit_l2'],relative_edit_l2=stats['relative_edit_l2'],n_edited_tokens=stats['n_edited_tokens'])
            items.append(scored)
            if mode!='subj+last' and not non_simple: precision.extend(precision_rows(scored,primary))
            # Fresh probes use representations captured during the actual edited forward pass.
            with intervene_many(model,L,maps,choose(mode)):
                edited=extract(model,tok,tmpl,['subj','last'],batch_size)
            for pos,layers in [('subj',[L]),('last',range(L,13))]:
                for k in layers:
                    metrics,pred=probe(edited[pos][k],tmpl)
                    keys=dict(erase_layer=L,position=mode,probe_position=pos,probe_layer=k)
                    recovery.extend([dict(**keys,**m) for m in metrics])
                    predictions.append(pred.assign(**keys))
        for seed in range(5):
            rng=np.random.default_rng(seed)
            controls={}
            for p in edits:
                u=rng.standard_normal(768); u/=np.linalg.norm(u)
                controls[p]=NormMatched(edits[p],u,live[p][L,tr].astype(np.float64).mean(0))
            with intervene_many(model,L,controls,choose('subj+last')) as stats:
                scored=score_templates(model,tok,test,batch_size)
            scored=scored.assign(layer=L,position='subj+last',erasure='norm_random',seed=seed,
                baseline_logit_diff=baseline.logit_diff,baseline_correct=baseline.correct,
                edit_l2=stats['edit_l2'],relative_edit_l2=stats['relative_edit_l2'],n_edited_tokens=stats['n_edited_tokens'])
            items.append(scored)
        pd.concat(items).to_csv(out/'joint_item_scores.csv',index=False)
        pd.DataFrame(recovery).to_csv(out/'joint_recovery.csv',index=False)
        pd.concat(predictions).to_csv(out/'joint_probe_predictions.csv',index=False)
        if precision: pd.DataFrame(precision).to_csv(out/'precision_by_condition.csv',index=False)
        print(f'layer {L}: behavior and recovery complete',flush=True)
    d=pd.concat(items)
    for L in range(13):
        joint=d[(d.layer==L)&(d.position=='subj+last')&(d.erasure=='leace')].set_index('item_id')
        single=d[(d.layer==L)&(d.position=='subj')&(d.erasure=='leace')].set_index('item_id')
        simple=joint.condition=='simple'
        if simple.any():
            close(f'overlap_single_edit_layer{L}',joint.loc[simple,'logit_diff'],single.loc[simple,'logit_diff'],1e-5)
        assert (joint.n_edited_tokens==np.where(simple,1,2)).all()
        for seed in range(5):
            random=d[(d.layer==L)&(d.erasure=='norm_random')&(d.seed==seed)].set_index('item_id')
            close(f'joint_norm_layer{L}_seed{seed}',joint.edit_l2,random.loc[joint.index,'edit_l2'],1e-4)
    summary(d).to_csv(out/'joint_summary.csv',index=False)
    checks['per_item_alignment']={'rows':len(d),'passed':not d.duplicated(['layer','position','erasure','seed','item_id']).any()}
    if non_simple:
        r=pd.DataFrame(recovery)
        same=r[(r.erase_layer==r.probe_layer)&(r.position=='subj+last')&(r.condition=='all')]
        checks['joint_same_layer_fresh_probes']={'n':len(same),'min_accuracy':float(same.test_acc.min()),
            'max_accuracy':float(same.test_acc.max()),'passed':bool(len(same)==26 and (same.test_acc==.5).all())}
        q=d[(d.layer==12)&(d.erasure=='leace')].pivot(index='item_id',columns='position',values='logit_diff')
        close('last_layer_joint_equals_last',q['last'],q['subj+last'],1e-5)
    dump(out/'joint_validation.json',checks)
    plot(out)
    dump(out/'joint_metadata.json',dict(model=cfg['model'],revision=REVISION,
        repository_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        device=str(next(model.parameters()).device),dtype='float32',fit='float64 LEACE statistics on unquantized float32 training activations',
        seed=0,random_seeds=list(range(5)),batch_size=batch_size,python=platform.python_version(),
        packages={p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','scikit-learn','concept-erasure']},
        overlap_policy='subject map takes priority; each simple-item physical token edited once',
        source_hashes={p:hash_file(p) for p in ['src/run_joint.py','src/interventions.py','src/run_subject.py','src/run_followups.py','src/probing.py','src/activations.py','data/agreement_template.jsonl']},
        cohort='pp_rc' if non_simple else 'all',n_test=len(test),test_conditions=test.condition.value_counts().to_dict(),
        split_counts=tmpl.split.value_counts().to_dict(),status='complete'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/mechanism'))
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--plot-only',action='store_true')
    parser.add_argument('--non-simple',action='store_true',help='Fit and probe using PP/RC only; no overlapping token roles')
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.plot_only: plot(args.output)
        else: run(args.output,args.batch_size,args.non_simple)


if __name__=='__main__': main()
