"""Inference-free consistency audit of saved agreement experiments."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .config import ROOT


def executable_digest(path):
    """AST fingerprint excluding docstrings/comments, without rewriting archived hashes."""
    tree=ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body=node.body[1:]
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


def rendering_digest(source,excluded):
    """Fingerprint every module statement except named, reviewed rendering helpers."""
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if not (isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in excluded)]
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


def rendering_variant_matches(path,execution_hash,current,manifest):
    """Verify archived bytes plus unchanged non-rendering code; never rewrite run hashes."""
    import subprocess
    for row in manifest.get('rendering_variants',[]):
        if row['path']!=path or row['execution_sha256']!=execution_hash or row['source_sha256']!=current:continue
        try:old=subprocess.check_output(['git','show',row['archive_commit']+':'+path],stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:return False
        if hashlib.sha256(old).hexdigest()!=execution_hash:return False
        a=rendering_digest(old,row['reviewed_rendering_functions'])
        b=rendering_digest(Path(path).read_text(),row['reviewed_rendering_functions'])
        return a==b==row['non_rendering_ast_sha256']
    return False


def source_matches(path,execution_hash):
    """Require exact bytes or explicitly verified documentation/rendering-only variants."""
    current=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if current==execution_hash:return True
    manifest=ROOT/'results/source_provenance.json'
    if not manifest.exists():return False
    entries=json.loads(manifest.read_text())
    if rendering_variant_matches(path,execution_hash,current,entries):return True
    for row in entries.get('sources',[]):
        if row['path']==path and row['execution_sha256']==execution_hash and row['source_sha256']==current:
            return executable_digest(path)==row['executable_ast_sha256']
    return False


def audit(output):
    os.chdir(ROOT);checks=[];evidence=[]
    def check(name,ok,detail=''):
        checks.append(dict(check=name,status='PASS' if bool(ok) else 'FAIL',detail=detail))
    def near(name,a,b,tol=2e-6):
        error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        check(name,np.isfinite(error) and error<=tol,f'max abs error={error:.9g}; tolerance={tol}')
    def read(path):return pd.read_csv(path)
    def record(experiment,cohort,metric,value,source,selection):
        evidence.append(dict(experiment=experiment,cohort=cohort,metric=metric,value=float(value),source=source,selection=selection))
    def behavioral(items_path,summary_path,keys,method=None):
        d=read(items_path);s=read(summary_path)
        check(items_path+': unique rows',not d.duplicated(keys+['seed','item_id']).any())
        near(items_path+': correctness',d.correct.astype(float),(d.logit_diff>0).astype(float))
        check(items_path+': finite',np.isfinite(d[['logit_diff','baseline_logit_diff','edit_l2']]).all().all())
        check(items_path+': matched baseline',d.groupby('item_id').baseline_logit_diff.nunique().eq(1).all())
        for row in s.itertuples():
            g=d
            for k in keys:g=g[g[k]==getattr(row,k)]
            if row.condition in ['congruent','incongruent']:g=g[g.congruent==(row.condition=='congruent')]
            elif row.condition!='all':g=g[g.condition==row.condition]
            actual=g.groupby('item_id').logit_diff.mean()
            near(f'{summary_path}:{tuple(getattr(row,k) for k in keys)}:{row.condition}: accuracy',g.correct.mean(),row.acc)
            near(f'{summary_path}:{tuple(getattr(row,k) for k in keys)}:{row.condition}: effect',1-actual.mean()/g.groupby('item_id').baseline_logit_diff.first().mean(),row.effect)
            check(summary_path+': n',len(actual)==row.n)
        return d,s
    original='results/interventions/'
    b=read(original+'baseline_scores.csv');check('original cohort',len(b)==238 and b.item_id.is_unique)
    record('baseline','238 templates','accuracy',b.correct.mean(),original+'baseline_scores.csv','all')
    record('baseline','238 templates','mean_margin',b.logit_diff.mean(),original+'baseline_scores.csv','all')
    a=read(original+'causal_item_scores.csv');check('original causal cells',len(a)==22848 and not a.duplicated(['layer','erasure','seed','item_id']).any())
    near('original matched baseline',a.baseline_logit_diff,a.item_id.map(b.set_index('item_id').logit_diff))
    e1,s1=behavioral('results/mechanism/subject_item_scores.csv','results/mechanism/subject_summary.csv',['layer','position','erasure'])
    e2,s2=behavioral('results/mechanism/non_simple/joint_item_scores.csv','results/mechanism/non_simple/joint_summary.csv',['layer','position','erasure'])
    _,_=behavioral('results/mechanism/joint_item_scores.csv','results/mechanism/joint_summary.csv',['layer','position','erasure'])
    e2b,s2b=behavioral('results/mechanism/all_tokens/all_token_item_scores.csv','results/mechanism/all_tokens/all_token_summary.csv',['layer','method'])
    for L,pos in [(1,'subj'),(7,'subj'),(7,'last'),(12,'last')]:
        q=s1[(s1.layer==L)&(s1.position==pos)&(s1.erasure=='leace')&(s1.condition=='all')].iloc[0]
        for metric in ['acc','effect']:record('E1','238 templates',metric,q[metric],'results/mechanism/subject_summary.csv',f'L{L}; {pos}; leace; all')
    for L in [1,6,7,9,12]:
        for pos in ['subj','last','subj+last']:
            q=s2[(s2.layer==L)&(s2.position==pos)&(s2.erasure=='leace')&(s2.condition=='all')].iloc[0]
            for metric in ['acc','effect']:record('E2a','224 PP/RC',metric,q[metric],'results/mechanism/non_simple/joint_summary.csv',f'L{L}; {pos}; leace; all')
    for q in s2b[s2b.condition=='all'].itertuples():
        for metric in ['acc','effect']:record('E2b','223 supported PP/RC',metric,getattr(q,metric),'results/mechanism/all_tokens/all_token_summary.csv',f'L{q.layer}; {q.method}; all')
    cohort=read('results/mechanism/all_tokens/cohort.csv')
    check('E2b split counts',cohort.split.value_counts().to_dict()==dict(train=904,val=191,test=223))
    for file,state,n in [('position_probes.csv','erased',162),('multi_position_probes.csv','erased',24)]:
        t=read('results/mechanism/all_tokens/'+file);q=t[t.state==state]
        check('E2b '+file+' default probe',len(q)==n and q.balanced_acc.eq(.5).all())
    # Last-token follow-up: summary recomputation, paired per-item seeds, complete window inventory.
    sweep=read('results/followups/sweep_item_scores.csv');ss=read('results/followups/sweep_summary.csv')
    check('Last-token follow-up sweep unique',len(sweep)==32606 and not sweep.duplicated(['layer','erasure','seed','item_id']).any())
    for r in ss.itertuples():
        q=sweep[(sweep.layer==r.layer)&(sweep.erasure==r.erasure)]
        near('Last-token follow-up sweep accuracy',q.correct.mean(),r.acc)
        near('Last-token follow-up sweep effect',1-q.logit_diff.mean()/q.baseline_logit_diff.mean(),r.effect)
    for method in ['norm_random','norm_random_data']:
        q=ss[ss.erasure==method]
        record('B3','238 templates','max_mean_margin_removal',q.effect.max(),'results/followups/sweep_summary.csv',method)
        record('B3','238 templates','min_mean_accuracy',q.acc.min(),'results/followups/sweep_summary.csv',method)
    w=read('results/followups/window_effects.csv');wr=read('results/followups/window_recovery.csv')
    expected={(i,j) for i in range(1,13) for j in range(i,13)}
    check('E3 complete window inventory',len(w)==156 and set(zip(w.start,w.end))==expected and len(wr)==78)
    check('E3 default post-erasure probe',wr.acc_after.eq(.5).all())
    for start,end in [(1,6),(1,12),(12,12)]:
        q=w[(w.start==start)&(w.end==end)&(w.erasure=='leace')].iloc[0]
        for metric in ['acc','effect']:record('E3','238 templates',metric,q[metric],'results/followups/window_effects.csv',f'[{start},{end}]; leace')
    ed=read('results/followups/error_direction_effects.csv')
    from .data import load_data
    from .config import load_config
    data=load_data(load_config()['data_dir']);template=data[data.source=='template']
    check('original split counts',template.split.value_counts().to_dict()==dict(train=985,val=204,test=238))
    nouns=[set(template.loc[template.split==x,'subject_lemma']) for x in ['train','val','test']]
    check('noun split disjointness',all(not nouns[i]&nouns[j] for i in range(3) for j in range(i)))
    spans=read('results/mechanism/token_spans.csv')
    check('subject/last overlap only simple',((spans.subject_last==spans['last'])==(spans.condition=='simple')).all())
    check('multi-subtoken subject inventory',sum(len(json.loads(x))>1 for x in spans.subject_tokens)==17)
    original_summary=read('results/interventions/causal_method_summary.csv')
    for row in original_summary.itertuples():
        q=a[(a.layer==row.layer)&(a.erasure==row.erasure)]
        near('original method accuracy',q.correct.mean(),row.acc)
        near('original method effect',1-q.logit_diff.mean()/q.baseline_logit_diff.mean(),row.effect)
    joined=a.merge(data[['item_id','attractor_number']],on='item_id',validate='many_to_one')
    joined['plural_preference']=(2*joined.subject_number-1)*joined.logit_diff
    collapsed=joined.groupby(['layer','erasure','item_id','subject_lemma','subject_number','attractor_number'],dropna=False).plural_preference.mean().reset_index()
    for (L,method),q in collapsed[collapsed.attractor_number.notna()].groupby(['layer','erasure']):
        X=np.column_stack([np.ones(len(q)),2*q.subject_number-1,2*q.attractor_number-1])
        coeff=np.linalg.lstsq(X,q.plural_preference.to_numpy(),rcond=None)[0]*[1,2,2]
        for value,name in zip(coeff,['bias','subject','attractor']):
            saved=ed[(ed.layer==L)&(ed.erasure==method)&(ed.effect==name)].logits.iloc[0]
            near('B1 '+name,value,saved)
    for r in ed[(ed.layer.isin([7,12]))&(ed.erasure.isin(['none','leace']))].itertuples():
        record('B1','224 PP/RC subset; full-cohort eraser',r.effect,r.logits,'results/followups/error_direction_effects.csv',f'L{r.layer}; {r.erasure}')
    co=read('results/followups/collateral.csv');cs=read('results/followups/collateral_seeds.csv')
    recomputed=cs.groupby(['layer','erasure'])[['kl_full','kl_other','verb_mass','d_good','d_bad','top1_other_same']].mean()
    near('B2 seed summaries',co.set_index(['layer','erasure']).sort_index()[recomputed.columns],recomputed.sort_index())
    for r in co[(co.erasure=='leace')&co.layer.isin([7,12])].itertuples():
        for metric in ['kl_other','d_good','d_bad']:record('B2','238 templates',metric,getattr(r,metric),'results/followups/collateral.csv',f'L{r.layer}; leace')
    recovery=read('results/followups/downstream_reprobe_all.csv')
    check('B4 complete triangular readouts',len(recovery)==273 and not recovery.duplicated(['erase_layer','erasure','probe_layer']).any())
    for r in recovery[(recovery.erase_layer==7)&(recovery.erasure=='leace')].itertuples():
        record('B4','238 templates','test_acc',r.test_acc,'results/followups/downstream_reprobe_all.csv',f'erase7; probe{r.probe_layer}; leace')
    ak=read('results/followups/attention_knockout.csv')
    for r in ak[(ak.key=='subj')&((ak.knockout=='last_all')|((ak.knockout=='after_from')&ak.layer.isin([1,7,8])))].itertuples():
        for metric in ['acc','effect']:record('E5 standalone','238 templates',metric,getattr(r,metric),'results/followups/attention_knockout.csv',f'{r.knockout}; start{r.layer}; subject')
    # Patching and new joint experiments: recompute all summaries without inference.
    from .run_patching import pair_controls,summarize as patch_summary
    from .run_recovery_attention import summaries as recovery_summaries
    from .run_directional_patching import summarize as direction_summary
    def compare_frame(name,actual,saved,keys):
        actual=actual.set_index(keys).sort_index();saved=saved.set_index(keys).sort_index()
        check(name+': index',actual.index.equals(saved.index))
        columns=[c for c in actual.select_dtypes(include='number').columns if c in saved]
        check(name+': all numeric summaries',np.allclose(actual[columns],saved[columns],atol=2e-6,rtol=1e-6,equal_nan=True))
    patch=read('results/mechanism/patching/patch_item_scores.csv')
    check('E4 unique complete cases',len(patch)==49504 and not patch.duplicated(['layer','position','case_id']).any())
    compare_frame('E4 summary',patch_summary(pair_controls(patch)),read('results/mechanism/patching/patch_summary.csv'),['layer','position','condition','recipient_number'])
    for folder,prefix in [('patching','patch'),('recovery_attention','recovery_attention'),('directional_patching','directional')]:
        p=Path('results/mechanism')/folder;meta=json.loads((p/f'{prefix}_metadata.json').read_text())
        for section in ['source_hashes','input_hashes','eraser_hashes']:
            for f,h in meta.get(section,{}).items():check(str(p)+': '+f+' source provenance',source_matches(f,h),
                    'Exact archived byte hash' if hashlib.sha256(Path(f).read_bytes()).hexdigest()==h else ('Verified documentation/rendering-only variant; archived execution bytes preserved' if source_matches(f,h) else 'Byte hash differs and no verified source variant matches'))
        v=json.loads((p/f'{prefix}_validation.json').read_text());check(str(p)+': saved numerical checks',all(x['passed'] for x in v.values()),str(len(v)))
    d=read('results/mechanism/recovery_attention/recovery_attention_items.csv');actual,_,contrasts=recovery_summaries(d)
    check('E5 joint unique complete',len(d)==16128 and not d.duplicated(['erase_layer','erase_mode','knockout','item_id']).any())
    compare_frame('E5 summary',actual,read('results/mechanism/recovery_attention/recovery_attention_summary.csv'),['erase_layer','erase_mode','knockout','condition'])
    compare_frame('E5 interactions',contrasts,read('results/mechanism/recovery_attention/recovery_attention_contrasts.csv'),['erase_layer','erase_mode','knockout','condition'])
    z=d[d.knockout=='all_prior'].pivot(index=['erase_layer','item_id'],columns='erase_mode',values='logit_diff')
    near('E5 all-prior last/joint isolation',z['last'],z.joint)
    directional=read('results/mechanism/directional_patching/directional_item_scores.csv')
    check('E6 unique complete',len(directional)==91392 and not directional.duplicated(['layer','position','method','seed','case_id']).any())
    actual,_,_,ratios=direction_summary(directional)
    compare_frame('E6 summary',actual,read('results/mechanism/directional_patching/directional_summary.csv'),['layer','position','method','condition','recipient_number'])
    compare_frame('E6 ratios',ratios,read('results/mechanism/directional_patching/directional_effect_ratios.csv'),['layer','position','condition','method'])
    for experiment,file,selector in [('E4','patching/patch_summary.csv',lambda d:(d.condition=='pp_rc')&(d.recipient_number==-1)&d.layer.isin([6,7,9])),
        ('E6','directional_patching/directional_summary.csv',lambda d:(d.condition=='pp_rc')&(d.recipient_number==-1)&d.layer.isin([4,7,9]))]:
        q=read('results/mechanism/'+file);q=q[selector(q)]
        for r in q.itertuples():
            method=getattr(r,'method','opposite_number')
            for metric in (['opposite_margin_loss','opposite_flip_given_correct'] if experiment=='E4' else ['margin_loss','flip_given_correct']):
                record(experiment,'448 paired PP/RC recipients',metric,getattr(r,metric),'results/mechanism/'+file,f'L{r.layer}; {r.position}; {method}; pp_rc')
    for r in contrasts[(contrasts.condition=='pp_rc')&(contrasts.erase_layer==7)&(contrasts.erase_mode=='last')].itertuples():
        for metric in ['interaction','ci_low','ci_high']:record('E5 joint','224 PP/RC',metric,getattr(r,metric),'results/mechanism/recovery_attention/recovery_attention_contrasts.csv',f'L7; last; {r.knockout}')
    from .factorial import interactions,summarize as factorial_summary
    fs=factorial_summary(interactions(e2))
    compare_frame('E2a factorial and intervals',fs,read('results/mechanism/non_simple/factorial_summary.csv'),['layer','condition'])
    # Original exported probe evaluation on the new paired cohort; no refitting.
    pool=read('results/mechanism/patching/prefix_pool.csv')
    paired_base=read('results/mechanism/patching/baseline_scores.csv');paired_base=paired_base[paired_base.condition!='simple']
    z=np.load('results/probe_directions_pythia-160m.npz')
    for pos in ['subj','last']:
        acts=np.load(f"{load_config()['acts_dir']}/pythia-160m/patching_float32/{pos}.npy",mmap_mode='r')
        for L in [1,4,6,7,9,12]:
            w=z['w_'+pos][L];bias=z['b_'+pos][L]
            score=acts[L,paired_base.recipient_prefix_id]@w+bias
            record('E6 baseline probe','448 paired PP/RC recipients','probe_accuracy',((score>0)==paired_base.recipient_number).mean(),
                'results/probe_directions_pythia-160m.npz',f'L{L}; {pos}; raw X@w+b>0; unquantized patch cache')
    for p in Path('results/mechanism').glob('**/*validation.json'):
        if p.name=='evidence_validation.json':continue
        v=json.loads(p.read_text());entries=[x for x in v.values() if isinstance(x,dict) and 'passed' in x]
        if entries:check(str(p)+': archived checks',all(x['passed'] for x in entries),str(len(entries)))
    from PIL import Image
    figures=[]
    for p in sorted(Path('results').glob('**/*.png')):
        with Image.open(p) as im:im.verify()
        check(str(p)+': PDF companion',p.with_suffix('.pdf').exists())
        figures.append(str(p))
    for p in [Path('README.md'),Path('results/README.md'),*Path('docs').glob('*.md'),Path('results/mechanism/EVIDENCE.md'),Path('results/mechanism/VALIDATION.md'),Path('results/followups/NOTES.md'),*Path('results/mechanism').glob('**/NOTES.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if not link.startswith(('http','#')):check(str(p)+': '+link,(p.parent/link.split('#')[0]).exists())
    historical=[]
    for p in [Path('results/mechanism/subject_metadata.json'),Path('results/mechanism/joint_metadata.json'),Path('results/mechanism/non_simple/joint_metadata.json'),Path('results/mechanism/all_tokens/all_token_metadata.json')]:
        meta=json.loads(p.read_text())
        for f,h in meta.get('source_hashes',{}).items():
            if Path(f).exists() and not source_matches(f,h):
                historical.append(dict(metadata=str(p),source=f,status='PARTIAL',reason='Current source differs from archived execution hash; saved results are not a bitwise rerun claim.'))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(evidence).to_csv(output/'evidence_summary.csv',index=False)
    result=dict(status='PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',
        scope='Saved-output consistency, source provenance and documentation links',
        n_checks=len(checks),checks=checks,figures=figures,historical_source_differences=historical,
        scientific_status={'complete_information_removal':'PARTIAL','unique_recovery_pathway':'UNVERIFIED','exclusive_probe_causal_share':'UNVERIFIED'},
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Historical window/attention/collateral per-item outputs are not all saved; the new F2 extension independently supplies per-item attention results, while original window/collateral claims remain aggregate-only.',
            'Historical source hashes may describe earlier implementations; this audit verifies current E4/E5-joint/E6 recorded sources, not bitwise reproduction of every historical run.',
            'Scientific erasure and mechanism claims remain qualified; numerical consistency is not proof of complete information removal.'])
    (output/'evidence_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"{result['status']}: {len(checks)} checks; {len(evidence)} evidence values; {len(figures)} figures")
    for c in checks:
        if c['status']=='FAIL':print('FAIL:',c)
    if result['status']!='PASS':raise AssertionError('Evidence validation failed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'results/mechanism');a=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):audit(a.output)
if __name__=='__main__':main()
