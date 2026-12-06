"""Inference-free Phase 1 consolidation of saved scores, directions and figures.

Run after: python -m src.validate_evidence --output results/mechanism/phase1_audit/legacy
Then: python -m src.validate_phase1
No model loading, classifier fitting or model forward passes are performed here.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from .config import ROOT,load_config

OUT=Path('results/mechanism/phase1_audit')


def audit(out):
    checks=[];evidence=[]
    def check(name,condition,detail=''):
        checks.append(dict(check=name,status='PASS' if bool(condition) else 'FAIL',detail=str(detail)))
    def near(name,a,b,atol=2e-6):
        ok=np.allclose(a,b,atol=atol,rtol=1e-6,equal_nan=True)
        error=float(np.nanmax(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float))))
        check(name,ok,f'max_abs={error:.9g}; atol={atol}; rtol=1e-6')
    def trace(experiment,cohort,metric,value,path,selection):
        evidence.append(dict(experiment=experiment,cohort=cohort,metric=metric,value=float(value),source=path,selection=selection))
    def compare(name,actual,saved,keys):
        a=actual.set_index(keys).sort_index();b=saved.set_index(keys).sort_index()
        check(name+' index',a.index.equals(b.index))
        cols=a.select_dtypes(include='number').columns.intersection(b.columns)
        near(name+' numeric columns',a[cols],b[cols])
    def scores(path,keys):
        d=pd.read_csv(path)
        check(path+' unique rows',not d.duplicated(keys+['item_id']).any())
        check(path+' score sign',(d.correct==d.logit_diff.gt(0)).all())
        check(path+' finite',np.isfinite(d[['logit_diff','baseline_logit_diff']]).all().all())
        check(path+' matched baseline',d.groupby('item_id').baseline_logit_diff.nunique().max()==1)
        return d
    from .data import load_data
    data=load_data();template=data[data.source.eq('template')]
    pp=template[template.condition.isin(['pp','rc'])]
    tr=pp[pp.split.eq('train')];te=pp[pp.split.eq('test')]
    check('PP/RC split counts',pp.split.value_counts().to_dict()==dict(train=927,val=192,test=224))
    check('PP/RC congruence × number × structure',te.groupby(['condition','congruent','subject_number']).size().eq(28).all())
    check('held-out seven lemmas',te.subject_lemma.nunique()==7 and not set(te.subject_lemma)&set(tr.subject_lemma))
    # Saved-score summaries only: no inference and no probe training.
    from .erasure_failure import validate,summarize
    f1root=Path('results/mechanism/erasure_failure');f1=validate(pd.read_csv(f1root/'item_scores.csv'),template)
    compare('F1 summaries',summarize(f1),pd.read_csv(f1root/'summary.csv'),['structure','position','layer','congruent'])
    from .run_attention_extension import aggregate,CONDITIONS
    f2root=Path('results/mechanism/attention_extension');f2=scores(str(f2root/'item_scores.csv'),['knockout','layer'])
    a,b=aggregate(f2)
    compare('F2 summaries',a,pd.read_csv(f2root/'summary.csv'),['cohort','knockout','layer'])
    compare('F2 congruence',b,pd.read_csv(f2root/'congruence_summary.csv'),['structure','knockout','layer','congruent'])
    check('F2 complete five × twelve × 238',len(f2)==14280 and f2.groupby(['knockout','layer']).size().eq(238).all())
    last=f2[f2.layer.eq(12)&~f2.knockout.eq('determiner_from')].pivot(index='item_id',columns='knockout',values='logit_diff')
    near('F2 final-block four-way equivalence',last.max(axis=1),last.min(axis=1),0)
    check('F2 simple no-op',np.max(np.abs(f2.loc[f2.condition.eq('simple')&~f2.knockout.eq('determiner_from'),'logit_diff']-f2.loc[f2.condition.eq('simple')&~f2.knockout.eq('determiner_from'),'baseline_logit_diff']))<.005)
    # H1: compare all saved cosines and transfer AUCs against the original activation caches.
    from .run_geometry import _context,meandiff,unit
    cfg,tmpl,split,y,acts=_context();train=split=='train';test=split=='test'
    weights=np.load('results/probe_directions_pythia-160m.npz');md=np.load('results/mechanism/geometry/meandiff_directions.npz')
    directions={kind:{(pos,L):(weights['w_'+pos][L].astype(float) if kind=='logistic' else md[pos][L]) for pos in ['subj','last'] for L in range(13)} for kind in ['logistic','meandiff']}
    cache_diagnostics=[]
    for key,X in acts.items():
        saved=directions['meandiff'][key];replayed=meandiff(X[train],y[train])
        near('H1 train mean direction '+str(key),saved,replayed,1e-5)
        cache_diagnostics.append(dict(position=key[0],layer=key[1],max_coordinate_difference=float(np.abs(saved-replayed).max()),cosine=float(unit(saved)@unit(replayed))))
    pd.DataFrame(cache_diagnostics).to_csv(out/'h1_cache_replay.csv',index=False)
    pairs=pd.read_csv('results/mechanism/geometry/direction_pairs.csv')
    cos=[];aucs=[]
    for r in pairs.itertuples():
        a=(r.pos_a,r.layer_a);b=(r.pos_b,r.layer_b);v=directions[r.direction][a];w=directions[r.direction][b]
        cos.append(unit(v)@unit(w));aucs.append(roc_auc_score(y[test],np.asarray(acts[b][test],float)@v))
    near('H1 all 1352 cosines',cos,pairs.cosine)
    near('H1 all 1352 transfer AUCs',aucs,pairs.transfer_auc)
    pairs.assign(replayed_transfer_auc=aucs,auc_difference=np.asarray(aucs)-pairs.transfer_auc).to_csv(out/'h1_transfer_replay.csv',index=False)
    check('H1 per-cell nulls present',pairs[pairs.direction.eq('meandiff')].null_abs_cosine_q95.notna().all())
    block=pairs[pairs.direction.eq('meandiff')&pairs.pos_a.eq('subj')&pairs.layer_a.between(1,6)&pairs.pos_b.eq('last')&pairs.layer_b.between(7,11)]
    trace('H1','985 train / 238 test','mean_cross_position_cosine',block.cosine.mean(),'results/mechanism/geometry/direction_pairs.csv','meandiff; subj1–6 vs last7–11')
    trace('H1','985 train / 238 test','mean_excess_above_cell_null',(block.cosine-block.null_abs_cosine_q95).mean(),'results/mechanism/geometry/direction_pairs.csv','meandiff; subj1–6 vs last7–11')
    # H2/H3 cached head decomposition and training-only candidate ordering.
    z=dict(np.load('results/mechanism/heads/head_items.npz'));labels=template.set_index('item_id').loc[z['item_id']]
    from .run_heads import gap
    train=labels.split.eq('train').to_numpy();held=labels.split.isin(['val','test']).to_numpy();yy=labels.subject_number.to_numpy()
    ht=gap(z['proj_ref'][train],yy[train]);hh=gap(z['proj_ref'][held],yy[held])
    hs=pd.read_csv('results/mechanism/heads/head_scores.csv')
    near('H2 all training head gaps',[ht[r.layer-1,r.head_index] for r in hs.itertuples()],hs.gap_ref_train)
    near('H2 all exploratory held-out head gaps',[hh[r.layer-1,r.head_index] for r in hs.itertuples()],hs.gap_ref)
    near('H3 all source sums',z['src'].sum(-1),z['proj_ref'],5e-6)
    source_gap=gap(z['src'][held],yy[held])
    from .run_heads import SOURCES
    for j,source_name in enumerate(SOURCES):
        near('H3 source gap '+source_name,[source_gap[r.layer-1,r.head_index,j] for r in hs.itertuples()],hs['gap_from_'+source_name])
    denominator=gap(z['resid_ref'][held],yy[held])[8]
    near('H2 projection ratios',hs.gap_ref/denominator,hs.frac_ref)
    near('H3 all source attention sums',z['attn'].sum(-1),np.ones(z['attn'].shape[:-1]),2e-6)
    check('H2 reference direction layer',json.loads(Path('results/mechanism/heads/heads_metadata.json').read_text())['ref_layer']==8)
    # H4: complete per-case/seed results and paired controls/non-additivity.
    from .run_head_validation import selection,summarize as head_summary,paired_diagnostics
    hroot=Path('results/mechanism/head_validation');h=pd.read_csv(hroot/'item_scores.csv');ranking,sets=selection(hs)
    means=np.load(hroot/'train_means.npz')
    check('H4 means shape and training rows',means['mean'].shape==(12,12,64) and set(means['train_item_ids'])==set(tr.item_id))
    check('H4 train order',ranking['head'].tolist()==pd.read_csv(hroot/'train_ranking.csv')['head'].tolist())
    check('H4 complete unique cases',len(h)==147840 and not h.duplicated(['head_set','selection','seed','method','case_id']).any())
    check('H4 same baseline',h.groupby('recipient_id').baseline_logit_diff.nunique().max()==1)
    check('H4 correctness and finite',(h.correct==h.logit_diff.gt(0)).all() and np.isfinite(h[['logit_diff','baseline_logit_diff','edit_rss_l2']]).all().all())
    err=np.abs(h.margin_loss-(h.baseline_logit_diff-h.logit_diff));bound=np.finfo(np.float32).eps*(h.margin_loss.abs()+h.baseline_logit_diff.abs()+h.logit_diff.abs()+1)
    check('H4 float32 arithmetic',np.all(err<=bound),float(err.max()))
    compare('H4 summaries',head_summary(h),pd.read_csv(hroot/'summary.csv'),['head_set','selection','seed','method','donor_type','structure','recipient_number'])
    scratch_context=tempfile.TemporaryDirectory(prefix='neuro240-audit-');scratch=Path(scratch_context.name)
    pd.read_csv(hroot/'train_ranking.csv').to_csv(scratch/'train_ranking.csv',index=False)
    paired_diagnostics(h,scratch)
    compare('H4 paired contrasts',pd.read_csv(scratch/'paired_contrasts.csv'),pd.read_csv(hroot/'paired_contrasts.csv'),['contrast','head_set','method','structure'])
    headsets=pd.read_csv(hroot/'head_sets.csv');primary=set(tuple(x) for x in json.loads(headsets[headsets.head_set.eq('top_6')&headsets.selection.eq('train_top')].heads.iloc[0]))
    for name,g in headsets.groupby('head_set'):
        ref=json.loads(g[g.selection.eq('train_top')].heads.iloc[0]);counts=sorted(L for L,H in ref)
        for r in g[g.selection.eq('random')].itertuples():
            rand=[tuple(x) for x in json.loads(r.heads)]
            check('H4 layer/count/exclusions '+name+str(r.seed),sorted(L for L,H in rand)==counts and len(rand)==len(set(rand)) and not set(rand)&primary)
    # Source knockouts and conditioned recovery: all paired cells and probe counts.
    from .run_source_recovery import behavior_summary
    root=Path('results/mechanism/source_recovery');source=scores(str(root/'source_items.csv'),['source']);r=scores(str(root/'recovery_items.csv'),['erase_layer','head_set','erased','all_prior'])
    compare('source summaries',behavior_summary(source,['source']),pd.read_csv(root/'source_summary.csv'),['source','structure'])
    compare('conditioned summaries',behavior_summary(r,['erase_layer','head_set','erased','all_prior']),pd.read_csv(root/'recovery_summary.csv'),['erase_layer','head_set','erased','all_prior','structure'])
    jobs=pd.read_csv(root/'head_sets.csv')
    check('conditioned unique complete cells',len(r)==8960 and r.groupby(['erase_layer','head_set','erased','all_prior']).size().eq(224).all())
    for job in jobs.itertuples():check('strict temporal ordering '+str((job.erase_layer,job.head_set,job.all_prior)),all(L>job.erase_layer for L,H in json.loads(job.heads)))
    probes=pd.read_csv(root/'recovery_probes.csv')
    check('fresh probe counts',len(probes)==120 and (probes[['n_train','n_val','n_test']].to_numpy()==[927,192,224]).all())
    check('balanced test number',probes.n_test_0.eq(112).all() and probes.n_test_1.eq(112).all())
    # Reconstruction of each factorial margin contrast, on matched IDs.
    ci=pd.read_csv(root/'recovery_interactions.csv')
    for row in ci.itertuples():
        d=r[r.erase_layer.eq(row.erase_layer)&r.all_prior.eq(row.all_prior)]
        cells={(e,name):d[d.erased.eq(e)&d.head_set.eq(name)].set_index('item_id') for e in [False,True] for name in ['none',row.head_set]}
        index=cells[False,'none'].index
        if row.structure!='pp+rc':index=cells[False,'none'][cells[False,'none'].condition.eq(row.structure)].index
        b,e,a,j=[cells[k].loc[index].logit_diff.to_numpy() for k in [(False,'none'),(True,'none'),(False,row.head_set),(True,row.head_set)]]
        near('conditioned factorial '+str(row.Index),(e-j-b+a).mean(),row.interaction)
    grouped=pd.read_csv(root/'source_group_items.csv');sg=pd.read_csv(root/'source_group_summary.csv')
    for q in sg.itertuples():
        cell=grouped[grouped.split.eq(q.split)&grouped.source.eq(q.source)]
        if q.structure!='pp+rc':cell=cell[cell.condition.eq(q.structure)]
        lm=cell.groupby(['subject_lemma','subject_number']).projection.mean().unstack()
        near('source group projection gap '+str(q.Index),(lm[1]-lm[0]).mean(),q.number_gap)
        if q.split=='test' and q.structure=='pp+rc':trace('source contribution','224 PP/RC','number_gap',q.number_gap,str(root/'source_group_summary.csv'),q.source)
    # Trace headline values to exact rows/columns rather than prose rounding.
    sf=pd.read_csv(f1root/'summary.csv')
    for q in sf[(sf.structure=='pp+rc')&sf.layer.isin([1,7,12])].itertuples():
        for metric in ['accuracy','mean_margin']:trace('F1','224 PP/RC',metric,getattr(q,metric),str(f1root/'summary.csv'),f'{q.position}; L{q.layer}; congruent={q.congruent}')
    s2=pd.read_csv(f2root/'summary.csv')
    for q in s2[s2.layer.isin([1,7])&s2.knockout.isin(['last_from','after_from'])].itertuples():
        for metric in ['accuracy','mean_margin','margin_removed']:trace('F2',q.cohort,metric,getattr(q,metric),str(f2root/'summary.csv'),f'{q.knockout}; L{q.layer}')
    g=pd.read_csv('results/mechanism/geometry/recovery_layer07.csv')
    for q in g[g.layer.isin([8,9,10,11])].itertuples():
        for metric in ['cos_meandiff_rec_vs_orig_last','cos_logistic_rec_vs_orig_last','meandiff_norm_ratio_rec_vs_orig']:trace('H1','238 templates',metric,getattr(q,metric),'results/mechanism/geometry/recovery_layer07.csv',f'L{q.layer}')
    for q in hs.head(6).itertuples():
        for metric in ['gap_ref','gap_ref_train','frac_ref']:trace('H2/H3','416 exploratory; 927 train',metric,getattr(q,metric),'results/mechanism/heads/head_scores.csv',q.head)
    sh=pd.read_csv(hroot/'summary.csv')
    for q in sh[sh.structure.eq('pp+rc')&sh.recipient_number.eq(-1)&sh.selection.eq('train_top')&sh.head_set.isin(['individual_L7H4','top_6'])].itertuples():
        for metric in ['margin_loss','accuracy','flip_rate']:trace('H4','448 paired recipients',metric,getattr(q,metric),str(hroot/'summary.csv'),f'{q.head_set}; {q.method}; {q.donor_type}')
    for q in pd.read_csv(root/'source_summary.csv').query('structure == "pp+rc"').itertuples():
        for metric in ['accuracy','margin_loss']:trace('source','224 PP/RC',metric,getattr(q,metric),str(root/'source_summary.csv'),q.source)
    sr=pd.read_csv(root/'recovery_summary.csv')
    for q in sr[sr.structure.eq('pp+rc')&sr.erased&sr.head_set.isin(['none','late_group','L7H4'])].itertuples():
        for metric in ['accuracy','mean_margin']:trace('conditioned','224 PP/RC',metric,getattr(q,metric),str(root/'recovery_summary.csv'),f'LEACE{q.erase_layer}; {q.head_set}; all_prior={q.all_prior}')
    for q in probes[probes.erased&probes.probe_layer.eq(12)&probes.head_set.isin(['none','late_group','L7H4'])].itertuples():
        for metric in ['test_acc','auc','test_threshold_balanced_acc']:trace('conditioned probe','224 PP/RC',metric,getattr(q,metric),str(root/'recovery_probes.csv'),f'LEACE{q.erase_layer}; {q.head_set}; all_prior={q.all_prior}')
    # New execution provenance; preserve the F1 metadata-only portable-key variant.
    for folder in [f1root,f2root,hroot,root]:
        meta=json.loads((folder/'metadata.json').read_text())
        for path,digest in meta.get('hashes',meta.get('inputs',{})).items():
            current=Path(path).read_bytes();ok=hashlib.sha256(current).hexdigest()==digest
            if not ok and path=='src/erasure_failure.py':
                variant=json.loads((f1root/'metadata.json').read_text())['runner_portability_variant'];old=current.replace(b'str(p.resolve().relative_to(Path.cwd()))',b'str(p)')
                ok=hashlib.sha256(old).hexdigest()==digest==variant['execution_sha256'] and hashlib.sha256(current).hexdigest()==variant['current_sha256']
            check(str(folder)+' '+path+' provenance',ok)
        check(str(folder)+' portable metadata','/Users/' not in (folder/'metadata.json').read_text())
    # Figure and storage inventories include all figures, not just recommended ones.
    # R1 aggregate exports and exact cache provenance.
    residual=Path('results/mechanism/residual_diagnostics')
    rm=pd.read_csv(residual/'summary.csv');rn=pd.read_csv(residual/'item_norms.csv')
    from .residual_diagnostics import moments,align_labels
    rmeta=json.loads((residual/'metadata.json').read_text())
    check('R1 train/val/test counts',rmeta['split_counts']==dict(train=927,val=192,test=224))
    check('R1 unique moment cells',not rm.duplicated(['condition','layer','split','structure']).any())
    check('R1 unique item norms',not rn.duplicated(['condition','layer','item_id']).any())
    check('R1 finite moments',np.isfinite(rm.select_dtypes(include='number')).all().all())
    for cachepath,expected in rmeta['cache_sha256'].items():
        check('R1 cache hash '+cachepath,hashlib.sha256(Path(cachepath).read_bytes()).hexdigest()==expected)
    with np.load('acts/pythia-160m/source_recovery_float32/L7_none_erased1_prior0.npz') as rz:
        aligned=align_labels(pp,rz['item_id']);rx=rz['layer_7']
    for splitname in ['train','val','test']:
        mask=aligned.split.eq(splitname).to_numpy()
        actual,_,_=moments(rx[mask],aligned.subject_number.to_numpy()[mask])
        saved=rm[rm.condition.eq('leace')&rm.layer.eq(7)&rm.split.eq(splitname)&rm.structure.eq('pp+rc')].iloc[0]
        near('R1 layer7 '+splitname+' moments',[actual[k] for k in actual],[saved[k] for k in actual],1e-10)
    trainmean=rm[rm.condition.eq('leace')&rm.layer.eq(7)&rm.split.eq('train')&rm.structure.eq('pp+rc')].iloc[0]
    check('R1 float32 training mean equalization',trainmean.standardized_mean_gap<1e-5,trainmean.standardized_mean_gap)
    trace('R1','224 PP/RC test','layer7_standardized_mean_gap',rm[rm.condition.eq('leace')&rm.layer.eq(7)&rm.split.eq('test')&rm.structure.eq('pp+rc')].standardized_mean_gap.iloc[0],str(residual/'summary.csv'),'leace; layer7; test; pp+rc')
    core={'fig_setup','fig_erasure_failure','fig_attention_extension','fig_attention_congruence','fig_directional_patching','fig_direction_geometry','fig_heads','fig_head_causality'}
    legacy={'results/mechanism/figures/fig_joint.png','results/mechanism/figures/fig_joint_recovery.png','results/followups/figures/fig_attention.png','results/followups/figures/fig_attention_knockout.png','results/figures/fig_main.png'}
    improvements={'fig_erasure_failure':'Split accuracy/margin and ECDF rows across slides; retain cohort/CI caption.',
        'fig_attention_extension':'Use the labeled PP/RC row for 224-item comparisons; crop or enlarge rather than shrink four panels.',
        'fig_heads':'Source label corrected; enlarge head panels and retain exploratory val+test ranking, distinct from train-only H4 selection.',
        'fig_direction_geometry':'Enlarge panels and flag layer-12 mean-difference geometry as unreliable.',
        'fig_direction_summary':'Mean-difference labels and layer-12 shading corrected; enlarge legend/panels for slides, and do not substitute logistic-weight geometry.',
        'fig_conditioned_heads':'Enlarge/split three columns; show AUC/calibrated accuracy alongside default-threshold interpretation.',
        'fig_head_sources':'Retain PP attractor/self overlap and softmax-renormalization caption.',
        'fig_directional_patching':'Retain donor-direction and random-norm-match definitions; enlarge panel labels.',
        'fig_attention_congruence':'Retain signed-margin definition; avoid blind-guessing inference from pooled means.'}
    figures=[]
    for pth in sorted(Path('results').rglob('*.png')):
        with Image.open(pth) as im:width,height=im.size;im.verify()
        check(str(pth)+' PDF pair',pth.with_suffix('.pdf').exists())
        figures.append(dict(png=str(pth),pdf=str(pth.with_suffix('.pdf')),width=width,height=height,png_bytes=pth.stat().st_size,png_sha256=hashlib.sha256(pth.read_bytes()).hexdigest(),pdf_sha256=hashlib.sha256(pth.with_suffix('.pdf').read_bytes()).hexdigest(),
            role='legacy/duplicate' if str(pth) in legacy else 'core candidate' if pth.stem in core else 'supplementary',
            readability='adapt/label before slides' if pth.stem in improvements else 'usable at suitable scale',
            recommendation=improvements.get(pth.stem,'Keep cohort, metric and control definitions with the figure.')))
    pd.DataFrame(figures).to_csv(out/'figure_inventory.csv',index=False)
    artifacts=[]
    for folder in [f1root,f2root,hroot,root,residual]:
        for pth in folder.rglob('*'):
            if pth.is_file():artifacts.append(dict(path=str(pth),bytes=pth.stat().st_size,sha256=hashlib.sha256(pth.read_bytes()).hexdigest()))
    pd.DataFrame(artifacts).to_csv(out/'artifact_inventory.csv',index=False)
    cache_inventory=[]
    actsdir=Path(cfg['acts_dir'])
    for folder in sorted((actsdir/'pythia-160m').iterdir()):
        if folder.is_dir():cache_inventory.append(dict(path=str(folder.relative_to(ROOT)),bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),manifest=(folder/'manifest.json').exists()))
    pd.DataFrame(cache_inventory).to_csv(out/'cache_inventory.csv',index=False)
    check('no tracked activation caches',subprocess.check_output(['git','ls-files','acts'],text=True).strip()=='')
    check('acts and venv ignored',subprocess.run(['git','check-ignore','-q','acts']).returncode==0 and subprocess.run(['git','check-ignore','-q','.venv']).returncode==0)
    needed=['results/mechanism/head_validation/train_means.npz','results/mechanism/heads/head_items.npz','results/mechanism/geometry/meandiff_directions.npz','results/probe_directions_pythia-160m.npz']
    needed += [f'results/mechanism/non_simple/erasers/layer{L:02d}_last_float32fit_leace.npz' for L in [6,7]]
    for path in needed:check('required artifact '+path,Path(path).exists())
    for path in [Path('docs/plan.md'),Path('results/README.md'),out/'NOTES.md']:
        if not path.exists():continue
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if not link.startswith(('http','#')):check(str(path)+' link '+link,(path.parent/link.split('#')[0]).exists())
    legacy_path=out/'legacy/evidence_validation.json'
    if legacy_path.exists():check('legacy evidence validator',json.loads(legacy_path.read_text())['status']=='PASS')
    pd.DataFrame(evidence).to_csv(out/'evidence.csv',index=False)
    failures=[x for x in checks if x['status']=='FAIL']
    h1_replay_only=bool(failures) and all(x['check'].startswith('H1 train mean direction') or x['check']=='H1 all 1352 transfer AUCs' for x in failures)
    result=dict(status=('PARTIAL' if h1_replay_only else 'FAIL') if failures else 'PASS',scope='Saved Phase 1 numerical/traceability and inventory checks; no inference or classifier fitting',
        n_checks=len(checks),n_strict_failures=len(failures),h1_cache_replay_only=h1_replay_only,n_evidence=len(evidence),n_figures=len(figures),checks=checks,
        scientific_limits=['No unique recovery circuit established.','Default-threshold chance accuracy is not complete information erasure.','Historical H1/H2 metadata omit full execution manifests; current verification is saved-output consistency, not a bitwise rerun claim.'],
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','torch']},
        source_snapshot={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path('src').glob('*.py'))},
        auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"{result['status']}: {len(checks)} checks, {len(evidence)} evidence values, {len(figures)} figures")
    for c in checks:
        if c['status']=='FAIL':print(c)
    if result['status']=='FAIL':raise AssertionError('Phase 1 consolidation checks failed')


if __name__=='__main__':
    import os
    from threadpoolctl import threadpool_limits
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();os.chdir(ROOT);a.output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=4):audit(a.output)
