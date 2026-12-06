"""Cache-only provenance and scientific-sensitivity audit of H1.

Run: python -m src.audit_h1_cache
Never loads a language model or regenerates activations.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from .run_geometry import _context, meandiff, unit, keys, N_PERM

OUT = Path('results/mechanism/phase1_audit/h1_provenance')
HISTORY = '25fc4a0'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory=[]
    for p in sorted(Path('acts').rglob('*')):
        if p.suffix not in ['.npy','.npz','.json']:
            continue
        st=p.stat();row=dict(path=str(p),bytes=st.st_size,sha256=sha(p.read_bytes()),mtime_utc=utc(st.st_mtime),
                            filesystem_birth_utc=utc(st.st_birthtime) if hasattr(st,'st_birthtime') else None)
        if p.suffix=='.npy':
            a=np.load(p,mmap_mode='r');row.update(dtype=str(a.dtype),shape=str(a.shape))
        elif p.suffix=='.npz':
            with np.load(p) as z:
                row.update(dtype=json.dumps({k:str(z[k].dtype) for k in z.files}),
                           shape=json.dumps({k:list(z[k].shape) for k in z.files}))
        inventory.append(row)
    pd.DataFrame(inventory).to_csv(OUT/'cache_inventory.csv',index=False)
    paths=['src/run_geometry.py','src/activations.py','data/agreement_template.jsonl',
           'results/probe_directions_pythia-160m.npz','results/mechanism/geometry/meandiff_directions.npz',
           'results/mechanism/geometry/direction_pairs.csv','results/mechanism/geometry/static_metadata.json',
           'results/mechanism/geometry/recovery_layer07.csv','results/mechanism/geometry/recovery_layer07_metadata.json']
    history=[]
    for path in paths:
        old=subprocess.check_output(['git','show',f'{HISTORY}:{path}'])
        current=Path(path).read_bytes()
        history.append(dict(path=path,historical_sha256=sha(old),current_sha256=sha(current),byte_identical=old==current))
    pd.DataFrame(history).to_csv(OUT/'historical_files.csv',index=False)
    log=subprocess.check_output(['git','log','--all','--format=%H %aI %s','--','src/run_geometry.py','src/activations.py'],text=True)
    (OUT/'source_history.txt').write_text(log)
    cfg,df,split,y,acts=_context();tr=split=='train';te=split=='test';ks=keys()
    oldmeans=np.load('results/mechanism/geometry/meandiff_directions.npz')
    probes=np.load('results/probe_directions_pythia-160m.npz')
    current={k:meandiff(acts[k][tr],y[tr]) for k in ks}
    old={k:oldmeans[k[0]][k[1]] for k in ks}
    saved=pd.read_csv('results/mechanism/geometry/direction_pairs.csv')
    rows=[]
    for r in saved.itertuples():
        a=(r.pos_a,r.layer_a);b=(r.pos_b,r.layer_b)
        wa=current[a] if r.direction=='meandiff' else probes[f'w_{a[0]}'][a[1]].astype(float)
        wb=current[b] if r.direction=='meandiff' else probes[f'w_{b[0]}'][b[1]].astype(float)
        cosine=float(unit(wa)@unit(wb));auc=float(roc_auc_score(y[te],acts[b][te].astype(float)@wa))
        rows.append(dict(direction=r.direction,pos_a=r.pos_a,layer_a=r.layer_a,pos_b=r.pos_b,layer_b=r.layer_b,
                         saved_cosine=r.cosine,current_cosine=cosine,cosine_difference=cosine-r.cosine,
                         saved_auc=r.transfer_auc,current_auc=auc,auc_difference=auc-r.transfer_auc))
    pairs=pd.DataFrame(rows)
    # Recompute the original 200 shared label permutations on the current caches.
    # Matrix multiplication evaluates the same class-mean estimator in float64.
    yy=y[tr];rng=np.random.default_rng(0)
    permutations=np.stack([rng.permutation(yy) for _ in range(N_PERM)])
    weights=(permutations==1)/np.sum(yy==1)-(permutations==0)/np.sum(yy==0)
    perm_dirs=np.stack([weights@acts[k][tr].astype(float) for k in ks],axis=1)
    normalized=perm_dirs/np.linalg.norm(perm_dirs,axis=-1,keepdims=True)
    null=np.einsum('pkd,pjd->pkj',normalized,normalized)
    null_q95=np.quantile(np.abs(null),.95,axis=0)
    null_rows=[]
    for i,a in enumerate(ks):
        for j,b in enumerate(ks):
            null_rows.append(dict(pos_a=a[0],layer_a=a[1],pos_b=b[0],layer_b=b[1],current_null_q95=null_q95[i,j]))
    pairs=pairs.merge(pd.DataFrame(null_rows),on=['pos_a','layer_a','pos_b','layer_b'])
    pairs=pairs.merge(saved[['direction','pos_a','layer_a','pos_b','layer_b','null_abs_cosine_q95']],on=['direction','pos_a','layer_a','pos_b','layer_b'])
    pairs.to_csv(OUT/'current_cache_direction_pairs.csv',index=False)
    selected=pairs[pairs.direction.eq('meandiff')&pairs.pos_a.eq('subj')&pairs.layer_a.between(1,6)&pairs.pos_b.eq('last')&pairs.layer_b.between(7,11)]
    conclusions=[dict(metric='early_subject_vs_late_last_mean_cosine',saved=selected.saved_cosine.mean(),current=selected.current_cosine.mean()),
                 dict(metric='early_subject_vs_late_last_mean_excess_above_null',saved=(selected.saved_cosine-selected.null_abs_cosine_q95).mean(),current=(selected.current_cosine-selected.current_null_q95).mean()),
                 dict(metric='early_subject_to_late_last_mean_transfer_auc',saved=selected.saved_auc.mean(),current=selected.current_auc.mean())]
    rec=pd.read_csv('results/mechanism/geometry/recovery_layer07.csv')
    # Recovery states/weights were not exported. Only denominator sensitivity is testable.
    sensitivity=[]
    for r in rec.itertuples():
        k=('last',r.layer)
        implied_rec_norm=r.meandiff_norm_ratio_rec_vs_orig*np.linalg.norm(old[k])
        delta=np.linalg.norm(unit(current[k])-unit(old[k]))
        sensitivity.append(dict(layer=r.layer,saved_norm_ratio=r.meandiff_norm_ratio_rec_vs_orig,
                                current_denominator_norm_ratio=implied_rec_norm/np.linalg.norm(current[k]),
                                recovered_cosine_change_upper_bound=delta,
                                scope='Fixed unavailable recovered vector; denominator/reference sensitivity only'))
    pd.DataFrame(sensitivity).to_csv(OUT/'recovery_reference_sensitivity.csv',index=False)
    pd.DataFrame(conclusions).to_csv(OUT/'scientific_conclusions.csv',index=False)
    failures=json.loads(Path('results/mechanism/phase1_audit/audit.json').read_text())['checks']
    failed=[r for r in failures if r['status']=='FAIL']
    (OUT/'strict_failures.json').write_text(json.dumps(failed,indent=2)+'\n')
    from .validate_evidence import rendering_digest
    archived=subprocess.check_output(['git','show',f'{HISTORY}:src/run_geometry.py'])
    current_source=Path('src/run_geometry.py').read_bytes()
    computation_identical=rendering_digest(archived,['plot'])==rendering_digest(current_source,['plot'])
    existing=pd.read_csv('results/mechanism/phase1_audit/h1_transfer_replay.csv')
    fixed_rows=[]
    for column in ['direction','pos_a','pos_b','layer_b']:
        for key,g in existing.groupby(column):
            bad=g.auc_difference.abs()>(2e-6+1e-6*g.transfer_auc.abs())
            fixed_rows.append(dict(grouping=column,value=key,n=len(g),strict_auc_mismatches=int(bad.sum()),max_auc_difference=g.auc_difference.abs().max()))
    pd.DataFrame(fixed_rows).to_csv(OUT/'saved_direction_failure_distribution.csv',index=False)
    precision=[]
    for k in ks:
        x=acts[k][tr];yy=y[tr]
        for dtype in [np.float16,np.float32,np.float64]:
            cast=x.astype(dtype);v=cast[yy==1].mean(0)-cast[yy==0].mean(0)
            precision.append(dict(position=k[0],layer=k[1],accumulation_dtype=np.dtype(dtype).name,
                                  max_difference_from_saved=float(np.max(np.abs(v-old[k])))))
    pd.DataFrame(precision).to_csv(OUT/'mean_accumulation_sensitivity.csv',index=False)
    groups=[]
    for column in ['direction','pos_a','pos_b','layer_a','layer_b']:
        for key,g in pairs.groupby(column):
            d=np.abs(g.auc_difference)
            # Match the existing audit's allclose bound, not just its absolute component.
            bad=d>(2e-6+1e-6*np.abs(g.saved_auc))
            groups.append(dict(grouping=column,value=key,n=len(g),strict_auc_mismatches=int(bad.sum()),max_auc_difference=d.max()))
    pd.DataFrame(groups).to_csv(OUT/'auc_failure_distribution.csv',index=False)
    # Compare later clean float32 cache to original quantized last states on matched rows.
    with np.load('acts/pythia-160m/source_recovery_float32/L7_none_erased0_prior0.npz') as z:
        indices=df.reset_index(drop=True).reset_index().set_index('item_id').loc[z['item_id']]['index'].to_numpy()
        partial=[]
        for L in [7,8,12]:
            fresh=z[f'layer_{L}'];quant=acts[('last',L)][indices]
            partial.append(dict(layer=L,n=len(indices),max_float32_vs_template_abs=float(np.abs(fresh-quant).max()),
                                float16_equal_fraction=float(np.mean(fresh.astype(np.float16)==quant.astype(np.float16))),
                                same_cohort=False,scope='1343 PP/RC subset; not the complete 1427-row H1 input'))
    pd.DataFrame(partial).to_csv(OUT/'float32_subset_comparison.csv',index=False)
    report=dict(scope='Static H1 replay and recovery reference sensitivity; no inference or new classifier fitting',
                original_runner_commit=subprocess.check_output(['git','rev-parse',HISTORY],text=True).strip(),
                current_source_sha256=sha(Path(__file__).read_bytes()),
                archived_vs_current_nonplot_ast_identical=computation_identical,
                saved_direction_replay_auc_mismatches=int((existing.auc_difference.abs()>(2e-6+1e-6*existing.transfer_auc.abs())).sum()),
                saved_direction_replay_max_auc_difference=float(existing.auc_difference.abs().max()),
                minimum_saved_vs_current_mean_direction_cosine=min(float(unit(old[k])@unit(current[k])) for k in ks),
                max_pairwise_cosine_difference=float(pairs.cosine_difference.abs().max()),
                max_auc_difference=float(pairs.auc_difference.abs().max()),
                auc_entries_above_original_tolerance=int((pairs.auc_difference.abs()>(2e-6+1e-6*pairs.saved_auc.abs())).sum()),
                original_execution_cache_hashes_available=False,
                historical_full_float32_or_recovery_cache_found=False,
                caveat='Filesystem birth/mtime are not authenticated generation times; hashes inventory current bytes only.',
                versions=dict(numpy=np.__version__,pandas=pd.__version__),seed=0,n_perm=N_PERM)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));print(pd.DataFrame(conclusions).to_string(index=False));print(pd.DataFrame(sensitivity).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=4):
        run()
