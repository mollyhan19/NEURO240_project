"""Inference-free validation of the completed R4 outputs and conditional caches."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .run_recovered_patching import OUT,CACHE,ERASER,SOURCES,sha


def audit(results=OUT,cache_dir=None,output=None):
    out=Path(results);meta=json.loads((out/'complete.json').read_text());pilot=json.loads((out/'pilot_complete.json').read_text())
    paths=out/'reproduction_paths.json'
    recorded=json.loads(paths.read_text()).get('cache_dir') if paths.exists() else None
    cache=Path(cache_dir if cache_dir is not None else recorded if recorded is not None else CACHE)
    if recorded is not None and cache_dir is not None and Path(recorded).resolve()!=cache.resolve():raise ValueError('Requested cache differs from rerun record')
    assert meta['checks_passed'] and pilot['checks_passed'] and pilot['layers']==[8]
    for f,h in meta['source_hashes'].items():assert sha(f)==h,f
    assert sha(ERASER)==meta['eraser_sha256'] and sha(cache/'manifest.json')==meta['cache_manifest_sha256']
    for f,h in meta['input_hashes'].items():assert sha(f)==h,f
    manifest=json.loads((cache/'manifest.json').read_text())
    for f,h in manifest['files'].items():assert sha(cache/f)==h,f
    items=pd.read_csv(out/'item_scores.csv');base=pd.read_csv(out/'baseline_scores.csv').set_index('recipient_id')
    assert len(base)==448 and len(items)==60928
    assert not items.duplicated(['layer','direction_type','method','seed','case_id']).any()
    assert set(items.layer)=={8,9,10,11} and set(items.direction_type)=={'logistic','classmean'}
    np.testing.assert_allclose(items.baseline_logit_diff,base.loc[items.recipient_id].logit_diff,atol=1e-12)
    # Scores and subtraction were computed in float32. CSV shortest decimals
    # round-trip that dtype, not an exact float64 subtraction of printed decimals.
    np.testing.assert_array_equal(items.margin_loss.to_numpy(np.float32),
        items.baseline_logit_diff.to_numpy(np.float32)-items.logit_diff.to_numpy(np.float32))
    np.testing.assert_array_equal(items.flip_from_baseline,items.baseline_correct&(items.logit_diff<0))
    weights=np.load(out/'recovered_directions.npz');pooled=np.load(cache/'pool.npz');checks=[]
    for (L,direction,method,seed),g in items.groupby(['layer','direction_type','method','seed']):
        assert len(g)==(448 if method=='norm_random' else 1792)
        a=pooled[f'layer_{L}'];u=weights[f'{direction}_{L}'];u=(u/np.linalg.norm(u)).astype(np.float32)
        delta=a[g.donor_prefix_id]-a[g.recipient_prefix_id];along=np.outer(delta@u,u)
        expected=np.linalg.norm(delta,axis=1) if method=='full' else np.linalg.norm(delta-along,axis=1) if method=='complement' else np.abs(delta@u)
        error=float(np.max(np.abs(g.edit_l2.to_numpy()-expected)))
        assert error<.002,(L,direction,method,seed,error)
        checks.append(dict(layer=int(L),direction_type=direction,method=method,seed=int(seed),n=len(g),max_norm_error=error,passed=True))
    d=pd.read_json('data/agreement_template.jsonl',lines=True);d=d[d.condition.isin(['pp','rc'])]
    np.testing.assert_array_equal(weights['train_item_ids'],d.loc[d.split.eq('train'),'item_id'])
    np.testing.assert_array_equal(weights['validation_item_ids'],d.loc[d.split.eq('val'),'item_id'])
    pred=pd.read_csv(out/'recovered_probe_predictions.csv');metrics=pd.read_csv(out/'recovered_probe_metrics.csv')
    for q in metrics.itertuples():
        g=pred[pred.layer.eq(q.layer)&pred.cohort.eq(q.cohort)]
        assert len(g)==q.n
        assert abs(((g.score>0)==g.label).mean()-q.test_acc)<1e-12
    paired=pd.read_csv(out/'paired_controls.csv');summary=pd.read_csv(out/'summary.csv')
    for q in summary[(summary.condition=='pp_rc')&(summary.recipient_number==-1)&(summary.baseline_status=='all')].itertuples():
        g=paired[paired.layer.eq(q.layer)&paired.direction_type.eq(q.direction_type)&paired.method.eq(q.method)]
        assert len(g)==448 and abs(g.margin_loss.mean()-q.margin_loss)<1e-10
        assert abs(g.correct.mean()-q.accuracy)<1e-12
    record=dict(status='PASS',item_rows=len(items),norm_cells=len(checks),max_norm_error=max(x['max_norm_error'] for x in checks),
        pilot_passed=True,model_inference=False,source_hashes_verified=True,cache_hashes_verified=True)
    if output is not None:
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        pd.DataFrame(checks).to_csv(output/'saved_validation.csv',index=False)
        (output/'saved_validation.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,default=OUT);p.add_argument('--cache-dir',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();print(audit(a.results,a.cache_dir,a.output))
if __name__=='__main__':main()
