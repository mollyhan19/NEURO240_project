"""R1: residual moments from saved float32 states; no model inference.

Run: python -m src.residual_diagnostics
"""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('results/mechanism/residual_diagnostics')
CACHE = Path('acts/pythia-160m/source_recovery_float32')
CONDITIONS = {'clean': (0, 0), 'attention_only': (0, 1),
              'leace': (1, 0), 'leace_attention_block': (1, 1)}


def align_labels(data, ids):
    ids = np.asarray(ids)
    if len(np.unique(ids)) != len(ids) or data.item_id.duplicated().any():
        raise ValueError('Duplicate item IDs')
    indexed = data.set_index('item_id')
    if set(ids) != set(indexed.index):
        raise ValueError('Cache/data item coverage mismatch')
    return indexed.loc[ids].reset_index()


def moments(x, y):
    """Population (ddof=0) within-class moments, in raw residual coordinates."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    if x.ndim != 2 or not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError('Finite matrix and both binary classes required')
    means = np.stack([x[y == c].mean(0) for c in [0, 1]])
    variances = np.stack([x[y == c].var(0) for c in [0, 1]])
    trace = variances.sum(1)
    norms = np.linalg.norm(x, axis=1)
    norm_mean = np.array([norms[y == c].mean() for c in [0, 1]])
    scale = np.sqrt(trace.mean())
    gap = np.linalg.norm(means[1] - means[0])
    result = dict(mean_gap_l2=gap, within_rms=scale,
                  standardized_mean_gap=gap / scale if scale else 0.,
                  variance_trace_singular=trace[0], variance_trace_plural=trace[1],
                  relative_variance_difference=(trace[1]-trace[0])/trace.mean() if trace.mean() else 0.,
                  mean_norm_singular=norm_mean[0], mean_norm_plural=norm_mean[1],
                  relative_norm_difference=(norm_mean[1]-norm_mean[0])/norm_mean.mean() if norm_mean.mean() else 0.,
                  norm_sd_singular=norms[y == 0].std(), norm_sd_plural=norms[y == 1].std(),
                  median_norm=float(np.median(norms)), max_norm=float(norms.max()),
                  diagonal_variance_l1_difference=float(np.abs(variances[1]-variances[0]).sum()),
                  n=len(y), n_singular=int((y == 0).sum()), n_plural=int((y == 1).sum()))
    return result, means, variances


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'figures').mkdir(exist_ok=True)
    data = pd.read_json('data/agreement_template.jsonl', lines=True)
    data = data[data.condition.isin(['pp', 'rc'])].copy()
    arrays = {}; hashes = {}
    for name, (erased, prior) in CONDITIONS.items():
        path = CACHE / f'L7_none_erased{erased}_prior{prior}.npz'
        with np.load(path) as z:
            labels = align_labels(data, z['item_id'])
            if arrays and not labels.item_id.equals(reference.item_id):
                raise ValueError('Condition row order differs')
            reference = labels
            arrays[name] = {L: z[f'layer_{L}'] for L in [7, 8, 12]}
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert reference.split.value_counts().to_dict() == {'train': 927, 'test': 224, 'val': 192}
    assert not set(reference[reference.split.eq('train')].subject_lemma) & set(reference[reference.split.eq('test')].subject_lemma)
    for erased in ['clean', 'leace']:
        blocked = 'attention_only' if erased == 'clean' else 'leace_attention_block'
        assert np.array_equal(arrays[erased][7], arrays[blocked][7])
    rows = []; saved = {}; norms = []
    for name, layers in arrays.items():
        for L, x in layers.items():
            if x.dtype != np.float32 or x.shape != (1343, 768):
                raise ValueError('Unexpected cache dtype/shape')
            # Layer 7 is measured once: later attention cannot alter that state.
            if L == 7 and name in ['attention_only', 'leace_attention_block']:
                continue
            for split in ['train', 'val', 'test']:
                for structure in ['pp+rc', 'pp', 'rc']:
                    mask = reference.split.eq(split).to_numpy().copy()
                    if structure != 'pp+rc':
                        mask &= reference.condition.eq(structure).to_numpy()
                    y = reference.subject_number.to_numpy()[mask]
                    result, mean, var = moments(x[mask], y)
                    rows.append(dict(condition=name, layer=L, split=split, structure=structure, **result))
                    if structure == 'pp+rc':
                        saved[f'{name}_L{L}_{split}_means'] = mean
                        saved[f'{name}_L{L}_{split}_diagonal_variances'] = var
            for r, norm in zip(reference.itertuples(), np.linalg.norm(x.astype(float), axis=1)):
                norms.append(dict(item_id=r.item_id, condition=name, layer=L, split=r.split,
                                  structure=r.condition, subject_lemma=r.subject_lemma,
                                  subject_number=r.subject_number, activation_norm=norm))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv', index=False)
    pd.DataFrame(norms).to_csv(OUT/'item_norms.csv', index=False)
    np.savez_compressed(OUT/'class_moments.npz', **saved)
    # Held-out noun-level norm contrasts: descriptive variation across seven lemmas.
    n = pd.DataFrame(norms); t = n[n.split.eq('test')]
    cells = t.groupby(['condition','layer','subject_lemma','subject_number']).activation_norm.mean().unstack()
    cells.columns = ['singular_mean_norm','plural_mean_norm']
    cells['relative_norm_difference'] = (cells.plural_mean_norm-cells.singular_mean_norm)/cells.mean(axis=1)
    cells.reset_index().to_csv(OUT/'lemma_norm_contrasts.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))
    test = summary[summary.split.eq('test') & summary.structure.eq('pp+rc')]
    metrics = [('standardized_mean_gap','Mean gap / within-class RMS'),
               ('relative_variance_difference','Within-class variance difference'),
               ('relative_norm_difference','Mean activation-norm difference')]
    for name, color, title in [('clean','#8b8b8b','Clean'), ('attention_only','#1baf7a','Attention block only'),
                                ('leace','#2a78d6','LEACE'), ('leace_attention_block','#eb6834','LEACE + attention block')]:
        q = test[test.condition.eq(name)]
        for ax,(metric,label) in zip(axes,metrics):
            ax.plot(q.layer, q[metric], 'o-', color=color, label=title, markersize=4)
            ax.set(xlabel='Representation layer', ylabel=label, xticks=[7,8,12])
            ax.spines[['top','right']].set_visible(False)
    for ax in axes[1:]:
        ax.axhline(0, color='black', lw=.5)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ['png','pdf']:
        fig.savefig(OUT/'figures'/f'fig_residual_moments.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    metadata = dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                    cache_sha256=hashes, cache_manifest_sha256=hashlib.sha256((CACHE/'manifest.json').read_bytes()).hexdigest(),
                    data_sha256=hashlib.sha256(Path('data/agreement_template.jsonl').read_bytes()).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    numpy=np.__version__, pandas=pd.__version__, dtype='float32 cache; float64 diagnostics',
                    estimator='population variance ddof=0; no fitting or model inference',
                    immediate_layer7_block_identity=True, split_counts=reference.split.value_counts().to_dict())
    (OUT/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(test[['condition','layer','mean_gap_l2','standardized_mean_gap','relative_variance_difference','relative_norm_difference']].to_string(index=False))


if __name__ == '__main__':
    run()
