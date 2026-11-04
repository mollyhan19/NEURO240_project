"""Template causal effects + controls. Run: python -m src.run_interventions."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from transformers.utils.hub import cached_file
from huggingface_hub import snapshot_download

from .activations import acts_path, extract, item_ids, load_acts, readout_check
from .config import ROOT, load_config
from .data import load_data
from .erasure import fit_direction_ablation, fit_leace, random_direction
from .interventions import align_templates, fit_edit, intervene, reprobe, score_templates
from .probing import load_directions
from .scoring import load_model


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n")


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_cache(cfg, model, tok, data, batch_size):
    """Only template/last; reuse existing extractor and float16 cache conventions."""
    folder = Path(acts_path(cfg, cfg['model'], 'template', 0, 'last')).parent
    expected = [folder / f'layer{L:02d}_last.npy' for L in range(13)] + [folder / 'item_ids.npy']
    if all(p.exists() for p in expected):
        return False
    if any(p.exists() for p in expected):
        raise RuntimeError('Incomplete template cache; inspect before replacing any files')
    tmpl = data[data.source == 'template'].sort_values('item_id')
    acts = extract(model, tok, tmpl, ['last'], batch_size)['last']
    assert acts.shape == (13, len(tmpl), 768) and np.isfinite(acts).all()
    assert np.abs(acts).max() < 6e4
    folder.mkdir(parents=True, exist_ok=True)
    for L, X in enumerate(acts):
        np.save(folder / f'layer{L:02d}_last.npy', X.astype(np.float16))
    np.save(folder / 'item_ids.npy', tmpl.item_id.to_numpy())
    return True


def validate(cfg, model, tok, tmpl, directions, baseline, batch_size):
    """Fail before the sweep if layer/token, alignment or numerical checks disagree."""
    test = tmpl[tmpl.split == 'test'].iloc[:12]
    base = score_templates(model, tok, test, batch_size)
    checks = {}
    def close(name, a, b, tol):
        err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        checks[name] = dict(max_abs_error=err, tolerance=tol, passed=err <= tol)
        if err > tol:
            raise AssertionError(f'{name}: {err} > {tol}')
    with intervene(model, 7, lambda h: h):
        identity = score_templates(model, tok, test, batch_size)
    close('identity_logits', identity.logit_diff, base.logit_diff, 1e-5)
    close('baseline_batching', score_templates(model, tok, test, 1).logit_diff, base.logit_diff, 0.002)
    X = load_acts(cfg, cfg['model'], 'template', 7, 'last')
    tr = tmpl.split.to_numpy() == 'train'
    y = tmpl.subject_number.to_numpy(int)
    live = extract(model, tok, test, ['last'], batch_size)['last'][7]
    rows = tmpl.set_index('item_id').index.get_indexer(test.item_id)
    close('cache_roundtrip', X[rows], live.astype(np.float16).astype(np.float32), 0.02)
    for method in ['leace', 'probe_dir', 'random_dir']:
        edit = fit_edit(X[tr], y[tr], method, directions[7])
        reference = (fit_leace(X[tr], y[tr]) if method == 'leace' else
                     fit_direction_ablation(X[tr], directions[7] if method == 'probe_dir' else random_direction(768, 0)))
        close(method + '_cached_math', edit.numpy(X[rows]), reference(X[rows]), 2e-5)
        with intervene(model, 7, edit):
            edited = extract(model, tok, test, ['last'], batch_size)['last']
        close(method + '_online_math', edited[7], edit.numpy(live), 0.002)
        with intervene(model, 7, edit):
            a = score_templates(model, tok, test, batch_size)
        with intervene(model, 7, edit):
            b = score_templates(model, tok, test, 1)
        close(method + '_batching', a.logit_diff, b.logit_diff, 0.003)
        close(method + '_earlier_layers', edited[:7], extract(model, tok, test, ['last'], batch_size)['last'][:7], 1e-5)
    close('hooks_removed', score_templates(model, tok, test, batch_size).logit_diff, base.logit_diff, 1e-5)
    # Saved baseline join is explicit and one-to-one, never substituted from another group.
    ref = baseline.set_index('item_id').loc[test.item_id]
    close('saved_baseline', base.logit_diff, ref.logit_diff, 0.02)
    lemma_sets = [set(tmpl.loc[tmpl.split == s, 'subject_lemma']) for s in ['train', 'val', 'test']]
    assert all(not lemma_sets[i] & lemma_sets[j] for i in range(3) for j in range(i))
    checks['disjoint_noun_splits'] = True
    return checks


def bootstrap(g, n_boot=2000, seed=0):
    """Paired noun-lemma cluster bootstrap; seven held-out lemmas, descriptive CIs."""
    sums = g.assign(delta=g.logit_diff - g.baseline_logit_diff,
                    acc_delta=g.correct.astype(float) - g.baseline_correct.astype(float)).groupby('subject_lemma').agg(
                        delta=('delta', 'sum'), acc_delta=('acc_delta', 'sum'),
                        base=('baseline_logit_diff', 'sum'), n=('item_id', 'size'))
    rng = np.random.default_rng(seed)
    values = sums.to_numpy()
    draws = values[rng.integers(len(values), size=(n_boot, len(values)))].sum(1)
    effects = -draws[:, 0] / draws[:, 2]
    return dict(effect_ci_low=float(np.quantile(effects, .025)), effect_ci_high=float(np.quantile(effects, .975)),
                acc_change_ci_low=float(np.quantile(draws[:, 1] / draws[:, 3], .025)),
                acc_change_ci_high=float(np.quantile(draws[:, 1] / draws[:, 3], .975)))


def summarize(items, probes, original):
    rows = []
    for (L, method, seed), g in items.groupby(['layer', 'erasure', 'seed']):
        p = probes[(probes.layer == L) & (probes.erasure == method) & (probes.seed == seed)].iloc[0]
        base = g.baseline_logit_diff.mean()
        assert abs(base) > 1e-8
        rows.append(dict(layer=L, erasure=method, seed=seed, n=len(g),
                         original_probe_acc=float(original.loc[L, 'test_acc']), post_erasure_probe_acc=p.test_acc,
                         baseline_acc=g.baseline_correct.mean(), acc=g.correct.mean(),
                         acc_change=g.correct.mean() - g.baseline_correct.mean(),
                         baseline_mean_logit_diff=base, mean_logit_diff=g.logit_diff.mean(),
                         logit_diff_change=g.logit_diff.mean() - base,
                         effect=1 - g.logit_diff.mean() / base,
                         mean_edit_l2=g.edit_l2.mean(), mean_relative_edit_l2=g.relative_edit_l2.mean(),
                         **bootstrap(g)))
    summary = pd.DataFrame(rows)
    averaged = []
    for (L, method), g in summary.groupby(['layer', 'erasure']):
        row = dict(layer=L, erasure=method, n_seeds=len(g))
        for col in ['original_probe_acc', 'post_erasure_probe_acc', 'baseline_acc', 'acc', 'acc_change',
                    'mean_logit_diff', 'logit_diff_change', 'effect', 'mean_edit_l2', 'mean_relative_edit_l2']:
            row[col] = g[col].mean()
            row[col + '_seed_sd'] = g[col].std(ddof=1) if len(g) > 1 else 0.
        # Bootstrap examples after averaging random seeds within each item.
        a = items[(items.layer == L) & (items.erasure == method)].groupby(['item_id', 'subject_lemma']).agg(
            logit_diff=('logit_diff', 'mean'), baseline_logit_diff=('baseline_logit_diff', 'first'),
            correct=('correct', 'mean'), baseline_correct=('baseline_correct', 'first')).reset_index()
        row.update(bootstrap(a))
        averaged.append(row)
    return summary, pd.DataFrame(averaged)


def run(layers=(1, 4, 7, 9, 12), seeds=tuple(range(5)), batch_size=64,
        output='results/interventions', downstream=True, extend=False, revision=None):
    os.chdir(ROOT)
    out = Path(output)
    previous = None
    if (out / 'run_metadata.json').exists():
        if not extend:
            raise FileExistsError(f'{out} already contains a run; choose a new --output directory')
        previous = json.loads((out / 'run_metadata.json').read_text())
        if previous['status'] != 'complete' or set(layers) & set(previous['layers']):
            raise ValueError('Extend only a complete run, with previously unmeasured layers')
        if list(seeds) != previous['random_seeds']:
            raise ValueError('Keep random seeds fixed when extending a run')
    elif extend:
        raise FileNotFoundError('No completed run to extend')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0); np.random.seed(0)
    cfg = load_config()
    assert cfg['model'] == 'EleutherAI/pythia-160m'
    data = load_data(cfg['data_dir'])
    print('Loading', cfg['model'], flush=True)
    source = cfg['model'] if revision is None else snapshot_download(
        cfg['model'], revision=revision, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])
    tok, model = load_model(source)
    metadata = dict(repo_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    model=cfg['model'], model_revision=Path(cached_file(source, 'config.json')).parent.name,
                    tokenizer_revision=Path(cached_file(source, 'tokenizer_config.json')).parent.name,
                    original_checkpoint_revision='Not recorded by original probing run; compatibility checked below',
                    python=platform.python_version(), device=str(next(model.parameters()).device), dtype=str(model.dtype),
                    layers=list(layers), random_seeds=list(seeds), probe_seed=0, bootstrap_seed=0,
                    bootstrap_replicates=2000, batch_size=batch_size, pos='last',
                    packages={p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'numpy', 'pandas',
                              'scikit-learn', 'concept-erasure', 'matplotlib', 'pyyaml']},
                    hashes={str(p): hash_file(p) for p in [Path('data/agreement_template.jsonl'),
                            Path('results/probe_directions_pythia-160m.npz')]}, status='started')
    if previous is not None:
        for key in ['repo_commit', 'model_revision', 'tokenizer_revision', 'packages', 'hashes', 'device', 'dtype']:
            if metadata[key] != previous[key]:
                raise ValueError(f'Cannot extend: {key} changed')
        metadata['previous_run'] = previous
        metadata['layers'] = sorted(set(layers) | set(previous['layers']))
    dump(out / 'run_metadata.json', metadata)
    subprocess.run([os.sys.executable, '-m', 'pip', 'freeze'], stdout=(out / 'requirements.txt').open('w'), check=True)
    metadata['cache_generated'] = prepare_cache(cfg, model, tok, data, batch_size)
    tmpl = align_templates(data, item_ids(cfg, cfg['model'], 'template'))
    for L in range(13):
        X = load_acts(cfg, cfg['model'], 'template', L, 'last')
        assert X.shape == (len(tmpl), 768) and np.isfinite(X).all()
    baseline = pd.read_csv('results/behavior_scores.csv')
    baseline = baseline[baseline.model == cfg['model']]
    cache_error = readout_check(cfg, model, tok, data, cfg['model'], baseline)
    assert cache_error < .05, cache_error
    directions = load_directions('results/probe_directions_pythia-160m.npz')['last']
    assert directions.shape == (13, 768) and np.isfinite(directions).all()
    print('Validating layer 7', flush=True)
    checks = validate(cfg, model, tok, tmpl, directions, baseline, batch_size)
    checks['cache_readout_max_error'] = cache_error
    dump(out / 'validation.json', checks)
    test = tmpl[tmpl.split == 'test']
    base = score_templates(model, tok, test, batch_size)
    if previous is not None:
        prior_base = pd.read_csv(out / 'baseline_scores.csv')
        assert base.item_id.tolist() == prior_base.item_id.tolist()
        np.testing.assert_allclose(base.logit_diff, prior_base.logit_diff, atol=1e-5, rtol=0)
    saved = baseline.set_index('item_id').loc[base.item_id]
    err = float(np.max(np.abs(base.logit_diff.to_numpy() - saved.logit_diff.to_numpy())))
    assert err < .02, err
    checks['full_test_saved_baseline_max_error'] = err
    dump(out / 'validation.json', checks)
    base.to_csv(out / 'baseline_scores.csv', index=False)
    tr = tmpl.split.to_numpy() == 'train'; y = tmpl.subject_number.to_numpy(int)
    original = pd.read_csv('results/probe_results.csv').query("pos == 'last'").set_index('layer')
    old_reprobe = pd.read_csv('results/reprobe_results.csv').query("pos == 'last'")
    probe_rows, item_rows, downstream_rows, compatibility = [], [], [], []
    if previous is not None:
        probe_rows = pd.read_csv(out / 'reprobe_results.csv').to_dict('records')
        item_rows = [pd.read_csv(out / 'causal_item_scores.csv')]
        downstream_rows = pd.read_csv(out / 'downstream_reprobe.csv').to_dict('records')
        if (out / 'probe_compatibility.csv').exists():
            compatibility = pd.read_csv(out / 'probe_compatibility.csv').to_dict('records')
    (out / 'erasers').mkdir(exist_ok=True)
    start = time.monotonic()
    for L in layers:
        print(f'Layer {L}', flush=True)
        X = load_acts(cfg, cfg['model'], 'template', L, 'last')
        # Check compatibility with the saved probing results.
        raw = reprobe(X, tmpl)
        assert abs(raw['test_acc'] - original.loc[L, 'test_acc']) <= .025
        with np.load('results/probe_directions_pythia-160m.npz') as z:
            pred = X @ z['w_last'][L] + z['b_last'][L] > 0
        te = tmpl.split.to_numpy() == 'test'
        saved_direction_acc = float((pred[te] == y[te]).mean())
        assert abs(saved_direction_acc - original.loc[L, 'test_acc']) <= .025
        compatibility.append(dict(layer=L, original_probe_test_acc=original.loc[L, 'test_acc'],
                                  fresh_probe_test_acc=raw['test_acc'], saved_direction_test_acc=saved_direction_acc))
        conditions = [('none', 0), ('leace', 0), ('probe_dir', 0)] + [('random_dir', s) for s in seeds]
        for method, seed in conditions:
            edit = None if method == 'none' else fit_edit(X[tr], y[tr], method, directions[L], seed)
            Xe = X if edit is None else edit.numpy(X)
            p = raw if edit is None else reprobe(Xe, tmpl)
            old = old_reprobe[(old_reprobe.layer == L) & (old_reprobe.erasure == method)].iloc[0]
            probe_rows.append(dict(model=cfg['model'], pos='last', layer=L, erasure=method, seed=seed,
                                   saved_test_acc=old.test_acc, **p))
            if edit is None:
                scored = base.copy(); stats = dict(edit_l2=[0.] * len(test), relative_edit_l2=[0.] * len(test))
            else:
                edit.save(out / 'erasers' / f'layer{L:02d}_{method}_seed{seed}.npz')
                with intervene(model, L, edit) as stats:
                    scored = score_templates(model, tok, test, batch_size)
            assert scored.item_id.tolist() == base.item_id.tolist()
            scored['baseline_logit_diff'] = base.logit_diff
            scored['baseline_correct'] = base.correct
            for key in ['edit_l2', 'relative_edit_l2']:
                assert len(stats[key]) == len(scored)
                scored[key] = stats[key]
            scored = scored.assign(model=cfg['model'], pos='last', layer=L, erasure=method, seed=seed)
            item_rows.append(scored)
            print(f'  {method}/{seed}: acc={scored.correct.mean():.4f} LD={scored.logit_diff.mean():.4f} probe={p["test_acc"]:.4f}', flush=True)
            # One supporting recovery diagnostic; no extra methods or layer sweep.
            if downstream and L == 7 and method == 'leace':
                with intervene(model, L, edit):
                    online = extract(model, tok, tmpl, ['last'], batch_size)['last']
                for L2 in [7, 8, 12]:
                    downstream_rows.append(dict(model=cfg['model'], pos='last', erase_layer=L,
                                                erasure=method, seed=seed, probe_layer=L2,
                                                **reprobe(online[L2], tmpl)))
        # Save complete layers so a failure does not lose measured results.
        pd.concat(item_rows, ignore_index=True).to_csv(out / 'causal_item_scores.csv', index=False)
        pd.DataFrame(probe_rows).to_csv(out / 'reprobe_results.csv', index=False)
        pd.DataFrame(downstream_rows).to_csv(out / 'downstream_reprobe.csv', index=False)
        pd.DataFrame(compatibility).to_csv(out / 'probe_compatibility.csv', index=False)
    items, probes = pd.concat(item_rows, ignore_index=True), pd.DataFrame(probe_rows)
    summary, mean = summarize(items, probes, original)
    summary.to_csv(out / 'causal_summary.csv', index=False)
    mean.to_csv(out / 'causal_method_summary.csv', index=False)
    grouped = items.groupby(['model', 'pos', 'layer', 'erasure', 'seed', 'condition', 'congruent'], dropna=False).agg(
        n=('item_id', 'size'), mean_logit_diff=('logit_diff', 'mean'), acc=('correct', 'mean')).reset_index()
    grouped['dataset'] = 'template_test'
    grouped.to_csv(out / 'causal_results.csv', index=False)
    metadata.update(status='measured', runtime_seconds=time.monotonic() - start,
                    cache_readout_max_error=cache_error, baseline_max_error=err,
                    source_hashes={str(p): hash_file(p) for p in [Path('src/interventions.py'), Path(__file__)]},
                    cache_hashes={f'layer{L:02d}_last.npy': hash_file(acts_path(cfg, cfg['model'], 'template', L, 'last')) for L in range(13)})
    dump(out / 'run_metadata.json', metadata)
    from .intervention_plots import figures
    figures(output)
    metadata['status'] = 'complete'
    dump(out / 'run_metadata.json', metadata)
    return mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', nargs='+', type=int, default=[1, 4, 7, 9, 12])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--output', default='results/interventions')
    parser.add_argument('--no-downstream', action='store_true')
    parser.add_argument('--extend', action='store_true', help='Append unmeasured layers to a compatible completed run')
    parser.add_argument('--revision', help='Pin the Hugging Face model and tokenizer snapshot')
    args = parser.parse_args()
    if not args.layers or len(set(args.layers)) != len(args.layers) or any(L not in range(1, 13) for L in args.layers):
        parser.error('Use unique layers in 1..12')
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error('Use unique nonnegative seeds')
    with threadpool_limits(limits=4):
        run(args.layers, args.seeds, args.batch_size, args.output, not args.no_downstream, args.extend, args.revision)


if __name__ == '__main__':
    main()
