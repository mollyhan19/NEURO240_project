"""Subject-only LEACE and matched last-token comparison.

Run: python -m src.run_subject --output results/mechanism
"""
import argparse
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from threadpoolctl import threadpool_limits

from .activations import acts_path, extract, item_ids, load_acts
from .config import ROOT, load_config
from .data import load_data
from .interventions import AffineEdit, align_templates, fit_edit, intervene, reprobe, score_templates
from .run_followups import NormMatched, REVISION, token_spans
from .run_interventions import bootstrap, hash_file
from .scoring import encode_prefix, load_model, token_positions


class SubjectPositions:
    """Resolve each padded batch by its exact BOS + prefix token sequence.

    Last subject subtoken, identical to the existing subject activation caches.
    No reliance on row order, so scoring and extraction can batch independently.
    """
    def __init__(self, tok, df):
        self.lookup = {}
        for r in df.itertuples():
            key = tuple(encode_prefix(tok, r.prefix))
            pos = token_positions(tok, r.prefix, r.subj_char_start, r.subj_char_end)[0]
            if key in self.lookup and self.lookup[key] != pos:
                raise ValueError('Conflicting subject spans for the same prefix')
            self.lookup[key] = pos

    def __call__(self, ids, mask):
        if ids is None:
            raise ValueError('Subject positions require input_ids')
        return [self.lookup[tuple(row[:n])] for row, n in
                zip(ids.detach().cpu().tolist(), mask.sum(1).long().cpu().tolist())]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def summarize(items, probes):
    rows = []
    for (L, pos, method), group in items.groupby(['layer', 'position', 'erasure']):
        # Seed-averaged per-item comparison; uncertainty resamples noun lemmas.
        selections = [('all', group)]
        selections += list(group.groupby('condition'))
        selections += [('incongruent', group[group.congruent == False]),
                       ('congruent', group[group.congruent == True])]
        for condition, g in selections:
            if g.empty:
                continue
            per = g.groupby(['item_id', 'subject_lemma']).agg(
                logit_diff=('logit_diff', 'mean'), baseline_logit_diff=('baseline_logit_diff', 'first'),
                correct=('correct', 'mean'), baseline_correct=('baseline_correct', 'first')).reset_index()
            effects = g.groupby('seed').apply(lambda x: 1 - x.logit_diff.mean() / x.baseline_logit_diff.mean(), include_groups=False)
            p = probes[(probes.layer == L) & (probes.position == pos)]
            rows.append(dict(layer=L, position=pos, erasure=method, condition=condition,
                n=len(per), n_seeds=g.seed.nunique(), baseline_acc=per.baseline_correct.mean(),
                acc=per.correct.mean(), acc_change=per.correct.mean() - per.baseline_correct.mean(),
                baseline_mean_logit_diff=per.baseline_logit_diff.mean(), mean_logit_diff=per.logit_diff.mean(),
                logit_diff_change=(per.logit_diff - per.baseline_logit_diff).mean(),
                effect=1 - per.logit_diff.mean() / per.baseline_logit_diff.mean(),
                effect_seed_sd=effects.std(ddof=1) if len(effects) > 1 else 0.,
                mean_edit_l2=g.edit_l2.mean(),
                original_probe_acc=p.original_probe_acc.iloc[0],
                post_erasure_probe_acc=p.test_acc.iloc[0] if method == 'leace' else np.nan,
                **bootstrap(per)))
    return pd.DataFrame(rows)


def plot(output):
    import matplotlib.pyplot as plt
    from .plots import AQUA, BLUE, GRAY, LINE, _layers
    d = pd.read_csv(output / 'subject_summary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
    for pos, method, color, label in [('subj', 'leace', AQUA, 'subject LEACE'),
                                     ('last', 'leace', BLUE, 'last LEACE'),
                                     ('subj', 'norm_random', GRAY, 'subject norm-matched random')]:
        g = d[(d.position == pos) & (d.erasure == method) & (d.condition == 'all')]
        for ax, metric in zip(axes[:2], ['acc', 'effect']):
            ax.plot(g.layer, g[metric], color=color, label=label, **LINE)
        axes[1].fill_between(g.layer, g.effect_ci_low, g.effect_ci_high, color=color, alpha=.1)
    for condition, ls in [('pp', '-'), ('rc', '--')]:
        for pos, color in [('subj', AQUA), ('last', BLUE)]:
            g = d[(d.position == pos) & (d.erasure == 'leace') & (d.condition == condition)]
            axes[2].plot(g.layer, g.acc, color=color, ls=ls, label=f'{pos}, {condition}', **LINE)
    for ax in axes:
        _layers(ax)
    axes[0].axhline(.5, color=GRAY, ls='--', lw=.8)
    axes[0].set(title='a  Agreement accuracy', ylabel='accuracy', ylim=(.35, 1.03))
    axes[1].set(title='b  Fraction of margin removed', ylabel='effect')
    axes[2].set(title='c  Non-simple conditions', ylabel='accuracy', ylim=(.35, 1.03))
    axes[0].legend(loc='lower right', fontsize=6)
    axes[2].legend(loc='lower right', fontsize=6)
    for ext in ['png', 'pdf']:
        fig.savefig(output / 'figures' / f'fig_subject.{ext}')
    plt.close(fig)


def precision_check(model, tok, tmpl, test, live, base, output, batch_size):
    """Check float16-cache fitting against fitting the actual float32 representations.

    Fresh standardized probes can amplify tiny cache-rounding residuals. Report
    both decoding and behavior rather than treating cached chance as online proof.
    """
    tr = tmpl.split.to_numpy() == 'train'; y = tmpl.subject_number.to_numpy(int)
    selector = SubjectPositions(tok, tmpl)
    primary = pd.read_csv(output / 'subject_item_scores.csv')
    rows = []
    for L in range(13):
        X = live['subj'][L]
        exact = fit_edit(X[tr], y[tr], 'leace')
        cached = AffineEdit.load(output / 'erasers' / f'layer{L:02d}_subj_leace.npz')
        probe = reprobe(exact.numpy(X), tmpl)
        with intervene(model, L, exact, positions=selector):
            scored = score_templates(model, tok, test, batch_size)
        reference = primary[(primary.layer == L) & (primary.position == 'subj') & (primary.erasure == 'leace')]
        assert scored.item_id.tolist() == reference.item_id.tolist()
        delta = exact.numpy(X) - cached.numpy(X)
        rows.append(dict(layer=L, full_precision_probe_acc=probe['test_acc'],
            full_precision_train_probe_acc=probe['train_acc'], full_precision_val_probe_acc=probe['val_acc'],
            acc=scored.correct.mean(), effect=1 - scored.logit_diff.mean() / base.logit_diff.mean(),
            max_abs_behavioral_difference=float(np.abs(scored.logit_diff.to_numpy() - reference.logit_diff.to_numpy()).max()),
            mean_activation_difference_l2=float(np.linalg.norm(delta, axis=1).mean())))
    pd.DataFrame(rows).to_csv(output / 'subject_precision.csv', index=False)
    dump(output / 'precision_metadata.json', dict(revision=REVISION, seed=0,
        fit='float64 LEACE statistics on unquantized float32 training activations only',
        source_hash=hash_file('src/run_subject.py'), status='complete'))


def run(output, batch_size=64):
    import os
    os.chdir(ROOT)
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(4)
    cfg = load_config()
    output = Path(output)
    if (output / 'subject_metadata.json').exists():
        raise FileExistsError('Use a new output directory to preserve completed results')
    (output / 'erasers').mkdir(parents=True, exist_ok=True)
    (output / 'figures').mkdir(exist_ok=True)
    path = snapshot_download(cfg['model'], revision=REVISION, local_files_only=True,
                             allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])
    tok, model = load_model(path)
    tmpl = align_templates(load_data(cfg['data_dir']), item_ids(cfg, cfg['model'], 'template'))
    test = tmpl[tmpl.split == 'test'].reset_index(drop=True)
    tr = tmpl.split.to_numpy() == 'train'; y = tmpl.subject_number.to_numpy(int)
    selectors = SubjectPositions(tok, tmpl)
    spans = token_spans(tok, tmpl)
    resolved = [selectors.lookup[tuple(encode_prefix(tok, p))] for p in tmpl.prefix]
    assert resolved == [s['subj'][-1] for s in spans]
    lemmas = [set(tmpl.loc[tmpl.split == s, 'subject_lemma']) for s in ['train', 'val', 'test']]
    assert all(not lemmas[i] & lemmas[j] for i in range(3) for j in range(i))
    span_rows = [dict(item_id=int(r.item_id), split=r.split, condition=r.condition,
                     subject_tokens=json.dumps(s['subj']), subject_last=s['subj'][-1],
                     last=s['last'], subject_equals_last=s['subj'][-1] == s['last'])
                 for r, s in zip(tmpl.itertuples(), spans)]
    pd.DataFrame(span_rows).to_csv(output / 'token_spans.csv', index=False)
    checks = {}
    def close(name, a, b, tol):
        error = float(np.abs(np.asarray(a) - np.asarray(b)).max())
        checks[name] = dict(max_abs_error=error, tolerance=tol, passed=error <= tol)
        if error > tol:
            raise AssertionError(f'{name}: {error} > {tol}')

    # One baseline extraction supplies missing subject caches and validates old last caches.
    live = extract(model, tok, tmpl, ['subj', 'last'], batch_size)
    assert all(a.shape == (13, len(tmpl), 768) and np.isfinite(a).all() for a in live.values())
    cache_created = []
    for L in range(13):
        old = load_acts(cfg, cfg['model'], 'template', L, 'last')
        close(f'last_cache_layer{L:02d}', old, live['last'][L].astype(np.float16).astype(np.float32), .02)
        dest = Path(acts_path(cfg, cfg['model'], 'template', L, 'subj'))
        quantized = live['subj'][L].astype(np.float16)
        assert np.isfinite(quantized).all()
        if dest.exists():
            close(f'subject_cache_layer{L:02d}', np.load(dest), quantized, .02)
        else:
            np.save(dest, quantized); cache_created.append(dest.name)
    print('Phase 0: spans, splits and caches checked', flush=True)
    base = score_templates(model, tok, test, batch_size)
    saved = pd.read_csv('results/interventions/baseline_scores.csv')
    assert base.item_id.tolist() == saved.item_id.tolist()
    close('saved_baseline', base.logit_diff, saved.logit_diff, .005)
    base.to_csv(output / 'baseline_scores.csv', index=False)
    small = test.iloc[:12]
    small_base = score_templates(model, tok, small, batch_size)
    for L in [0, 7, 12]:
        with intervene(model, L, lambda h: h, positions=selectors):
            identity = score_templates(model, tok, small, batch_size)
        close(f'identity_layer{L}', identity.logit_diff, small_base.logit_diff, 1e-5)
    X7 = load_acts(cfg, cfg['model'], 'template', 7, 'subj')
    e7 = fit_edit(X7[tr], y[tr], 'leace')
    pre = extract(model, tok, small, ['subj'], batch_size)['subj']
    with intervene(model, 7, e7, positions=selectors):
        after = extract(model, tok, small, ['subj'], batch_size)['subj']
    close('online_math_layer7', after[7], e7.numpy(pre[7]), .002)
    close('earlier_layers_unchanged', after[:7], pre[:7], 1e-5)
    with intervene(model, 7, e7, positions=selectors):
        a = score_templates(model, tok, small, batch_size)
    with intervene(model, 7, e7, positions=selectors):
        b = score_templates(model, tok, small, 1)
    close('subject_batching', a.logit_diff, b.logit_diff, .005)
    close('hooks_removed', score_templates(model, tok, small, batch_size).logit_diff, small_base.logit_diff, 1e-5)
    dump(output / 'subject_validation.json', checks)
    print('Phase 1: hook validation passed', flush=True)
    original = pd.read_csv('results/probe_results.csv')
    rows, probes = [], []
    for L in range(13):
        X = load_acts(cfg, cfg['model'], 'template', L, 'subj')
        subject = fit_edit(X[tr], y[tr], 'leace')
        subject.save(output / 'erasers' / f'layer{L:02d}_subj_leace.npz')
        last_path = (Path('results/followups/erasers') if L == 0 else Path('results/interventions/erasers')) / f'layer{L:02d}_leace_seed0.npz'
        last = AffineEdit.load(last_path)
        for pos, edit, x in [('subj', subject, X), ('last', last, load_acts(cfg, cfg['model'], 'template', L, 'last'))]:
            p = reprobe(edit.numpy(x), tmpl)
            o = original[(original.layer == L) & (original.pos == pos)].iloc[0]
            probes.append(dict(layer=L, position=pos, original_probe_acc=o.test_acc,
                               online_test_acc=reprobe(edit.numpy(live[pos][L]), tmpl)['test_acc'], **p))
        conditions = [('subj', 'leace', 0, subject), ('last', 'leace', 0, last)]
        for seed in range(5):
            u = np.random.default_rng(seed).standard_normal(X.shape[1]); u /= np.linalg.norm(u)
            conditions.append(('subj', 'norm_random', seed, NormMatched(subject, u, X[tr].astype(np.float64).mean(0))))
        for pos, method, seed, edit in conditions:
            with intervene(model, L, edit, positions=selectors if pos == 'subj' else None) as stats:
                scored = score_templates(model, tok, test, batch_size)
            assert scored.item_id.tolist() == base.item_id.tolist()
            scored = scored.assign(layer=L, position=pos, erasure=method, seed=seed,
                baseline_logit_diff=base.logit_diff, baseline_correct=base.correct,
                edit_l2=stats['edit_l2'], relative_edit_l2=stats['relative_edit_l2'])
            rows.append(scored)
        pd.concat(rows).to_csv(output / 'subject_item_scores.csv', index=False)
        pd.DataFrame(probes).to_csv(output / 'subject_reprobe.csv', index=False)
        print(f'layer {L} complete', flush=True)
    items, probes = pd.concat(rows), pd.DataFrame(probes)
    summarize(items, probes).to_csv(output / 'subject_summary.csv', index=False)
    dump(output / 'subject_metadata.json', dict(model=cfg['model'], revision=REVISION,
        repository_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        device=str(next(model.parameters()).device), dtype=str(next(model.parameters()).dtype),
        python=platform.python_version(), seed=0, random_seeds=list(range(5)), batch_size=batch_size,
        packages={p: importlib.metadata.version(p) for p in ['torch','transformers','numpy','pandas','scikit-learn','concept-erasure']},
        split_counts=tmpl.split.value_counts().to_dict(), split_lemma_counts={s:len(l) for s,l in zip(['train','val','test'],lemmas)},
        subject_position='last subject subtoken; BOS included; right padding',
        multi_subtoken_subjects=sum(len(s['subj']) > 1 for s in spans), cache_created=cache_created,
        source_hashes={p:hash_file(p) for p in ['src/run_subject.py','src/interventions.py','src/activations.py','data/agreement_template.jsonl','results/interventions/baseline_scores.csv']},
        cache_hashes={f'layer{L:02d}_{pos}.npy':hash_file(acts_path(cfg,cfg['model'],'template',L,pos)) for L in range(13) for pos in ['subj','last']},
        bootstrap='2000 paired noun-lemma cluster resamples; seven test lemmas; descriptive intervals', status='complete'))
    precision_check(model, tok, tmpl, test, live, base, output, batch_size)
    plot(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/mechanism'))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--precision-only', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.plot_only:
            plot(args.output)
        elif args.precision_only:
            import os
            os.chdir(ROOT)
            torch.manual_seed(0); torch.set_num_threads(4)
            cfg = load_config()
            path = snapshot_download(cfg['model'], revision=REVISION, local_files_only=True,
                                     allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])
            tok, model = load_model(path)
            tmpl = align_templates(load_data(cfg['data_dir']), item_ids(cfg, cfg['model'], 'template'))
            test = tmpl[tmpl.split == 'test'].reset_index(drop=True)
            live = extract(model, tok, tmpl, ['subj'], args.batch_size)
            base = score_templates(model, tok, test, args.batch_size)
            saved = pd.read_csv(args.output / 'baseline_scores.csv')
            assert base.item_id.tolist() == saved.item_id.tolist()
            np.testing.assert_allclose(base.logit_diff, saved.logit_diff, atol=.005, rtol=0)
            precision_check(model, tok, tmpl, test, live, base, args.output, args.batch_size)
        else:
            run(args.output, args.batch_size)


if __name__ == '__main__':
    main()
