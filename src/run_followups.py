"""Track A follow-ups at the last token (docs/plan.md). Run: python -m src.run_followups <task>.

Tasks:
  error_direction   B1: which number the model prefers after erasure (no model run)
  sweep             B5 layer 0, B3 norm-matched random controls, B4 downstream recovery
  windows           E3: LEACE at every layer of a window [start, end], erasers refitted in sequence
  attention         E5: attention from the last token to subject/attractor; attention knockouts
  collateral        B2: how much each edit changes the next-token distribution beyond the verbs

Outputs go to results/followups/. Reads the completed causal run in results/interventions/
(erasers, baseline, per-item scores); never writes there.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import ROOT, load_config
from .data import load_data
from .plots import AQUA, BLUE, GRAY, INK, LINE, MUTED, ORANGE, STYLE, _layers

CAUSAL = Path('results/interventions')
OUT = Path('results/followups')
REVISION = '50f5173d932e8e61f858120bcb800b97af589f46'   # snapshot used by the causal run
SEEDS = tuple(range(5))
NORM_STYLE = {'norm_random': dict(color=GRAY, ls='--', label='random, LEACE-norm-matched'),
              'norm_random_data': dict(color=INK, ls=':', label='on-distribution, LEACE-norm-matched')}


def _cluster_ci(df, stat, n_boot=2000, seed=0):
    """Descriptive 95% interval from resampling whole subject-noun lemmas (seven test lemmas)."""
    groups = [g for _, g in df.groupby('subject_lemma')]
    rng = np.random.default_rng(seed)
    draws = [stat(pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
             for _ in range(n_boot)]
    return np.quantile(np.asarray(draws), [.025, .975], axis=0)


def _number_effects(g):
    """Plural preference = logit(plural verb) - logit(singular verb), regressed on +/-1 codes.

    Balanced 2x2 (subject x attractor number), so each effect is a difference of cell means:
    subject = plural-minus-singular subject, attractor = plural-minus-singular attractor,
    bias = mean preference (positive = toward plural verb).
    """
    X = np.column_stack([np.ones(len(g)), 2 * g.subject_number - 1, 2 * g.attractor_number - 1])
    b = np.linalg.lstsq(X, g.pl_pref.to_numpy(), rcond=None)[0]
    return np.array([b[0], 2 * b[1], 2 * b[2]])


def error_direction(output=OUT):
    """B1. After erasure, does the model follow the attractor's number or a default verb?"""
    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True)
    items = pd.read_csv(CAUSAL / 'causal_item_scores.csv')
    data = load_data(load_config()['data_dir'])
    items = items.merge(data[['item_id', 'attractor_number']], on='item_id', validate='many_to_one')
    items['pl_pref'] = np.where(items.subject_number == 1, items.logit_diff, -items.logit_diff)
    # Random seeds averaged within item, as in causal_method_summary.csv.
    items = (items.groupby(['layer', 'erasure', 'item_id', 'subject_lemma', 'condition',
                            'subject_number', 'attractor_number'], dropna=False)
             .agg(pl_pref=('pl_pref', 'mean'), correct=('correct', 'mean')).reset_index())
    att = items[items.attractor_number.notna()]
    rows = []
    for (L, method), g in att.groupby(['layer', 'erasure']):
        est, (lo, hi) = _number_effects(g), _cluster_ci(g, _number_effects)
        for i, name in enumerate(['bias', 'subject', 'attractor']):
            rows.append(dict(layer=L, erasure=method, effect=name, logits=est[i], ci_low=lo[i], ci_high=hi[i]))
    effects = pd.DataFrame(rows)
    effects.to_csv(out / 'error_direction_effects.csv', index=False)
    # Accuracy per design cell, including simple items (no attractor).
    items['attractor'] = items.attractor_number.map({0.: 'singular', 1.: 'plural'}).fillna('none')
    items['subject'] = items.subject_number.map({0: 'singular', 1: 'plural'})
    cells = (items.groupby(['layer', 'erasure', 'subject', 'attractor'])
             .agg(n=('item_id', 'size'), acc=('correct', 'mean'), mean_plural_pref=('pl_pref', 'mean'))
             .reset_index())
    cells.to_csv(out / 'error_direction_cells.csv', index=False)
    _plot_error_direction(effects, out / 'figures' / 'fig_error_direction')
    return effects, cells


def _plot_error_direction(effects, path):
    methods = ['leace', 'probe_dir', 'random_dir']
    look = {'subject': dict(color=INK, label='subject number'),
            'attractor': dict(color=AQUA, label='attractor number'),
            'bias': dict(color=GRAY, label='bias (+ = plural verb)')}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    base = effects[effects.erasure == 'none'].set_index(['effect', 'layer']).logits
    for ax, method in zip(axes, methods):
        e = effects[effects.erasure == method]
        for name, style in look.items():
            s = e[e.effect == name].sort_values('layer')
            ax.fill_between(s.layer, s.ci_low, s.ci_high, color=style['color'], alpha=.15, lw=0)
            ax.plot(s.layer, s.logits, **style, **LINE)
            ax.axhline(base[name].mean(), color=style['color'], lw=.7, ls=':', zorder=0)
        ax.axhline(0, color=MUTED, lw=.8)
        _layers(ax); ax.set_title(STYLE[method]['label'])
    axes[0].set_ylabel('effect on plural preference (logits)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, -.02), ncol=3)
    fig.text(.5, -.17,'Dotted lines: no erasure. Bands: 95% interval over held-out subject nouns.',
             ha='center', color=MUTED, fontsize=6.5)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{path}.{ext}')
    plt.close(fig)


class NormMatched:
    """Move each row along unit direction u by exactly the L2 norm of the LEACE edit of that row.

    Sign follows an ablation (toward the train mean along u), so the edit removes rather than adds
    the activation's component along u, then continues to the matched size.
    """

    def __init__(self, leace, u, mean):
        u = np.asarray(u, np.float64)
        self.leace, self.u = leace, torch.as_tensor(u / np.linalg.norm(u))
        self.mean = torch.as_tensor(np.asarray(mean, np.float64))

    def __call__(self, h):
        dtype = torch.float32 if h.device.type == 'mps' else torch.float64
        x = h.to(dtype)
        u, mu = self.u.to(h.device, dtype), self.mean.to(h.device, dtype)
        size = (self.leace(h).to(dtype) - x).norm(dim=1, keepdim=True)
        sign = -torch.sign((x - mu) @ u)
        sign[sign == 0] = 1
        return (x + sign[:, None] * size * u).to(h.dtype)

    def numpy(self, X):
        return self(torch.as_tensor(X, dtype=torch.float64)).float().numpy()


def data_direction(X, y, seed):
    """Difference of two train activations with the same subject number: on-distribution, number-free."""
    rng = np.random.default_rng(seed)
    label = rng.integers(2)
    i, j = rng.choice(np.flatnonzero(y == label), size=2, replace=False)
    return X[i].astype(np.float64) - X[j]


def sweep(output=OUT, batch_size=64):
    """B5 + B3 + B4 in one model session, matching the causal run's conventions.

    B5: none / LEACE / probe direction / random seeds at layer 0 (embeddings).
    B3: two LEACE-norm-matched random controls at layers 0-12, five seeds each.
    B4: erase at layer L (LEACE, probe direction, random seed 0), fresh linear probe at every L' >= L.
    """
    from huggingface_hub import snapshot_download
    from .activations import extract, item_ids, load_acts
    from .erasure import random_direction
    from .interventions import AffineEdit, align_templates, fit_edit, intervene, reprobe, score_templates
    from .probing import load_directions
    from .run_interventions import bootstrap
    from .scoring import load_model

    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True); (out / 'erasers').mkdir(exist_ok=True)
    torch.manual_seed(0); torch.set_num_threads(4)   # as in run_interventions
    cfg = load_config()
    data = load_data(cfg['data_dir'])
    tok, model = load_model(snapshot_download(cfg['model'], revision=REVISION,
                                              allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
    tmpl = align_templates(data, item_ids(cfg, cfg['model'], 'template'))
    test = tmpl[tmpl.split == 'test']
    tr = tmpl.split.to_numpy() == 'train'; y = tmpl.subject_number.to_numpy(int)
    directions = load_directions('results/probe_directions_pythia-160m.npz')['last']
    saved = pd.read_csv(CAUSAL / 'baseline_scores.csv')
    base = score_templates(model, tok, test, batch_size)
    assert base.item_id.tolist() == saved.item_id.tolist()
    err = float(np.abs(base.logit_diff - saved.logit_diff).max())
    # MPS kernels give ~2e-3 run-to-run differences (causal run: 1.9e-3 vs saved); margins are ~3.7.
    assert err < 5e-3, f'baseline differs from causal run: {err}'
    meta = dict(model=cfg['model'], revision=REVISION, baseline_max_abs_diff=err, seeds=list(SEEDS),
                device=str(next(model.parameters()).device), started=time.strftime('%Y-%m-%d %H:%M'))

    def edits_for(L, X):
        """Saved erasers from the causal run (layers 1-12); fitted the same way at layer 0."""
        def get(method, seed=0):
            path = CAUSAL / 'erasers' / f'layer{L:02d}_{method}_seed{seed}.npz'
            if path.exists():
                return AffineEdit.load(path)
            edit = fit_edit(X[tr], y[tr], method, directions[L], seed)
            edit.save(out / 'erasers' / f'layer{L:02d}_{method}_seed{seed}.npz')
            return edit
        return get

    def score(L, edit, method, seed):
        with intervene(model, L, edit) as stats:
            s = score_templates(model, tok, test, batch_size)
        assert s.item_id.tolist() == base.item_id.tolist()
        return s.assign(baseline_logit_diff=base.logit_diff, baseline_correct=base.correct,
                        edit_l2=stats['edit_l2'], relative_edit_l2=stats['relative_edit_l2'],
                        model=cfg['model'], pos='last', layer=L, erasure=method, seed=seed)

    items, downstream = [], []
    start = time.monotonic()
    for L in range(13):
        X = load_acts(cfg, cfg['model'], 'template', L, 'last')
        get = edits_for(L, X)
        leace = get('leace')
        conditions = []
        if L == 0:   # B5: the causal run started at layer 1
            conditions += [('leace', 0, leace), ('probe_dir', 0, get('probe_dir'))]
            conditions += [('random_dir', s, get('random_dir', s)) for s in SEEDS]
        mean = X[tr].astype(np.float64).mean(0)
        for s in SEEDS:   # B3
            conditions.append(('norm_random', s, NormMatched(leace, random_direction(X.shape[1], s), mean)))
            conditions.append(('norm_random_data', s, NormMatched(leace, data_direction(X[tr], y[tr], s), mean)))
        for method, seed, edit in conditions:
            items.append(score(L, edit, method, seed))
        # B4: recovery after erasing at L, probed at every later layer.
        for method, edit in [('leace', leace), ('probe_dir', get('probe_dir')), ('random_dir', get('random_dir', 0))]:
            with intervene(model, L, edit):
                online = extract(model, tok, tmpl, ['last'], batch_size)['last']
            for L2 in range(L, 13):
                downstream.append(dict(erase_layer=L, erasure=method, probe_layer=L2, **reprobe(online[L2], tmpl)))
        print(f'layer {L} done ({time.monotonic() - start:.0f}s)', flush=True)
        pd.concat(items, ignore_index=True).to_csv(out / 'sweep_item_scores.csv', index=False)
        pd.DataFrame(downstream).to_csv(out / 'downstream_reprobe_all.csv', index=False)

    items = pd.concat(items, ignore_index=True)
    rows = []
    for (L, method), g in items.groupby(['layer', 'erasure']):
        per_seed = g.groupby('seed').apply(lambda s: 1 - s.logit_diff.mean() / s.baseline_logit_diff.mean())
        a = g.groupby(['item_id', 'subject_lemma']).agg(
            logit_diff=('logit_diff', 'mean'), baseline_logit_diff=('baseline_logit_diff', 'first'),
            correct=('correct', 'mean'), baseline_correct=('baseline_correct', 'first')).reset_index()
        rows.append(dict(layer=L, erasure=method, n_seeds=g.seed.nunique(), acc=g.correct.mean(),
                         effect=per_seed.mean(), effect_seed_sd=per_seed.std(ddof=1) if len(per_seed) > 1 else 0.,
                         mean_edit_l2=g.edit_l2.mean(), **bootstrap(a)))
    pd.DataFrame(rows).to_csv(out / 'sweep_summary.csv', index=False)
    meta.update(runtime_seconds=time.monotonic() - start, status='complete')
    (out / 'sweep_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    plot_sweep(out)


def plot_sweep(output=OUT):
    """Norm-matched controls next to the causal run, and the recovery heatmaps."""
    out = Path(output)
    causal = pd.read_csv(CAUSAL / 'causal_method_summary.csv')
    sweep = pd.read_csv(out / 'sweep_summary.csv')
    allm = pd.concat([causal[['layer', 'erasure', 'effect', 'effect_ci_low', 'effect_ci_high', 'acc', 'mean_edit_l2']],
                      sweep[['layer', 'erasure', 'effect', 'effect_ci_low', 'effect_ci_high', 'acc', 'mean_edit_l2']]])
    allm = allm[allm.erasure != 'none']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    look = {m: {**STYLE[m]} for m in ['leace', 'probe_dir', 'random_dir']}
    look.update(NORM_STYLE)
    for method, style in look.items():
        d = allm[allm.erasure == method].sort_values('layer')
        axes[0].plot(d.layer, d.effect, **{**LINE, **style})
        axes[0].fill_between(d.layer, d.effect_ci_low, d.effect_ci_high, color=style['color'], alpha=.12, lw=0)
        axes[1].plot(d.layer, d.mean_edit_l2, **{**LINE, **style})
    axes[0].axhline(0, color=MUTED, lw=.8)
    axes[0].set(title='a  Behavioral effect', ylabel='fraction of logit diff removed')
    axes[1].set(title='b  Edit size', ylabel='mean L2 norm of edit')
    for ax in axes:
        _layers(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, -.02), ncol=3)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(out / 'figures' / f'fig_norm_matched.{ext}')
    plt.close(fig)

    down = pd.read_csv(out / 'downstream_reprobe_all.csv')
    methods = ['leace', 'probe_dir', 'random_dir']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, method in zip(axes, methods):
        grid = down[down.erasure == method].pivot(index='erase_layer', columns='probe_layer', values='test_acc')
        im = ax.imshow(grid.reindex(index=range(13), columns=range(13)), cmap='Blues', vmin=.5, vmax=1,
                       origin='lower', aspect='equal')
        ax.set_title(STYLE[method]['label']); ax.set_xlabel('probe layer'); ax.grid(False)
        ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
    axes[0].set_ylabel('erasure layer')
    fig.colorbar(im, ax=axes, shrink=.8, pad=.04, label='fresh probe test accuracy')
    axes[2].set_title('random direction')
    for ext in ['png', 'pdf']:
        fig.savefig(out / 'figures' / f'fig_recovery_heatmap.{ext}')
    plt.close(fig)


def windows(output=OUT, batch_size=64, seed=0):
    """E3. Erase subject number at the last token at every layer start..end (1 <= start <= end <= 12).

    The eraser for layer k is refitted on train activations that already carry the edits at
    start..k-1, so number is linearly erased at every layer of the window (the saved erasers were
    fitted on unedited activations). Records, for each start and k: fresh-probe accuracy at k
    before its own eraser (recovery despite all earlier erasures) and after it; behavior for
    window [start, k]; and a norm-matched random control with the same window.
    """
    from contextlib import ExitStack
    from huggingface_hub import snapshot_download
    from .activations import extract, item_ids
    from .erasure import random_direction
    from .interventions import align_templates, fit_edit, intervene, reprobe, score_templates
    from .run_interventions import bootstrap
    from .scoring import load_model

    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); torch.set_num_threads(4)
    cfg = load_config()
    data = load_data(cfg['data_dir'])
    tok, model = load_model(snapshot_download(cfg['model'], revision=REVISION,
                                              allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
    tmpl = align_templates(data, item_ids(cfg, cfg['model'], 'template'))
    test = tmpl[tmpl.split == 'test']
    tr = tmpl.split.to_numpy() == 'train'; y = tmpl.subject_number.to_numpy(int)
    saved = pd.read_csv(CAUSAL / 'baseline_scores.csv')
    base = score_templates(model, tok, test, batch_size)
    err = float(np.abs(base.logit_diff - saved.logit_diff).max())
    assert base.item_id.tolist() == saved.item_id.tolist() and err < 5e-3, err

    def run_with(edits, fn):
        with ExitStack() as stack:
            for L, edit in edits:
                stack.enter_context(intervene(model, L, edit))
            return fn()

    def summary(scored, **keys):
        scored = scored.assign(baseline_logit_diff=base.logit_diff, baseline_correct=base.correct)
        return dict(**keys, acc=scored.correct.mean(),
                    effect=1 - scored.logit_diff.mean() / scored.baseline_logit_diff.mean(), **bootstrap(scored))

    rows, recovery = [], []
    start_time = time.monotonic()
    for start in range(1, 13):
        erasers, controls = [], []
        for k in range(start, 13):
            online = run_with(erasers, lambda: extract(model, tok, tmpl, ['last'], batch_size)['last'])[k]
            edit = fit_edit(online[tr], y[tr], 'leace')
            u = random_direction(online.shape[1], seed)
            erasers.append((k, edit))
            controls.append((k, NormMatched(edit, u, online[tr].astype(np.float64).mean(0))))
            recovery.append(dict(start=start, layer=k, acc_before=reprobe(online, tmpl)['test_acc'],
                                 acc_after=reprobe(edit.numpy(online), tmpl)['test_acc']))
            score = lambda: score_templates(model, tok, test, batch_size)
            rows.append(summary(run_with(erasers, score), start=start, end=k, erasure='leace'))
            rows.append(summary(run_with(controls, score), start=start, end=k, erasure='norm_random'))
        print(f'start {start} done ({time.monotonic() - start_time:.0f}s)', flush=True)
        pd.DataFrame(rows).to_csv(out / 'window_effects.csv', index=False)
        pd.DataFrame(recovery).to_csv(out / 'window_recovery.csv', index=False)
    meta = dict(model=cfg['model'], revision=REVISION, baseline_max_abs_diff=err, control_seed=seed,
                runtime_seconds=time.monotonic() - start_time, status='complete')
    (out / 'window_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    plot_windows(out)


def plot_windows(output=OUT):
    out = Path(output)
    eff = pd.read_csv(out / 'window_effects.csv')
    rec = pd.read_csv(out / 'window_recovery.csv')
    single = pd.read_csv(CAUSAL / 'causal_method_summary.csv').query("erasure == 'leace'").set_index('layer')
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    # a: windows that end at layer 12 vs. that layer only, and windows starting at 1.
    ax = axes[0]
    w = eff[eff.erasure == 'leace']
    for start, style in [(1, dict(color=BLUE, label='erase layers 1..end')),
                         (7, dict(color=ORANGE, label='erase layers 7..end'))]:
        d = w[w.start == start].sort_values('end')
        ax.plot(d.end, d.effect, **{**LINE, **style})
    ax.plot(single.index, single.effect, **{**LINE, 'color': INK, 'ls': '--', 'label': 'erase layer end only'})
    c = eff[(eff.erasure == 'norm_random') & (eff.start == 1)].sort_values('end')
    ax.plot(c.end, c.effect, **{**LINE, 'color': GRAY, 'label': 'norm-matched random, 1..end'})
    ax.axhline(0, color=MUTED, lw=.8)
    _layers(ax); ax.set_xlabel('last erased layer (end)'); ax.set_ylabel('fraction of logit diff removed')
    ax.set_title('a  Behavioral effect')
    handles, labels = ax.get_legend_handles_labels()
    # b: effect heatmap over windows.
    grid = w.pivot(index='start', columns='end', values='effect').reindex(index=range(1, 13), columns=range(1, 13))
    im = axes[1].imshow(grid, cmap='Blues', vmin=0, vmax=1, origin='lower', extent=(.5, 12.5, .5, 12.5), aspect='auto')
    axes[1].set(title='b  Effect by window', xlabel='end layer', ylabel='start layer')
    fig.colorbar(im, ax=axes[1], shrink=.8, label='effect')
    # c: decodability at each layer before its own eraser, given all earlier erasures in the window.
    grid = rec.pivot(index='start', columns='layer', values='acc_before').reindex(index=range(1, 13), columns=range(1, 13))
    im = axes[2].imshow(grid, cmap='Blues', vmin=.5, vmax=1, origin='lower', extent=(.5, 12.5, .5, 12.5), aspect='auto')
    axes[2].set(title='c  Number re-appearing', xlabel='layer (before its eraser)', ylabel='start layer')
    fig.colorbar(im, ax=axes[2], shrink=.8, label='fresh probe test acc')
    for ax in axes[1:]:
        ax.grid(False); ax.set_xticks(range(2, 13, 2)); ax.set_yticks(range(2, 13, 2))
    fig.tight_layout()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .02), ncol=4)
    for ext in ['png', 'pdf']:
        fig.savefig(out / 'figures' / f'fig_windows.{ext}')
    plt.close(fig)


def token_spans(tok, df):
    """Per item, indices into BOS + prefix: subject noun tokens, attractor noun tokens
    (empty for simple items), determiner 'The' (index 1, control) and the last token."""
    spans = []
    for r in df.itertuples():
        offs = tok(r.prefix, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        cover = lambda a, b: [1 + i for i, (x, y) in enumerate(offs) if x < b and y > a]
        subj = cover(r.subj_char_start, r.subj_char_end)
        attr = []
        if isinstance(r.attractor, str):
            a = r.prefix.find(r.attractor, int(r.subj_char_end))
            assert a >= 0
            attr = cover(a, a + len(r.attractor))
        assert r.prefix.startswith('The ') and 1 not in subj and subj
        spans.append(dict(subj=subj, attr=attr, det=[1], last=len(offs)))
    return spans


class AttentionKnockout:
    """Eager attention with a custom additive mask: causal + padding, minus blocked (query, key) pairs.

    `blocked(rows, spans, T)` returns a bool [B, T, T] tensor of query->key pairs to cut at the
    layers in `layers`. Also records attention weights when `record` is a dict.
    """

    def __init__(self, model, layers=(), blocked=None, record=None):
        from .activations import get_blocks
        self.model, self.layers, self.blocked, self.record = model, set(layers), blocked, record
        self.blocks = get_blocks(model)
        self.handles = []

    def __enter__(self):
        state = self.state = {}

        def top(mod, args, kwargs):
            state['mask2d'] = kwargs['attention_mask'].bool()

        def pre(mod, args, kwargs, L):
            m = state['mask2d']
            B, T = m.shape
            allowed = torch.ones(T, T, dtype=torch.bool, device=m.device).tril()[None] & m[:, None, :]
            if L in self.layers and self.blocked is not None:
                allowed &= ~state['blocked']
            add = torch.zeros(B, 1, T, T, device=m.device)
            add.masked_fill_(~allowed[:, None], torch.finfo(torch.float32).min)
            kwargs['attention_mask'] = add
            return args, kwargs

        def post(mod, args, out, L):
            if self.record is not None:
                self.record.setdefault(L, []).append(out[1].detach().float().cpu())

        self.handles.append(self.model.register_forward_pre_hook(top, with_kwargs=True))
        for i, block in enumerate(self.blocks):
            L = i + 1   # block i writes layer L, matching the activation convention
            self.handles.append(block.attention.register_forward_pre_hook(
                lambda mod, a, k, L=L: pre(mod, a, k, L), with_kwargs=True))
            self.handles.append(block.attention.register_forward_hook(lambda mod, a, o, L=L: post(mod, a, o, L)))
        return self

    def set_batch(self, spans, T, device):
        if self.blocked is not None:
            self.state['blocked'] = self.blocked(spans, T).to(device)

    def __exit__(self, *exc):
        for h in reversed(self.handles):
            h.remove()


@torch.no_grad()
def score_knockout(model, tok, df, spans, ko, batch_size=64):
    """Same readout as interventions.score_templates, with per-batch knockout masks."""
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(df), batch_size):
        b, sp = df.iloc[s:s + batch_size], spans[s:s + batch_size]
        seqs = [encode(tok, p) for p in b.prefix]
        T = max(map(len, seqs))
        ids = torch.full((len(b), T), tok.eos_token_id, dtype=torch.long, device=dev)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(seqs):
            ids[j, :len(seq)] = torch.tensor(seq, device=dev); mask[j, :len(seq)] = 1
        ko.set_batch(sp, T, dev)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        rows = torch.arange(len(b), device=dev)
        last = logits[rows, mask.sum(1) - 1].float()
        good = torch.tensor([tok.encode(' ' + w, add_special_tokens=False)[0] for w in b.good_word], device=dev)
        bad = torch.tensor([tok.encode(' ' + w, add_special_tokens=False)[0] for w in b.bad_word], device=dev)
        out.extend((last[rows, good] - last[rows, bad]).cpu().tolist())
    res = df[['item_id', 'subject_lemma', 'condition', 'congruent', 'subject_number']].copy().reset_index(drop=True)
    res['logit_diff'] = out
    res['correct'] = res.logit_diff > 0
    return res


def encode(tok, prefix):
    from .scoring import encode_prefix
    return encode_prefix(tok, prefix)


def block_pairs(queries, keys):
    """Build blocked(spans, T): cut attention from query positions to key positions per item.

    queries: 'last' (final prefix token) or 'after' (every token after the key span).
    keys: 'subj' or 'det'.
    """
    def blocked(spans, T):
        m = torch.zeros(len(spans), T, T, dtype=torch.bool)
        for j, s in enumerate(spans):
            k = s[keys]
            # Only queries strictly after the key span: in simple items the subject is the last token,
            # and cutting a token's attention to itself is not the pathway in question.
            q = [s['last']] if queries == 'last' else list(range(max(k) + 1, s['last'] + 1))
            q = [i for i in q if i > max(k)]
            if q:
                m[j, torch.tensor(q, dtype=torch.long)[:, None], torch.tensor(k, dtype=torch.long)[None, :]] = True
        return m
    return blocked


def attention(output=OUT, batch_size=64):
    """E5. (a) Attention weights from the last token; (b) knockouts of attention to the subject.

    Knockouts (all heads), each with the determiner 'The' as a matched control key:
      last_single   last token -> subject, at one layer L
      last_all      last token -> subject, at every layer
      after_from    every later token -> subject, at layers L..12 (subject unreadable from L on)
    """
    from huggingface_hub import snapshot_download
    from .activations import item_ids
    from .interventions import align_templates, score_templates
    from .run_interventions import bootstrap
    from .scoring import load_model

    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); torch.set_num_threads(4)
    cfg = load_config()
    data = load_data(cfg['data_dir'])
    tok, model = load_model(snapshot_download(cfg['model'], revision=REVISION,
                                              allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
    model.set_attn_implementation('eager')   # explicit weights and an additive mask we control
    tmpl = align_templates(data, item_ids(cfg, cfg['model'], 'template'))
    test = tmpl[tmpl.split == 'test'].reset_index(drop=True)
    spans = token_spans(tok, test)
    saved = pd.read_csv(CAUSAL / 'baseline_scores.csv')
    record = {}
    with AttentionKnockout(model, record=record) as ko:
        base = score_knockout(model, tok, test, spans, ko, batch_size)
    err = float(np.abs(base.logit_diff - saved.logit_diff).max())
    assert base.item_id.tolist() == saved.item_id.tolist() and err < 5e-3, f'eager + custom mask vs saved: {err}'

    # (a) Attention weights from the last token, per layer and head.
    rows = []
    for L, batches in record.items():
        offset = 0
        for W in batches:   # [B, H, T, T]
            for j in range(W.shape[0]):
                s, item = spans[offset + j], test.iloc[offset + j]
                q = W[j, :, s['last']]
                for target in ['subj', 'attr', 'det']:
                    if s[target]:
                        rows.append(dict(layer=L, condition=item.condition, target=target, item_id=item.item_id,
                                         **{f'h{h}': float(q[h, s[target]].sum()) for h in range(W.shape[1])}))
                rows.append(dict(layer=L, condition=item.condition, target='bos', item_id=item.item_id,
                                 **{f'h{h}': float(q[h, 0]) for h in range(W.shape[1])}))
            offset += W.shape[0]
    weights = pd.DataFrame(rows)
    heads = [c for c in weights.columns if c.startswith('h')]
    weights.groupby(['layer', 'condition', 'target'])[heads].mean().reset_index().to_csv(
        out / 'attention_weights.csv', index=False)

    # (b) Knockouts.
    def run(name, queries, keys, layers, L):
        with AttentionKnockout(model, layers=layers, blocked=block_pairs(queries, keys)) as ko:
            s = score_knockout(model, tok, test, spans, ko, batch_size)
        s = s.assign(baseline_logit_diff=base.logit_diff, baseline_correct=base.correct)
        res = dict(knockout=name, key=keys, layer=L, acc=s.correct.mean(),
                   effect=1 - s.logit_diff.mean() / s.baseline_logit_diff.mean(), **bootstrap(s))
        for cond, g in s.groupby('condition'):
            res[f'acc_{cond}'] = g.correct.mean()
            res[f'effect_{cond}'] = 1 - g.logit_diff.mean() / g.baseline_logit_diff.mean()
        return res

    results = []
    for keys in ['subj', 'det']:
        for L in range(1, 13):
            results.append(run('last_single', 'last', keys, [L], L))
            results.append(run('after_from', 'after', keys, range(L, 13), L))
        results.append(run('last_all', 'last', keys, range(1, 13), 0))
        results.append(run('after_all', 'after', keys, range(1, 13), 0))
        print(f'{keys} done', flush=True)
    knock = pd.DataFrame(results)
    knock.to_csv(out / 'attention_knockout.csv', index=False)
    (out / 'attention_metadata.json').write_text(json.dumps(dict(
        model=cfg['model'], revision=REVISION, attn_implementation='eager',
        eager_vs_saved_baseline_max_abs_diff=err), indent=2) + '\n')
    plot_attention(out)


def plot_attention(output=OUT):
    out = Path(output)
    w = pd.read_csv(out / 'attention_weights.csv')
    k = pd.read_csv(out / 'attention_knockout.csv')
    heads = [c for c in w.columns if c.startswith('h')]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    # a: per-head attention from last token to subject (all conditions with a subject span).
    subj = w[w.target == 'subj'].groupby('layer')[heads].mean().reindex(range(1, 13))
    im = axes[0].imshow(subj.to_numpy(), cmap='Blues', vmin=0, origin='lower', aspect='auto',
                        extent=(-.5, len(heads) - .5, .5, 12.5))
    axes[0].set(title='a  Last token → subject', xlabel='head', ylabel='layer')
    axes[0].grid(False); axes[0].set_yticks(range(2, 13, 2))
    fig.colorbar(im, ax=axes[0], shrink=.8, label='attention weight')
    # b: max-head attention to subject vs attractor (rc only, where the last token is not the attractor).
    ax = axes[1]
    for target, cond, style in [('subj', 'rc', dict(color=INK, label='subject (rc)')),
                                ('attr', 'rc', dict(color=AQUA, label='attractor (rc)')),
                                ('subj', 'pp', dict(color=INK, ls='--', label='subject (pp)'))]:
        d = w[(w.target == target) & (w.condition == cond)].set_index('layer')[heads].max(axis=1).sort_index()
        ax.plot(d.index, d.values, **{**LINE, **style})
    _layers(ax); ax.set(title='b  Strongest head', ylabel='attention weight', ylim=(0, 1.05))
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.33), fontsize=6, ncol=1)
    # c: knockout accuracy. Accuracy, not margin: blocking 'The' early shrinks margins on every item
    # (simple items too) but keeps agreement; blocking the subject sends agreement to chance.
    _knockout_panel(axes[2], k, 'c  Attention knockout')
    axes[2].legend(loc='upper center', bbox_to_anchor=(.5, -.33), fontsize=6, ncol=1)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(out / 'figures' / f'fig_attention.{ext}')
    plt.close(fig)
    # Panel c alone, sized for the report.
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    _knockout_panel(ax, k, 'Attention knockout')
    ax.legend(loc='upper center', bbox_to_anchor=(.45, -.27), fontsize=6)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(out / 'figures' / f'fig_attention_knockout.{ext}')
    plt.close(fig)


def _knockout_panel(ax, k, title):
    for name, key, style in [('last_single', 'subj', dict(color=BLUE, label='last → subject, layer L only')),
                             ('after_from', 'subj', dict(color=ORANGE, label='all later tokens → subject, layers L–12')),
                             ('after_from', 'det', dict(color=GRAY, label='all later tokens → "The", layers L–12'))]:
        d = k[(k.knockout == name) & (k.key == key)].sort_values('layer')
        ax.plot(d.layer, d.acc, **{**LINE, **style})
    ax.axhline(.5, color=MUTED, lw=.8, ls=(0, (3, 3)))
    _layers(ax); ax.set(title=title, ylabel='agreement accuracy', ylim=(.4, 1.02))


@torch.no_grad()
def last_logprobs(model, tok, df, batch_size=64):
    """Log-softmax over the vocabulary at each row's last prefix token, [N, V] float32 on CPU."""
    dev = next(model.parameters()).device
    out = []
    for s in range(0, len(df), batch_size):
        seqs = [encode(tok, p) for p in df.prefix.iloc[s:s + batch_size]]
        ids = torch.full((len(seqs), max(map(len, seqs))), tok.eos_token_id, dtype=torch.long, device=dev)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(seqs):
            ids[j, :len(seq)] = torch.tensor(seq, device=dev); mask[j, :len(seq)] = 1
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        out.append(logits[torch.arange(len(seqs), device=dev), mask.sum(1) - 1].float().log_softmax(-1).cpu())
    return torch.cat(out)


def collateral_stats(lp0, lp1, verbs, good, bad):
    """Per-item measures of how an edit changes the next-token distribution (natural log units).

    kl_full:   KL(unedited || edited) over the whole vocabulary.
    kl_other:  same KL after removing the six agreement verbs and renormalizing: change *outside* agreement.
    verb_mass: change in total probability on the six verbs.
    d_good / d_bad: change in log-probability of the correct / incorrect verb.
    top1_other_same: whether the most likely non-verb token is unchanged.
    """
    p0 = lp0.exp()
    keep = torch.ones(lp0.shape[1], dtype=torch.bool); keep[verbs] = False
    o0 = lp0[:, keep] - torch.logsumexp(lp0[:, keep], 1, keepdim=True)
    o1 = lp1[:, keep] - torch.logsumexp(lp1[:, keep], 1, keepdim=True)
    rows = torch.arange(len(lp0))
    return pd.DataFrame(dict(
        kl_full=(p0 * (lp0 - lp1)).sum(1).numpy(),
        kl_other=(o0.exp() * (o0 - o1)).sum(1).numpy(),
        verb_mass=(lp1[:, verbs].exp().sum(1) - p0[:, verbs].sum(1)).numpy(),
        d_good=(lp1[rows, good] - lp0[rows, good]).numpy(),
        d_bad=(lp1[rows, bad] - lp0[rows, bad]).numpy(),
        top1_other_same=(o0.argmax(1) == o1.argmax(1)).numpy()))


def collateral(output=OUT, batch_size=64):
    """B2. Collateral damage of each last-token edit (same erasers/controls as the causal run and B3)."""
    from huggingface_hub import snapshot_download
    from .activations import item_ids, load_acts
    from .data import TARGET_VERBS
    from .erasure import random_direction
    from .interventions import AffineEdit, align_templates, intervene
    from .scoring import load_model

    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); torch.set_num_threads(4)
    cfg = load_config()
    data = load_data(cfg['data_dir'])
    tok, model = load_model(snapshot_download(cfg['model'], revision=REVISION,
                                              allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
    tmpl = align_templates(data, item_ids(cfg, cfg['model'], 'template'))
    test = tmpl[tmpl.split == 'test'].reset_index(drop=True)
    tr = tmpl.split.to_numpy() == 'train'; y = tmpl.subject_number.to_numpy(int)
    tid = lambda w: tok.encode(' ' + w, add_special_tokens=False)[0]
    verbs = [tid(w) for pair in TARGET_VERBS for w in pair]
    good = torch.tensor([tid(w) for w in test.good_word]); bad = torch.tensor([tid(w) for w in test.bad_word])
    lp0 = last_logprobs(model, tok, test, batch_size)
    saved = pd.read_csv(CAUSAL / 'baseline_scores.csv')
    ld = (lp0[torch.arange(len(test)), good] - lp0[torch.arange(len(test)), bad]).numpy()
    err = float(np.abs(ld - saved.logit_diff.to_numpy()).max())
    assert test.item_id.tolist() == saved.item_id.tolist() and err < 5e-3, err

    def load(L, method, seed=0):
        for folder in [CAUSAL / 'erasers', out / 'erasers']:
            path = folder / f'layer{L:02d}_{method}_seed{seed}.npz'
            if path.exists():
                return AffineEdit.load(path)
        raise FileNotFoundError(f'Run the sweep task first: no eraser for layer {L} {method} {seed}')

    rows = []
    for L in range(13):
        X = load_acts(cfg, cfg['model'], 'template', L, 'last')
        leace, mean = load(L, 'leace'), X[tr].astype(np.float64).mean(0)
        conditions = [('leace', 0, leace), ('probe_dir', 0, load(L, 'probe_dir'))]
        for s in SEEDS:
            conditions += [('random_dir', s, load(L, 'random_dir', s)),
                           ('norm_random', s, NormMatched(leace, random_direction(X.shape[1], s), mean)),
                           ('norm_random_data', s, NormMatched(leace, data_direction(X[tr], y[tr], s), mean))]
        for method, seed, edit in conditions:
            with intervene(model, L, edit):
                lp1 = last_logprobs(model, tok, test, batch_size)
            st = collateral_stats(lp0, lp1, verbs, good, bad)
            rows.append(dict(layer=L, erasure=method, seed=seed, **st.mean().to_dict()))
        print(f'layer {L} done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / 'collateral_seeds.csv', index=False)
    res.groupby(['layer', 'erasure']).mean(numeric_only=True).drop(columns='seed').reset_index().to_csv(
        out / 'collateral.csv', index=False)
    (out / 'collateral_metadata.json').write_text(json.dumps(dict(
        model=cfg['model'], revision=REVISION, baseline_max_abs_diff=err, verbs=verbs), indent=2) + '\n')
    plot_collateral(out)


def plot_collateral(output=OUT):
    out = Path(output)
    c = pd.read_csv(out / 'collateral.csv')
    look = {m: {**STYLE[m]} for m in ['leace', 'probe_dir', 'random_dir']}
    look.update(NORM_STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    panels = [('kl_full', 'a  Whole distribution', 'KL from unedited (nats)'),
              ('kl_other', 'b  Excluding agreement verbs', 'KL from unedited (nats)')]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for m, style in look.items():
            d = c[c.erasure == m].sort_values('layer')
            ax.plot(d.layer, d[col], **{**LINE, **style})
        _layers(ax); ax.set(title=title, ylabel=ylabel)
    ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes[:2]:
        ax.set_ylim(0, ymax)
    ax = axes[2]
    for m in ['leace', 'probe_dir']:
        d = c[c.erasure == m].sort_values('layer')
        ax.plot(d.layer, d.d_good, **{**LINE, **STYLE[m], 'label': f'{STYLE[m]["label"]}: correct verb'})
        ax.plot(d.layer, d.d_bad, **{**LINE, **STYLE[m], 'ls': '--', 'mfc': 'white', 'label': f'{STYLE[m]["label"]}: wrong verb'})
    ax.axhline(0, color=MUTED, lw=.8)
    ax.text(.5, 1.2, 'wrong verb (dashed)', color=INK, fontsize=6.5)
    ax.text(.5, -.9, 'correct verb (solid)', color=INK, fontsize=6.5)
    _layers(ax); ax.set(title='c  Verb log-probabilities', ylabel='change in log-probability')
    h1, l1 = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h1, l1, loc='upper center', bbox_to_anchor=(.5, .02), ncol=3, fontsize=6)
    for ext in ['png', 'pdf']:
        fig.savefig(out / 'figures' / f'fig_collateral.{ext}')
    plt.close(fig)


TASKS = {'error_direction': error_direction, 'sweep': sweep, 'plot_sweep': plot_sweep,
         'windows': windows, 'plot_windows': plot_windows, 'attention': attention, 'plot_attention': plot_attention,
         'collateral': collateral, 'plot_collateral': plot_collateral}


def main():
    import os
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('--output', default=str(OUT))
    args = parser.parse_args()
    os.chdir(ROOT)
    TASKS[args.task](args.output)


if __name__ == '__main__':
    main()
