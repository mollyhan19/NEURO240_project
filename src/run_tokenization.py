"""P1: tokenization audit and robustness to multi-token nouns (docs/plan.md).

Pythia uses the GPT-NeoX tokenizer. Some nouns split into several tokens, which changes which
token `subj` reads (the subject's final subtoken) and gives an attractor two positions.

1. Audit: every distinct word in the template prefixes, tokenized with a leading space.
2. Probe robustness: refit subject- and last-token probes (same C grid and val selection as
   probing.py) on all items and with affected items excluded from every split. Compare test
   accuracy on the shared clean test items and the cosine of the raw probe directions.
3. Result robustness: recompute headline numbers from saved item-level scores with affected test
   items dropped. No new model runs.

Run: python -m src.run_tokenization. Outputs: results/mechanism/tokenization/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import load_data

OUT = Path('results/mechanism/tokenization')
N_LAYERS = 13


def audit(tok, tmpl):
    """One row per multi-token prefix word: tokens and how it is used (subject / attractor / other)."""
    rows = []
    for w in sorted({w for p in tmpl.prefix for w in p.split()}):
        pieces = tok.tokenize(' ' + w)
        if len(pieces) == 1:
            continue
        for role in ('subject', 'attractor'):
            for split, n in tmpl[tmpl[role] == w].split.value_counts().items():
                rows.append(dict(word=w, tokens=' '.join(pieces), role=role, split=split, n_items=int(n)))
    return pd.DataFrame(rows, columns=['word', 'tokens', 'role', 'split', 'n_items'])


def affected_mask(tmpl, words):
    return (tmpl.subject.isin(words) | tmpl.attractor.isin(words)).to_numpy()


def fit_probe(X, y, split, keep):
    """probing.py procedure on rows `keep`: C chosen on val, refit on train. Returns (probe, C)."""
    from .probing import CS, accuracy, fit
    tr, va = keep & (split == 'train'), keep & (split == 'val')
    vals = {C: accuracy(fit(X[tr], y[tr], C), X[va], y[va]) for C in CS}
    C = max(CS, key=lambda c: (vals[c], -c))
    return fit(X[tr], y[tr], C), C


def probe_robustness(cfg, tmpl, bad):
    from .activations import load_acts
    from .probing import accuracy, raw_direction
    split, y = tmpl.split.to_numpy(), tmpl.subject_number.to_numpy(int)
    clean_test = (split == 'test') & ~bad
    rows = []
    for pos in ('subj', 'last'):
        for L in range(N_LAYERS):
            X = load_acts(cfg, cfg['model'], 'template', L, pos)
            full, C_full = fit_probe(X, y, split, np.ones(len(y), bool))
            excl, C_excl = fit_probe(X, y, split, ~bad)
            w_full, w_excl = raw_direction(full)[0], raw_direction(excl)[0]
            rows.append(dict(pos=pos, layer=L, C_full=C_full, C_excluded=C_excl,
                             test_acc_full=accuracy(full, X[split == 'test'], y[split == 'test']),
                             clean_test_acc_full=accuracy(full, X[clean_test], y[clean_test]),
                             clean_test_acc_excluded=accuracy(excl, X[clean_test], y[clean_test]),
                             cosine_full_vs_excluded=float(w_full @ w_excl / np.linalg.norm(w_full) / np.linalg.norm(w_excl))))
    return pd.DataFrame(rows)


def result_robustness(bad_ids):
    """Headline numbers on the original test cohort vs with affected test items dropped."""
    rows = []

    def add(name, df, stat):
        rows.append(dict(result=name, all_items=stat(df), excluding_affected=stat(df[~df.item_id.isin(bad_ids)]),
                         n_all=df.item_id.nunique(), n_excluding=df[~df.item_id.isin(bad_ids)].item_id.nunique()))

    causal = pd.read_csv('results/interventions/causal_item_scores.csv')
    base = causal[(causal.erasure == 'none') & (causal.layer == 7)]
    add('baseline agreement accuracy', base, lambda d: d.correct.mean())
    for L in (1, 4, 6, 7, 9, 12):
        g = causal[(causal.erasure == 'leace') & (causal.layer == L)]
        add(f'last-token LEACE L{L}: margin removed', g, lambda d: 1 - d.logit_diff.mean() / d.baseline_logit_diff.mean())
        add(f'last-token LEACE L{L}: accuracy', g, lambda d: d.correct.mean())
    subj = pd.read_csv('results/mechanism/subject_item_scores.csv')
    for L in (1, 7):
        g = subj[(subj.position == 'subj') & (subj.erasure == 'leace') & (subj.layer == L)]
        add(f'subject LEACE L{L}: accuracy', g, lambda d: d.correct.mean())
    heads = np.load('results/mechanism/heads/head_items.npz')
    data = load_data(load_config()['data_dir']).set_index('item_id').loc[heads['item_id']]
    held = data.split.isin(['val', 'test']).to_numpy()
    df = pd.DataFrame(dict(item_id=heads['item_id'][held], y=data.subject_number.to_numpy()[held],
                           p=heads['proj_ref'][held, 6, 4]))                     # L7H4
    add('H2: L7H4 number written (gap, val+test)', df, lambda d: d.p[d.y == 1].mean() - d.p[d.y == 0].mean())
    return pd.DataFrame(rows).assign(abs_change=lambda r: (r.excluding_affected - r.all_items).abs())


def main(output=OUT):
    from transformers import AutoTokenizer
    from .activations import item_ids
    from .interventions import align_templates
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg['model'])
    tmpl = align_templates(load_data(cfg['data_dir']), item_ids(cfg, cfg['model'], 'template'))
    table = audit(tok, tmpl)
    words = sorted(table.word.unique())
    bad = affected_mask(tmpl, words)
    probes = probe_robustness(cfg, tmpl, bad)
    results = result_robustness(set(tmpl.item_id[bad]))
    table.to_csv(out / 'multi_token_words.csv', index=False)
    probes.to_csv(out / 'probe_robustness.csv', index=False)
    results.to_csv(out / 'result_robustness.csv', index=False)
    original = pd.read_csv('results/probe_results.csv')
    repro = probes.merge(original[['pos', 'layer', 'test_acc']], on=['pos', 'layer'])
    meta = dict(n_distinct_prefix_words=len({w for p in tmpl.prefix for w in p.split()}), multi_token_words=words,
                n_affected_items=int(bad.sum()),
                n_affected_by_split={s: int((bad & (tmpl.split == s).to_numpy()).sum()) for s in ('train', 'val', 'test')},
                verbs_single_token=bool(all(len(tok.encode(' ' + w)) == 1 for w in set(tmpl.good_word) | set(tmpl.bad_word))),
                refit_reproduces_probe_results_max_abs=float((repro.test_acc_full - repro.test_acc).abs().max()),
                min_probe_cosine=float(probes.cosine_full_vs_excluded.min()),
                max_clean_test_acc_change=float((probes.clean_test_acc_excluded - probes.clean_test_acc_full).abs().max()),
                max_result_abs_change=float(results.abs_change.max()))
    (out / 'tokenization_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return table, probes, results, meta


if __name__ == '__main__':
    table, probes, results, meta = main()
    print(table.to_string(index=False)); print(json.dumps(meta, indent=2))
    print(probes.round(3).to_string(index=False)); print(results.round(4).to_string(index=False))
