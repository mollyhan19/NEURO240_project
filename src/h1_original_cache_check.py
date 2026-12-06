"""Replay H1's strict static checks against the local template cache.

Uses the same tolerances as src/audit_h1_cache.py, but writes to a separate
folder so the original audit outputs are left unchanged. Records the SHA-256
of every template cache file so the cache identity is documented.

    .venv/bin/python -m src.h1_original_cache_check
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .run_geometry import _context, keys, meandiff, unit

OUT = Path('results/mechanism/phase1_audit/h1_provenance/original_cache')
CACHE = Path('acts/pythia-160m/template')
INVENTORY = Path('results/mechanism/phase1_audit/h1_provenance/cache_inventory.csv')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    other = pd.read_csv(INVENTORY).set_index('path').sha256
    hashes = []
    for p in sorted(CACHE.glob('*.npy')):
        key = str(p)
        h = sha(p)
        hashes.append(dict(path=key, sha256=h, audit_cache_sha256=other.get(key),
                           same_as_audit_cache=bool(other.get(key) == h)))
    pd.DataFrame(hashes).to_csv(OUT / 'cache_hashes.csv', index=False)

    _, _, split, y, acts = _context()
    tr, te, ks = split == 'train', split == 'test', keys()
    old = np.load('results/mechanism/geometry/meandiff_directions.npz')
    probes = np.load('results/probe_directions_pythia-160m.npz')
    cur = {k: meandiff(acts[k][tr], y[tr]) for k in ks}

    mean_rows = []
    for k in ks:
        o = old[k[0]][k[1]]
        mean_rows.append(dict(pos=k[0], layer=k[1], max_abs_diff=float(np.abs(cur[k] - o).max()),
                              passes=bool(np.allclose(cur[k], o, atol=1e-5, rtol=1e-6))))
    pd.DataFrame(mean_rows).to_csv(OUT / 'mean_direction_replay.csv', index=False)

    saved = pd.read_csv('results/mechanism/geometry/direction_pairs.csv')
    pair_rows = []
    for r in saved.itertuples():
        a, b = (r.pos_a, r.layer_a), (r.pos_b, r.layer_b)
        wa = cur[a] if r.direction == 'meandiff' else probes[f'w_{a[0]}'][a[1]].astype(float)
        wb = cur[b] if r.direction == 'meandiff' else probes[f'w_{b[0]}'][b[1]].astype(float)
        cosine = float(unit(wa) @ unit(wb))
        auc = float(roc_auc_score(y[te], acts[b][te].astype(float) @ wa))
        pair_rows.append(dict(direction=r.direction, pos_a=r.pos_a, layer_a=r.layer_a, pos_b=r.pos_b,
                              layer_b=r.layer_b, cosine_diff=cosine - r.cosine, auc_diff=auc - r.transfer_auc,
                              auc_passes=bool(abs(auc - r.transfer_auc) <= 2e-6 + 1e-6 * abs(r.transfer_auc))))
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(OUT / 'pair_replay.csv', index=False)

    means = pd.DataFrame(mean_rows)
    summary = dict(
        cache_files=len(hashes),
        cache_files_matching_audit_cache=int(sum(h['same_as_audit_cache'] for h in hashes)),
        mean_direction_failures=int((~means.passes).sum()),
        mean_direction_checks=len(means),
        mean_direction_max_abs_diff=float(means.max_abs_diff.max()),
        pair_checks=len(pairs),
        auc_failures=int((~pairs.auc_passes).sum()),
        max_abs_auc_diff=float(pairs.auc_diff.abs().max()),
        max_abs_cosine_diff=float(pairs.cosine_diff.abs().max()),
        tolerances=dict(mean_direction='atol=1e-5, rtol=1e-6', auc='atol=2e-6, rtol=1e-6'),
        scope='Static H1 geometry only; recovery states and weights were not exported by the original run.',
    )
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
