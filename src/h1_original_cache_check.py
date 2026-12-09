"""Replay H1's strict static checks against the local template cache.

Uses the same tolerances as src/audit_h1_cache.py, with a fresh --output directory and explicit --cache selection.
Existing output directories are refused; strict failure returns a nonzero status. Records the SHA-256
of every template cache file so the cache identity is documented.

    .venv/bin/python -m src.h1_original_cache_check
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .run_geometry import _context, keys, meandiff, unit

OUT = Path('results/mechanism/phase1_audit/h1_replay')
CACHE = Path('acts/pythia-160m/template')
INVENTORY = Path('results/mechanism/phase1_audit/h1_provenance/cache_inventory.csv')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reserve_output(output):
    """Require a fresh directory; historical replay artifacts are never overwritten."""
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    return output


def run(output=OUT, cache=CACHE, inventory=INVENTORY):
    output,cache=Path(output),Path(cache)
    if not (cache/'item_ids.npy').is_file():raise FileNotFoundError(cache/'item_ids.npy')
    reserve_output(output)
    other = pd.read_csv(inventory).set_index('path').sha256
    hashes = []
    for p in sorted(cache.glob('*.npy')):
        key = str(p)
        h = sha(p)
        hashes.append(dict(path=key, sha256=h, audit_cache_sha256=other.get(key),
                           same_as_audit_cache=bool(other.get(key) == h)))
    pd.DataFrame(hashes).to_csv(output / 'cache_hashes.csv', index=False)

    # Match the original loader exactly: on-disk cache -> float32 -> float64 helpers.
    from .config import load_config
    from .data import load_data
    from .interventions import align_templates
    cfg=load_config()
    tmpl=align_templates(load_data(cfg['data_dir']),np.load(cache/'item_ids.npy'))
    split=tmpl.split.to_numpy(); y=tmpl.subject_number.to_numpy(int)
    acts={(pos,L):np.load(cache/f'layer{L:02d}_{pos}.npy').astype(np.float32)
          for pos,L in keys()}
    tr, te, ks = split == 'train', split == 'test', keys()
    old = np.load('results/mechanism/geometry/meandiff_directions.npz')
    probes = np.load('results/probe_directions_pythia-160m.npz')
    cur = {k: meandiff(acts[k][tr], y[tr]) for k in ks}

    mean_rows = []
    for k in ks:
        o = old[k[0]][k[1]]
        mean_rows.append(dict(pos=k[0], layer=k[1], max_abs_diff=float(np.abs(cur[k] - o).max()),
                              passes=bool(np.allclose(cur[k], o, atol=1e-5, rtol=1e-6))))
    pd.DataFrame(mean_rows).to_csv(output / 'mean_direction_replay.csv', index=False)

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
    pairs.to_csv(output / 'pair_replay.csv', index=False)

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
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--inventory',type=Path,default=INVENTORY)
    a=p.parse_args(argv);s=run(a.output,a.cache,a.inventory)
    return 1 if s['mean_direction_failures'] or s['auc_failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
