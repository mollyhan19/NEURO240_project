"""H2 + H3: which attention heads write subject number into the last token, and where they look.

H2 (direct projection). Pythia blocks are parallel-residual: layer L = layer L-1 + attn_L + mlp_L,
so head h of block L adds its slice of the attention output projection directly to layer L:
    c_{L,h} = W_O[:, h*dh:(h+1)*dh] @ z_{L,h}   (z = the head's attention-weighted values)
The bias of `dense` is shared by all heads and constant, so it does not affect class differences.
Each head's last-token contribution is projected onto a unit number direction and summarized as
    gap = mean(projection | plural subject) - mean(projection | singular subject)
on held-out nouns (val + test). Two directions (class-mean difference, train nouns, last token):
    dest  the direction at the head's own layer L   (what it adds to the signal there)
    ref   one shared late direction at REF_LAYER    (H1: formed at 6->7, stable to 11; used for ranking)
H3. In the same pass, attention from the last token to each word role (summed over subtokens), and
the head's projection split by source token: A[last, t] * (W_O,h v_t) . u_ref summed within each
role, which says where the number a head writes comes from (attention weight alone does not).

Cohort: PP and RC templates only (the last token is never the subject). Head names are L{layer}H{head},
layer = the residual layer the head writes into (block index + 1), matching the activation cache.

Run: python -m src.run_heads [run|plot|all]. Outputs: results/mechanism/heads/.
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

from .config import load_config
from .data import load_data
from .plots import AQUA, GRAY, INK, MUTED, ORANGE

OUT = Path('results/mechanism/heads')
GEOMETRY = Path('results/mechanism/geometry')
REVISION = '50f5173d932e8e61f858120bcb800b97af589f46'
REF_LAYER = 8
# Source groups for the decomposition: every non-final token belongs to exactly one word role
# (prep_0, prep_1, ... pooled as 'prep'); 'self' is the last token (the attractor in PP,
# the relative-clause verb in RC).
SOURCES = ('bos', 'subject_det', 'subject', 'prep', 'relative_marker', 'attractor_det', 'attractor',
           'relative_verb', 'self')
N_PERM = 1000


def head_name(L, h):
    return f'L{L}H{h}'


def role_masks(records, T, roles):
    """{role: bool [N, T]} marking every subtoken of each role (BOS = slot 0; prep_i -> prep)."""
    masks = {r: np.zeros((len(records), T), bool) for r in roles}
    for i, rec in enumerate(records):
        for slot, tag in enumerate(rec['roles']):
            role = tag.split(':')[0]
            role = 'prep' if role.startswith('prep_') else role
            if role in masks:
                masks[role][i, slot] = True
    return masks


@torch.no_grad()
def collect(model, records, U, ref_layer, batch_size=64):
    """Per item: last-token head contributions projected on the destination-layer direction
    (U[L] for a head in layer L) and on U[ref_layer], [N, n_layers, H] each; attention to roles
    [N, n_layers, H, len(SOURCES)]; the last-token residual [N, n_layers + 1, d]; and the ref-direction
    projection split by source token, [N, n_layers, H, len(SOURCES)]: for source t,
    A[last, t] * (W_O,h v_t) . u_ref, so the sources sum to the head's projection (bias excluded).
    U: unit directions [n_layers + 1, d]."""
    from .activations import get_blocks
    blocks = get_blocks(model)
    n_layers, H = len(blocks), model.config.num_attention_heads
    d = model.config.hidden_size; dh = d // H
    dev = next(model.parameters()).device
    proj_dest = np.zeros((len(records), n_layers, H), np.float64)
    proj_ref = np.zeros_like(proj_dest)
    Ut = torch.as_tensor(U, dtype=torch.float32, device=dev)
    attn = np.zeros((len(records), n_layers, H, len(SOURCES)), np.float32)
    src = np.zeros((len(records), n_layers, H, len(SOURCES)), np.float64)
    resid = np.zeros((len(records), n_layers + 1, d), np.float32)
    max_err = 0.0
    store = {}
    hooks = []
    for b, block in enumerate(blocks):
        hooks.append(block.attention.query_key_value.register_forward_hook(
            lambda mod, args, out, b=b: store.__setitem__(('qkv', b), out)))
        hooks.append(block.attention.dense.register_forward_pre_hook(
            lambda mod, args, b=b: store.__setitem__(('z', b), args[0])))
        hooks.append(block.attention.register_forward_hook(
            lambda mod, args, out, b=b: store.__setitem__(('attn', b), out)))
        hooks.append(block.register_forward_hook(
            lambda mod, args, out, b=b: store.__setitem__(('resid', b + 1), out[0] if isinstance(out, tuple) else out)))
    try:
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            T = max(len(r['input_ids']) for r in batch)
            ids = torch.zeros((len(batch), T), dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, r in enumerate(batch):
                ids[j, :len(r['input_ids'])] = torch.tensor(r['input_ids']); mask[j, :len(r['input_ids'])] = 1
            last = mask.sum(1) - 1
            rows = torch.arange(len(batch))
            out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True, use_cache=False)
            resid[start:start + len(batch), 0] = out.hidden_states[0][rows, last].float().cpu().numpy()
            for b, block in enumerate(blocks):
                z = store[('z', b)][rows, last].float()                      # [B, d], head-major chunks
                W = block.attention.dense.weight.float()                     # [d_out, d_in]
                c = torch.einsum('bhk,ohk->bho', z.view(len(batch), H, dh), W.view(d, H, dh))
                full, weights = store[('attn', b)]
                err = (c.sum(1) + block.attention.dense.bias.float() - full[rows, last].float()).abs().max().item()
                max_err = max(max_err, err)
                proj_dest[start:start + len(batch), b] = (c @ Ut[b + 1]).cpu().numpy()
                proj_ref[start:start + len(batch), b] = (c @ Ut[ref_layer]).cpu().numpy()
                w = weights[rows, :, last].float().cpu().numpy()             # [B, H, T]
                # Source decomposition: per-token values, through W_O,h, onto u_ref.
                v = store[('qkv', b)].float().view(len(batch), T, H, 3 * dh)[..., 2 * dh:]      # [B, T, H, dh]
                pv = torch.einsum('bthk,ohk,o->bht', v, W.view(d, H, dh), Ut[ref_layer]).cpu().numpy()
                per_token = w * pv                                                       # [B, H, T]
                self_mask = np.zeros((len(batch), T), bool); self_mask[np.arange(len(batch)), last.numpy()] = True
                groups = {r: m & ~self_mask for r, m in role_masks(batch, T, SOURCES[:-1]).items()}
                groups['self'] = self_mask
                covered = np.sum([groups[s] for s in SOURCES], axis=0)
                real = np.arange(T)[None, :] < (last.numpy() + 1)[:, None]
                assert (covered[real] == 1).all() and (covered[~real] == 0).all(), 'source groups must partition tokens'
                for k, s in enumerate(SOURCES):
                    src[start:start + len(batch), b, :, k] = (per_token * groups[s][:, None, :]).sum(-1)
                    attn[start:start + len(batch), b, :, k] = (w * groups[s][:, None, :]).sum(-1)
                src_err = np.abs(src[start:start + len(batch), b].sum(-1) - proj_ref[start:start + len(batch), b]).max()
                max_err = max(max_err, float(src_err))
                resid[start:start + len(batch), b + 1] = store[('resid', b + 1)][rows, last].float().cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return proj_dest, proj_ref, attn, src, resid, max_err


def gap(P, y):
    """Plural-minus-singular mean of projections P [N, ...] along axis 0."""
    return P[y == 1].mean(0) - P[y == 0].mean(0)


def run(output=OUT, batch_size=64):
    from huggingface_hub import snapshot_download
    from .activations import item_ids, load_acts
    from .interventions import align_templates
    from .scoring import load_model
    from .token_roles import align_tokens
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    tok, model = load_model(snapshot_download(cfg['model'], revision=REVISION,
                                              allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
    model.set_attn_implementation('eager')               # SDPA does not return attention weights
    tmpl = align_templates(load_data(cfg['data_dir']), item_ids(cfg, cfg['model'], 'template'))
    cache_rows = np.flatnonzero(tmpl.condition.isin(['pp', 'rc']).to_numpy())
    df = tmpl.iloc[cache_rows].reset_index(drop=True)
    records = align_tokens(tok, df)
    assert [r['item_id'] for r in records] == df.item_id.tolist()
    dirs = np.load(GEOMETRY / 'meandiff_directions.npz')['last'].astype(np.float64)   # [13, d], train nouns
    U = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    proj_dest, proj_ref, attn, src, resid, max_err = collect(model, records, U, REF_LAYER, batch_size)
    n_layers = proj_ref.shape[1]
    # Sanity: hooked residuals reproduce the activation cache (MPS tolerance as elsewhere).
    cache_err = max(float(np.abs(resid[:, L] - load_acts(cfg, cfg['model'], 'template', L, 'last')[cache_rows]).max())
                    for L in range(n_layers + 1))
    resid_dest = np.einsum('nld,ld->nl', resid, U)                    # residual at L onto u_L
    resid_ref = resid @ U[REF_LAYER]
    np.savez_compressed(out / 'head_items.npz', item_id=df.item_id.to_numpy(), proj_dest=proj_dest,
                        proj_ref=proj_ref, attn=attn, src=src, resid_dest=resid_dest, resid_ref=resid_ref)
    y = df.subject_number.to_numpy(int)
    held = df.split.isin(['val', 'test']).to_numpy(); train = ~held
    g_ref, g_dest = gap(proj_ref[held], y[held]), gap(proj_dest[held], y[held])
    g_ref_train = gap(proj_ref[train], y[train])
    g_src = gap(src[held], y[held])                                    # [L, H, len(SOURCES)]
    total_ref = gap(resid_ref[held], y[held])                         # [13]
    total_dest = gap(resid_dest[held], y[held])
    # Family-wise null: largest |gap| over all heads with permuted held-out labels.
    rng = np.random.default_rng(0)
    yh, Ph = y[held], proj_ref[held]
    null_max = np.array([np.abs(gap(Ph, rng.permutation(yh))).max() for _ in range(N_PERM)])
    rows = []
    for L in range(1, n_layers + 1):
        for h in range(proj_ref.shape[2]):
            a = attn[held, L - 1, h]
            rows.append(dict(head=head_name(L, h), layer=L, head_index=h,
                             gap_ref=g_ref[L - 1, h], gap_ref_train=g_ref_train[L - 1, h],
                             frac_ref=g_ref[L - 1, h] / total_ref[REF_LAYER],
                             gap_dest=g_dest[L - 1, h], frac_dest=g_dest[L - 1, h] / total_dest[L],
                             **{f'attn_{s}': a[:, k].mean() for k, s in enumerate(SOURCES)},
                             **{f'gap_from_{s}': g_src[L - 1, h, k] for k, s in enumerate(SOURCES)},
                             **{f'attn_subject_{c}': attn[held & (df.condition == c).to_numpy(), L - 1, h, SOURCES.index('subject')].mean()
                                for c in ('pp', 'rc')}))
    heads = pd.DataFrame(rows).sort_values('gap_ref', ascending=False, key=np.abs).reset_index(drop=True)
    heads['rank'] = np.arange(1, len(heads) + 1)
    heads['exceeds_null'] = heads.gap_ref.abs() > np.quantile(null_max, .95)
    heads.to_csv(out / 'head_scores.csv', index=False)
    layers = pd.DataFrame(dict(layer=range(n_layers + 1), resid_gap_ref=total_ref, resid_gap_dest=total_dest,
                               attn_gap_ref=np.r_[np.nan, g_ref.sum(1)]))
    layers.to_csv(out / 'layer_gaps.csv', index=False)
    from scipy.stats import spearmanr
    meta = dict(model=cfg['model'], revision=REVISION, ref_layer=REF_LAYER, cohort='pp+rc',
                n_heldout=int(held.sum()), n_train=int(train.sum()),
                decomposition_max_abs_error=max_err, hooked_vs_cache_max_abs=cache_err,
                null_max_abs_gap_ref_q95=float(np.quantile(null_max, .95)), n_perm=N_PERM,
                rank_stability_spearman_train_vs_heldout=float(spearmanr(g_ref.ravel(), g_ref_train.ravel())[0]),
                device=str(next(model.parameters()).device), finished=time.strftime('%Y-%m-%d %H:%M'))
    (out / 'heads_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return heads, meta


def plot(output=OUT, top=10):
    out = Path(output); (out / 'figures').mkdir(parents=True, exist_ok=True)
    heads = pd.read_csv(out / 'head_scores.csv')
    meta = json.loads((out / 'heads_metadata.json').read_text())
    n_layers, H = heads.layer.max(), heads.head_index.max() + 1
    grid = lambda col: heads.pivot(index='layer', columns='head_index', values=col).to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    G = grid('gap_ref'); vmax = np.abs(G).max()
    for ax, M, title, cmap, vr, lab in [
            (axes[0], G, f'a  head writes number (layer-{meta["ref_layer"]} direction)', 'RdBu_r', (-vmax, vmax),
             'plural − singular projection'),
            (axes[1], grid('attn_subject'), 'b  attention from last token to subject', 'Greys', (0, 1), 'attention weight')]:
        im = ax.imshow(M, origin='lower', cmap=cmap, vmin=vr[0], vmax=vr[1], aspect='auto',
                       extent=(-.5, H - .5, .5, n_layers + .5))
        ax.set_xticks(range(0, H, 2)); ax.set_yticks(range(1, n_layers + 1))
        ax.set_xlabel('head'); ax.set_ylabel('layer'); ax.grid(False); ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.85, label=lab)
    for r in heads.head(top).itertuples():
        axes[0].text(r.head_index, r.layer, str(r.rank), ha='center', va='center', fontsize=5.5, color=INK)
    ax = axes[2]
    show = heads[heads.exceeds_null].head(top).iloc[::-1]
    groups = {'subject': (['subject'], INK), 'word after subject (prep / "that")': (['prep', 'relative_marker'], ORANGE),
              'attractor + its "the"': (['attractor', 'attractor_det'], AQUA),
              'other (BOS, first "the", self)': (['bos', 'subject_det', 'relative_verb', 'self'], GRAY)}
    left_pos, left_neg = np.zeros(len(show)), np.zeros(len(show))
    for label, (cols, color) in groups.items():
        v = show[[f'gap_from_{c}' for c in cols]].sum(1).to_numpy()
        base = np.where(v >= 0, left_pos, left_neg)
        ax.barh(range(len(show)), v, left=base, color=color, label=label, height=.7)
        left_pos += np.clip(v, 0, None); left_neg += np.clip(v, None, 0)
    ax.set_yticks(range(len(show)), [f'{r.head}  (attn→subj {r.attn_subject:.2f})' for r in show.itertuples()])
    ax.axvline(0, color=MUTED, lw=.8); ax.grid(axis='y', visible=False)
    ax.set_xlabel('number written, by source token'); ax.set_title('c  where each head reads number from')
    ax.legend(loc='lower right', fontsize=6)
    fig.text(0, -.07, f"Held-out nouns (val + test), PP and RC templates, n = {meta['n_heldout']}. Head LxHh writes into "
             f"residual layer x. Numbers in a: rank by |gap|. Train/held-out rank stability: Spearman "
             f"{meta['rank_stability_spearman_train_vs_heldout']:.2f}.", color=MUTED, fontsize=6.5)
    for ext in ('png', 'pdf'):
        fig.savefig(out / 'figures' / f'fig_heads.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=['run', 'plot', 'all'])
    a = ap.parse_args()
    if a.task in ('run', 'all'):
        heads, meta = run()
        print(json.dumps(meta, indent=2))
        print(heads.head(20).round(3).to_string())
    if a.task in ('plot', 'all'):
        plot()
