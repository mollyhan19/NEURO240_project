"""Activation caching (Person A, day 2). Both teammates read caches via acts_path()/load_acts().

Layer 0 = embeddings, layer L = raw output of block L (residual stream), for every L.
Captured with forward hooks, not `hidden_states`: HF applies the final LayerNorm to the
last entry of `hidden_states`, so hidden_states[-1] is not the output of the last block.
"""
import os
import numpy as np
import torch

from .scoring import device, encode_prefix, token_positions

DATASETS = {"template": ["last", "subj"], "blimp": ["last"]}   # BLiMP has no subject span


def short_name(model_name):
    return model_name.split("/")[-1]                    # "EleutherAI/pythia-160m" -> "pythia-160m"


def acts_path(cfg, model_name, dataset, layer, pos):
    return f"{cfg['acts_dir']}/{short_name(model_name)}/{dataset}/layer{layer:02d}_{pos}.npy"


def get_blocks(model):
    """Transformer blocks for GPT-NeoX (Pythia) and GPT-2. Embeddings come from hidden_states[0]."""
    return model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.transformer.h


@torch.no_grad()
def extract(model, tok, df, positions, batch_size=64):
    """Return {pos: float32 array [n_layers + 1, N, d_model]}, rows in df order."""
    blocks = get_blocks(model)
    seqs = [encode_prefix(tok, p) for p in df.prefix]
    idx = {"last": [len(s) - 1 for s in seqs]}
    if "subj" in positions:
        idx["subj"] = [token_positions(tok, r.prefix, r.subj_char_start, r.subj_char_end)[0]
                       for r in df.itertuples()]

    captured = {}
    hooks = [b.register_forward_hook(
                 lambda mod, inp, out, k=k: captured.__setitem__(k + 1, out[0] if isinstance(out, tuple) else out))
             for k, b in enumerate(blocks)]
    out = {p: np.zeros((len(blocks) + 1, len(seqs), model.config.hidden_size), np.float32) for p in positions}
    try:
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i:i + batch_size]
            L = max(map(len, batch))
            ids = torch.full((len(batch), L), tok.eos_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, s in enumerate(batch):                # right padding: positions stay correct
                ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
            hs = model(input_ids=ids.to(device), attention_mask=mask.to(device), output_hidden_states=True).hidden_states
            captured[0] = hs[0]
            rows = torch.arange(len(batch))
            for p in positions:
                cols = torch.tensor(idx[p][i:i + batch_size])
                for layer in range(len(blocks) + 1):
                    out[p][layer, i:i + len(batch)] = captured[layer][rows, cols].float().cpu().numpy()
    finally:
        for h in hooks: h.remove()
    return out


def cache_activations(cfg, model, tok, data, model_name, overwrite=False):
    """Write {acts_dir}/{model}/{dataset}/layer{LL}_{pos}.npy (float16) + item_ids.npy."""
    for dataset, positions in DATASETS.items():
        df = data[data.source == dataset].sort_values("item_id")
        folder = os.path.dirname(acts_path(cfg, model_name, dataset, 0, "last"))
        if os.path.exists(f"{folder}/item_ids.npy") and not overwrite:
            print(f"{folder}: exists, skipping (overwrite=True to redo)"); continue
        os.makedirs(folder, exist_ok=True)
        acts = extract(model, tok, df, positions)
        for p, a in acts.items():
            assert np.isfinite(a).all() and np.abs(a).max() < 6e4, f"{dataset}/{p}: float16 overflow"
            for layer in range(a.shape[0]):
                np.save(acts_path(cfg, model_name, dataset, layer, p), a[layer].astype(np.float16))
        np.save(f"{folder}/item_ids.npy", df.item_id.to_numpy())
        print(f"{folder}: {len(df)} items x {a.shape[0]} layers x {list(acts)}")


def load_acts(cfg, model_name, dataset, layer, pos):
    """[N, d_model] float32, rows aligned with item_ids(cfg, model_name, dataset)."""
    return np.load(acts_path(cfg, model_name, dataset, layer, pos)).astype(np.float32)


def item_ids(cfg, model_name, dataset):
    folder = os.path.dirname(acts_path(cfg, model_name, dataset, 0, "last"))
    return np.load(f"{folder}/item_ids.npy")


@torch.no_grad()
def readout_check(cfg, model, tok, data, model_name, behavior):
    """Sanity check: final norm + unembedding on the cached last-layer `last` vectors should
    reproduce the behavior-check logit diff (templates; single-token verbs). Returns max |error|."""
    final_norm = model.gpt_neox.final_layer_norm if hasattr(model, "gpt_neox") else model.transformer.ln_f
    ids = item_ids(cfg, model_name, "template")
    n_layers = len(get_blocks(model))
    h = torch.tensor(load_acts(cfg, model_name, "template", n_layers, "last"), device=device)
    logits = model.get_output_embeddings()(final_norm(h)).float().cpu()
    d = data.set_index("item_id").loc[ids]
    tid = lambda words: [tok.encode(" " + w, add_special_tokens=False)[0] for w in words]
    rows = torch.arange(len(ids))
    ld = (logits[rows, tid(d.good_word)] - logits[rows, tid(d.bad_word)]).numpy()
    ref = behavior[behavior.model == model_name].set_index("item_id").loc[ids].logit_diff.to_numpy()
    return float(np.abs(ld - ref).max())
