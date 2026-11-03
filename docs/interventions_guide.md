# Interventions guide (for Xiaoman)

What's ready from the data + probing side, how to use it, and what's left for the interventions part (Days 4–5). Everything below runs on the current `main`; the code snippets were tested on pythia-160m.

## TL;DR

1. `git pull`, then run `notebooks/02_activations.ipynb` once to build the activation cache (~10 s locally; caches are not in git).
2. Use `src/erasure.py` for erasers and the hook pattern below to apply them inside the model at the `last` token.
3. Produce two CSVs: **causal effect per layer** and **downstream re-probing**, in the formats in [Outputs](#outputs-for-day-5-plots), so Day 5 plots can overlay them with the probe curves.

## What's ready

| What | Where | Notes |
|---|---|---|
| Dataset (templates + BLiMP) | `data/*.jsonl`, `data.load_data()` | Use `load_data()`, not `pd.read_json`: it restores dtypes (`congruent` etc.) |
| Model loading | `scoring.load_model()` | Forces float32. transformers 5 otherwise loads Pythia in float16 |
| Behavior baseline | `results/behavior_scores.csv` | Per-item `logit_diff` without intervention (all 3 gate models) |
| Activation cache | `acts/pythia-160m/...`, `activations.load_acts()` / `item_ids()` | Built by notebook 02. Layers 0–12, `last` + `subj` (templates), `last` (BLiMP) |
| Probe results | `results/probe_results.csv` | Decodability + selectivity per layer |
| Probe directions | `results/probe_directions_pythia-160m.npz`, `probing.load_directions()` | `{pos: [13, 768]}`, raw activation space |
| Erasers | `src/erasure.py` | `fit_leace`, `fit_direction_ablation`, `random_direction` (numpy, for cached acts) |
| Re-probing on the cache | `results/reprobe_results.csv`, `probing.reprobe_after_erasure()` | Same-layer re-probe after each erasure (Day 4) |
| Probe scoring | `probing.probe_context()`, `probing.score_layer()` | Reuse for downstream re-probing so numbers are comparable |

## Conventions that matter for hooks

- **Layer numbering:** our layer L = output of block index `L - 1`, i.e. `model.gpt_neox.layers[L - 1]`. Layer 0 = embeddings (`model.gpt_neox.embed_in`). Don't use HF `hidden_states[-1]`; it includes the final LayerNorm.
- **Position:** erase at `last` (final prefix token) only, per our conventions. See [Open decisions](#open-decisions).
- **Fit vs. evaluate:** fit erasers on `train` items from the cache; measure behavior on `test` templates and BLiMP.
- **Batching:** right padding; the true last index per row is `attention_mask.sum(1) - 1`.

## Building blocks (tested)

### Setup

```python
import numpy as np, pandas as pd, torch
from concept_erasure import LeaceEraser
from src.config import load_config
from src.data import load_data
from src.scoring import load_model, encode_prefix, device
from src.activations import load_acts, item_ids, extract
from src.probing import probe_context, score_layer, load_directions

cfg = load_config(); M = cfg["model"]
data = load_data(cfg["data_dir"]); tok, model = load_model(M)
tmpl = data.set_index("item_id").loc[item_ids(cfg, M, "template")].reset_index()  # cache row order
tr = (tmpl.split == "train").to_numpy(); y = tmpl.subject_number.to_numpy()
```

### Erase at the last token with a forward hook

```python
state = {}
# Stash each row's last real index from the attention mask, before every forward pass.
model.register_forward_pre_hook(
    lambda mod, args, kwargs: state.__setitem__("last", kwargs["attention_mask"].sum(1) - 1),
    with_kwargs=True)

def erase_last_hook(edit):
    """Forward hook on a block: apply edit(h) [n, d] -> [n, d] at each row's last real token."""
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone(); rows = torch.arange(h.shape[0], device=h.device)
        h[rows, state["last"]] = edit(h[rows, state["last"]])
        return (h, *out[1:]) if isinstance(out, tuple) else h
    return hook

def block(layer):
    return model.gpt_neox.layers[layer - 1]
```

The pre-hook gives the sequence's last index, which is right for prefix-only forward passes (templates). See [BLiMP](#blimp-multi-token-verbs) for prefix + verb sequences.

### The three edits (torch, on the model's device)

```python
L = 7
X = load_acts(cfg, M, "template", L, "last")

# LEACE: fit on the device directly (the eigh warning on MPS is a harmless CPU fallback)
leace = LeaceEraser.fit(torch.tensor(X[tr], device=device),
                        torch.tensor(y[tr], dtype=torch.float32, device=device)[:, None])

# Direction ablation about the train mean (same math as erasure.fit_direction_ablation)
def direction_edit(u, X_train):
    u = torch.tensor(u / np.linalg.norm(u), dtype=torch.float32, device=device)
    mu = torch.tensor(X_train.mean(0), dtype=torch.float32, device=device)
    return lambda h: h - ((h - mu) @ u)[:, None] * u

probe_dir = direction_edit(load_directions(f"{cfg['results_dir']}/probe_directions_pythia-160m.npz")["last"][L], X[tr])
random_dirs = [direction_edit(np.random.default_rng(s).standard_normal(X.shape[1]), X[tr]) for s in range(5)]
```

Seeds 0–4 for random directions match `erasure.random_direction`, so the same random directions are used on both sides.

### Logit difference with an intervention

```python
@torch.no_grad()
def logit_diff(df, batch_size=64):
    """logit(good) - logit(bad) at the last prefix token (single-token verbs)."""
    out = []
    for i in range(0, len(df), batch_size):
        b = df.iloc[i:i + batch_size]; seqs = [encode_prefix(tok, p) for p in b.prefix]
        n = max(map(len, seqs)); ids = torch.full((len(seqs), n), tok.eos_token_id); mask = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        lg = logits[torch.arange(len(seqs)), mask.sum(1).to(device) - 1].float().cpu()
        g = [tok.encode(" " + w, add_special_tokens=False)[0] for w in b.good_word]
        bd = [tok.encode(" " + w, add_special_tokens=False)[0] for w in b.bad_word]
        out.append((lg[range(len(seqs)), g] - lg[range(len(seqs)), bd]).numpy())
    return np.concatenate(out)

test = tmpl[tmpl.split == "test"]
h = block(L).register_forward_hook(erase_last_hook(leace))
ld = logit_diff(test)
h.remove()                                   # always remove hooks
```

**Sanity check first:** with `erase_last_hook(lambda x: x)`, `logit_diff(test)` should match `behavior_scores.csv` (max diff 0.002 in my test).

### Downstream re-probing

With the erasure hook registered, `activations.extract()` captures every layer *after* the edit (hooks run in registration order). Then score with the same probe code as Days 3–4:

```python
ctx = probe_context(cfg, M, data, "subject_number", "control_label", 0)
h = block(L).register_forward_hook(erase_last_hook(leace))
acts = extract(model, tok, tmpl, ["last"])["last"]          # [13, N, d], erasure active
h.remove()
for L2 in range(L, 13):
    row, _ = score_layer(ctx, acts[L2])                     # fresh probe, C chosen on val
    print(L2, row["test_acc"], row["selectivity"])
```

At `L2 == L`, test accuracy should be ~0.5 (erasure worked). Layers above L show whether number comes back.

### Reference numbers (my smoke test, LEACE at layer 7, `last` only, template test set)

| | value |
|---|---|
| Mean logit diff | 3.67 → 1.79 |
| Accuracy | 0.996 → 0.891 |
| Re-probe test acc at layers 7 / 8 / 12 | 0.48 / 0.92 / 0.975 |

If your implementation gives very different numbers for this setting, something differs in hooks or positions. Number is linearly readable again one layer after erasure, so the downstream re-probe is likely to be an important result.

## Tasks

1. **Causal effect per layer.** For layers 1–12 (and 0 via `embed_in` if you want it), erasures `none`, `leace`, `probe_dir`, `random_dir` (5 seeds): logit diff on template `test` and BLiMP. Break down by `condition` and `congruent`; incongruent `rc` items are the most sensitive (most room to drop).
2. **Downstream re-probing.** For each erase layer L and erasure, re-probe layers L..12 at `last`, as above.
3. Optional: the same at `subj` position (number is lexical there; expect little behavioral effect from erasing at `subj` alone, since `last` can still read the subject).

## Causal-effect metric (agreed 2026-11-02)

**Fraction of the logit difference removed**, per (layer, erasure), on `test` templates:

```
effect = 1 - mean(LD_erased) / mean(LD_none)
```

- Ratio of means over items, not mean of per-item ratios (per-item LD near 0 blows up).
- `LD_none` = same items, no intervention (equals `behavior_scores.csv`).
- **Floor** = the `random_dir` effect averaged over seeds 0–4. A layer counts as causally used when LEACE's effect is clearly above this floor.
- 0 = no effect; 1 = logit diff fully removed; > 1 = behavior flipped toward the wrong verb.
- Also report incongruent `rc` items separately (most room to drop). BLiMP is secondary.

`causal_results.csv` stores `mean_logit_diff` per group, so the plots compute `effect` from it; no extra column needed.

## Outputs (for Day 5 plots)

`results/causal_results.csv`, one row per (layer, erasure, seed, dataset, condition, congruent):

| column | values |
|---|---|
| `model` | `EleutherAI/pythia-160m` |
| `pos` | `last` |
| `layer` | 0–12 |
| `erasure` | `none`, `leace`, `probe_dir`, `random_dir` |
| `seed` | 0 (0–4 for `random_dir`) |
| `dataset` | `template_test`, `blimp` |
| `condition` | `simple`, `pp`, `rc`, `blimp_regular`, ... |
| `congruent` | `True`, `False`, empty |
| `n`, `mean_logit_diff`, `acc` | per group |

`results/downstream_reprobe.csv`: `model, pos, erase_layer, erasure, seed, probe_layer` plus the columns returned by `score_layer` (`test_acc`, `test_incongruent_acc`, `selectivity`, ...).

These share `layer` / `erasure` names with `results/reprobe_results.csv`, so the plots can join them directly.

## Open decisions

- **Erase at `last` only, or at all positions?** Our convention is `last`. The smoke test suggests later layers recover number by attending to earlier tokens (the subject token still carries it). Erasing at all positions from layer L on is a stronger test; worth running as a second condition if time allows, and worth discussing in the report either way.
- **BLiMP multi-token verbs.** Only 1,969 / 3,970 BLiMP items have single-token verbs in Pythia. Suggestion for the midterm: evaluate on that subset with `logit_diff`. For all items, use `scoring.continuation_logprob` but set `state["last"]` to each row's *prefix* last index (`len(encode_prefix(...)) - 1`) instead of using the mask pre-hook. Erasing there is equivalent to intervening on the prefix, because later tokens only see it through attention.
- **Nonlinear residual.** After LEACE, an MLP still decodes number at 0.91–0.96 (layers 4–12, `reprobe_results.csv`, `mlp_test_acc`). If LEACE at some layer does not hurt behavior, that does not show the layer's number information is unused.
