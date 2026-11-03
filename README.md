# NEURO240_project

Neuro 240 Project #10: *Decodable vs. used: does a linear probe find what the model actually relies on?*
Molly Han, Xiaoman Xu

## Layout
```
src/data.py            templated + BLiMP agreement datasets, splits, control labels
src/scoring.py         shared conventions: BOS + prefix input, logit-diff readout, token positions
src/activations.py     activation cache (all layers, last/subj positions) + loaders
src/interventions.py   LEACE, probe-direction and random ablations (to add)
notebooks/             thin notebooks that import from src/
docs/                  guides (interventions_guide.md: hooks, erasers, output formats)
data/                  dataset JSONL files (committed)
results/               small result CSVs (committed)
config.yaml            models, paths, gate thresholds
```
Activation caches live in `acts/` locally or Google Drive on Colab (`acts_dir_local` / `acts_dir_colab` in config.yaml, chosen automatically), never in git.

## Shared conventions
- **Model loading:** always via `scoring.load_model()`, which forces float32 (transformers ≥ 5 otherwise loads Pythia in its float16 checkpoint dtype).
- **Input:** `BOS + prefix` (no verb), via `scoring.encode_prefix()`.
- **Positions:** `last` = final prefix token (readout and intervention); `subj` = last token of the subject noun (templates only).
- **Readout:** `logit(good_word) − logit(bad_word)` at `last`.
- **Splits:** fit probes and LEACE on `train`, tune on `val`, measure behavior on `test` and `blimp_eval`.
- **Activation cache:** `{acts_dir}/{model}/{dataset}/layer{LL}_{pos}.npy`, float16, `[N, d_model]`, rows in `item_id` order. Layer 0 = embeddings; layer L = raw output of block L, captured with forward hooks (HF's `hidden_states[-1]` has the final LayerNorm applied, so it is *not* used). `{model}` is the short name, e.g. `pythia-160m`. Read caches with `activations.load_acts()` / `item_ids()`.

## Colab setup
1. Make a GitHub personal access token (repo scope) and add it in Colab under 🔑 Secrets as `GITHUB_TOKEN`.
2. Set `GITHUB_USER` in the first cell of a notebook and run it; it clones or pulls the repo.
3. To commit from Colab, run `!git add ... && git commit -m "..." && git push` in the repo folder, or edit `.py` files locally and push.

Before committing a notebook, clear outputs (Edit → Clear all outputs) or use `nbstripout`.
