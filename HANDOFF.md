# HANDOFF: NEURO240_project

Last updated: 2026-11-02.

## Project

Neuro 240 / Phys 240 (Biological and Artificial Intelligence), Fall 2026, **Project #10: "Decodable vs. used: does a linear probe find what the model actually relies on?"**

- **Team:** Molly Han (mollyhan@fas.harvard.edu), Xiaoman Xu (xxu@fas.harvard.edu)
- **Question:** When, and in which layers, does "linearly decodable" imply "causally used"? Compare probe decodability (with control tasks) against the behavioral effect of erasing the concept (LEACE, probe-direction ablation, random-direction control).
- **Neuro framing:** LLMs as a model organism with complete recordings and perfect causal control, testing the neuroscience critique that decodable ≠ used (de-Wit et al. 2016; Ritchie, Kaplan & Klein 2019).

## Midterm report

Goal: finish through **causal interventions**, scoped to **one model + one concept (grammatical number)**, plus a minimal behavioral readout (logit difference). Truth and sentiment come after the midterm.

| Day | Molly (data + probing) | Xiaoman (interventions) |
|---|---|---|
| 1 | Dataset; behavior check (gate) | Agree on conventions; set up hooks |
| 2 | Extract + cache activations, all layers | Logit-diff metric; test hooks |
| 3 | Probes + control tasks; selectivity per layer | LEACE + random-direction ablation per layer |
| 4 | Hand probe directions to B; re-probe after erasure | Probe-direction ablation; causal effect per layer |
| 5 | Plot selectivity and causal effect vs. layer | Write up report Section 3 |

## Current status

- Repo created and pushed: https://github.com/mollyhan19/NEURO240_project (private)
- Dataset code written and tested (`src/data.py`); JSONL files generated in `data/`
- Behavior check run : all pass. simple / incongruent template acc: gpt2 1.00/0.955, pythia-160m 1.00/0.981, pythia-410m 1.00/0.978
- Midterm model: **EleutherAI/pythia-160m** (12 layers, d_model 768), agreed by both; `config.yaml: model`
- pythia-160m cached (130 MB, ~10 s on M4 Pro). Verified: readout from cached layer 12 reproduces gate logit diffs (max err 0.005); batched == unbatched.
- Fix: models load in float32 (`load_model`); transformers 5 otherwise loads Pythia in float16. Gate re-run: pythia-160m incongruent 0.973 → 0.981.
- Probes done (`src/probing.py`, `notebooks/03_probes.ipynb`): `results/probe_results.csv`; probe directions (raw activation space, `X @ w + b`) in `results/probe_directions_pythia-160m.npz` (`w_last`, `w_subj`: [13, 768]).
- Re-probing done (`src/erasure.py`, `notebooks/04_reprobe_erasure.ipynb`): `results/reprobe_results.csv`. LEACE drives linear decodability to chance at every layer; probe-direction ablation barely dents it (redundant directions); random ablation does nothing. An MLP still decodes 0.91–0.96 after LEACE from layer 4 on (nonlinear residual).
- `docs/interventions_guide.md`: what Xiaoman needs for interventions + downstream re-probing (tested hook code, output CSV formats, open decisions).
- Day 5 figure code done (`src/plots.py`, `notebooks/05_figures.ipynb`) → `results/figures/fig_main.{png,pdf}`: (a) decodability, (b) selectivity, (c) re-probe after erasure, (d) causal effect. Panel d fills in automatically once `results/causal_results.csv` exists; re-run notebook 05.
- [ ] `src/interventions.py` (Xiaoman's file; not created yet)

## Repo layout

```
NEURO240_project/
  src/
    __init__.py
    config.py          load_config() reads config.yaml
    data.py            templates, BLiMP loader, splits, control labels, build_all()
    scoring.py         encode_prefix, continuation_logprob, behavior_check, token_positions
    activations.py     cache_activations, load_acts, item_ids, readout_check
    probing.py         probe_layers (generalization + H&L selectivity), reprobe_after_erasure, save/load_directions
    erasure.py         fit_leace, fit_direction_ablation, random_direction (shared with interventions)
    plots.py           figure_main (4 panels vs. layer), causal_effect (agreed metric)
    interventions.py   (to add: LEACE, probe-direction + random ablation)
  docs/
    interventions_guide.md   how to use our data/code for interventions (for Xiaoman)
  notebooks/
    01_dataset_behavior.ipynb
  data/                agreement_template.jsonl, agreement_blimp.jsonl (committed, ~2 MB)
  results/             small CSVs (committed)
  config.yaml          seed, models, positions, paths, gate thresholds
  .gitignore           acts/, *.npy, *.pt, weights, caches
```

## Dataset (`src/data.py`)

- **Templated set (1,427 items)**, main set for fitting probes and LEACE. All prefixes end right before the verb.
  - `simple`: "The dogs" → are/is
  - `pp`: "The keys beside the doors" → were/was (attractor in a prepositional phrase)
  - `rc`: "The farmers that the soldier sees" → have/has (animate attractor in an object relative clause)
  - Target verb pairs: is/are, was/were, has/have (must be single tokens; `load_model` asserts this)
  - Label `subject_number` (0 = singular, 1 = plural). `attractor_number` varies independently; `congruent` = same number as subject.
  - Split 70/15/15 by **subject noun** (`train`/`val`/`test`), so test nouns are unseen.
  - `control_label`: random label per subject word type (Hewitt & Liang control task).
  - `subj_char_start/end`: character span of the subject, for locating the subject token.
- **BLiMP (3,970 items)**, curated out-of-distribution eval set (`split = blimp_eval`). Four "one_prefix" agreement subsets: regular, irregular, distractor relational noun (`blimp_pp`), distractor relative clause (`blimp_rc`). Subject number is inferred from the correct verb form; 30 ambiguous items dropped. Verbs may be multi-token, so scoring sums log-probs over the word's tokens.
- `item_id` is the row key everywhere.

## Shared conventions (both teammates follow these)

- **Input:** `BOS + prefix` with no verb, via `scoring.encode_prefix()`. No other special tokens.
- **Positions:** `last` = final prefix token (readout and intervention position). `subj` = last token of the subject noun (templates only). Use `scoring.token_positions()`.
- **Readout:** `logit(good_word) − logit(bad_word)` at `last`. Correct if > 0.
- **Fit vs. evaluate:** fit probes and LEACE on `train`, tune on `val`, measure behavior on `test` and `blimp_eval`.
- **Activation cache:** `{acts_dir}/{model}/{dataset}/layer{LL}_{pos}.npy`, float16, shape `[N, d_model]`, rows in `item_id` order. Layer 0 = embeddings; layer L = raw output of block L, captured with forward hooks (HF's `hidden_states[-1]` has the final LayerNorm applied, so it is *not* used). `{model}` is the short name, e.g. `pythia-160m`. Read caches with `activations.load_acts()` / `item_ids()`. Caches are **never committed**.
- **Causal effect (agreed 2026-11-02):** `1 − mean(LD_erased) / mean(LD_none)` on `test` templates (ratio of means), with the `random_dir` mean over seeds as the floor. Details in `docs/interventions_guide.md`.
- **Batching:** right padding, read logits at each sequence's true last index (left padding shifts GPT-2 position ids).

## Behavior-check gate (`config.yaml`)

A model passes if template accuracy is ≥ 0.90 on `simple` and ≥ 0.70 on incongruent `pp`/`rc` items. Incongruent items should be harder than congruent ones; if not, suspect a bug. If a model fails, switch models immediately rather than later.

Candidate models: `gpt2`, `EleutherAI/pythia-160m`, `EleutherAI/pythia-410m`. GPT-2 has no training checkpoints; Pythia does (needed for the training-dynamics extension).

## Running locally (primary: MacBook)

```
cd NEURO240_project
python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers pandas pyyaml jupyter scikit-learn concept-erasure
jupyter notebook notebooks/01_dataset_behavior.ipynb
```

Models download from Hugging Face on first run (~2 GB total), then cache. Expect a few minutes per model on Apple Silicon.

### Pending code changes (apply before first local run)

1. `.gitignore`: add `.venv/`.
2. `src/scoring.py`: use Apple GPU when available:
   ```python
   device = ("cuda" if torch.cuda.is_available()
             else "mps" if torch.backends.mps.is_available()
             else "cpu")
   ```
3. `notebooks/01_dataset_behavior.ipynb`, first code cell: detect Colab vs. local:
   ```python
   import os
   try:
       import google.colab
       IN_COLAB = True
   except ImportError:
       IN_COLAB = False

   REPO = "NEURO240_project"
   if IN_COLAB:
       GITHUB_USER = "mollyhan19"
       if os.path.basename(os.getcwd()) != REPO:
           if not os.path.exists(REPO):
               from google.colab import userdata
               token = userdata.get("GITHUB_TOKEN")
               os.system(f"git clone https://{token}@github.com/{GITHUB_USER}/{REPO}.git")
           os.chdir(REPO)
       os.system("git pull -q && pip install -q transformers pandas pyyaml")
   elif os.path.basename(os.getcwd()) == "notebooks":
       os.chdir("..")   # run from repo root so `src` imports work
   ```
4. `config.yaml`: `acts_dir` currently points to Google Drive (`/content/drive/MyDrive/NEURO240_project/acts`). For local runs, set it to a local folder outside git (e.g., `acts` at repo root, already gitignored).

## Colab (fallback, e.g., if Pythia-410M activation caching is slow locally)

- Open: https://colab.research.google.com/github/mollyhan19/NEURO240_project/blob/main/notebooks/01_dataset_behavior.ipynb (requires "Include private repos" authorization in File → Open notebook → GitHub).
- Runtime → Change runtime type → T4 GPU.
- Add a GitHub personal access token as a Colab secret named `GITHUB_TOKEN` (🔑 sidebar, enable notebook access). The first cell clones or pulls the repo.
- Colab's copy is temporary. Commit results before the session ends:
  ```
  !git config user.email "mollyhan@fas.harvard.edu" && git config user.name "Molly Han"
  !git add results/ && git commit -m "..." && git push
  ```
- Save notebook edits with File → Save a copy in GitHub (clear outputs first).
- Mount Drive for activation caches: `from google.colab import drive; drive.mount('/content/drive')`.

## Git workflow

- Shared code lives in `src/*.py`; notebooks stay thin and import from `src`.
- Pull before you push. Branches optional with two people.
- Clear notebook outputs before committing (or use `nbstripout`).
- Never commit weights, activation caches, or `.venv/`.
- Note: the initial push was rejected because the GitHub repo had an auto-generated commit; resolved by force-pushing or merging with `--allow-unrelated-histories`.

## TA feedback (to address in report and design)

1. **Which features?** Binary only: grammatical number (singular/plural), truth (true/false), optionally sentiment (positive/negative). Each maps to a two-way logit difference and a single probe direction.
2. **Where does the data come from?** Combination: templated synthetic sentences + curated BLiMP for number; Marks & Tegmark datasets for truth; SST-2 for sentiment. Probes/LEACE fit on train split, behavior measured on held-out split.

## Pitfalls

- **Load models only via `scoring.load_model()`** (float32). transformers ≥ 5 loads Pythia in float16 by default; on MPS this drifted activations by up to 0.2 in late layers and shifted gate accuracy (0.973 vs. 0.981). Found 2026-11-02.
- **Don't use HF `hidden_states[-1]` as the last layer:** it has the final LayerNorm applied, unlike every other entry. Our caches use forward hooks on blocks, so layer L = raw block-L output for all L; intervention hooks should attach to the same block outputs. Found 2026-11-02.
- Token position changes results a lot; keep it fixed per concept.
- No behavior → no meaningful causal effect. Gate first, and re-check behavior at each checkpoint if doing training dynamics.
- LEACE removes only linear information; a small effect may mean nonlinear or redundant encoding, not non-use. Re-probe after erasure to confirm erasure worked. Measured: after LEACE an MLP still decodes number at 0.91–0.96 (layers 4–12, `last`), so a null causal effect is not evidence of non-use.
- Erasers in `src/erasure.py` are fit on `train` and keep the train mean (affine). Use the same functions for interventions so re-probing and causal effects refer to the same erasure. `fit_leace` works on numpy (CPU, float64); inside a model hook, use the fitted `LeaceEraser` on the hook's device instead.
- Later layers may restore erased information; re-probe downstream.
- Probe on subject number, not attractor number: compare congruent vs. incongruent items.
- Control task needs shared vocabulary: control labels are per word type, and test nouns are unseen, so control accuracy on `test` is ~0.5 by construction. Selectivity uses a random item split within `train` nouns instead.
- `subj` activations depend only on "BOS The {subject}" (causal LM), so there is ~1 distinct vector per subject word (14 in test). Treat `subj` as a lexical reference; `last` is the main position.

## Later extensions (potentially pick one after midterm report)

- Training dynamics: run the pipeline across 15–25 Pythia checkpoints (log-spaced early); compare onset of decodability vs. causal use.
- Virtual electrophysiology: sparse (k units) and noisy probes; compare decoding accuracy vs. causal alignment.
- Others: mass-mean vs. logistic-regression directions; lesion vs. steering; compensation in later layers; nonlinear probes.

## Key references

- Hewitt & Liang 2019: control tasks, selectivity. https://arxiv.org/abs/1909.03368
- Elazar et al. 2021: amnesic probing (INLP). https://arxiv.org/abs/2006.00995
- Lasri et al. 2022: usage-based probing of grammatical number in BERT; closest precedent. https://arxiv.org/abs/2204.08831
- Belrose et al. 2023: LEACE. https://arxiv.org/abs/2306.03819 · code: https://github.com/EleutherAI/concept-erasure
- Marks & Tegmark 2023: geometry of truth; mass-mean vs. logistic-regression directions. https://arxiv.org/abs/2310.06824 · data: https://github.com/saprmarks/geometry-of-truth
- Kirsanov et al. 2025: The Geometry of Prompting (TA's suggestion; possible geometric decodability measure). https://arxiv.org/abs/2502.08009
- de-Wit et al. 2016; Ritchie, Kaplan & Klein 2019: neuroscience "decodable ≠ used" critiques.
