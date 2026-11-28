# Interventions guide

This guide describes the original last-token causal runner. Position-specific erasure, attention and patching extensions are indexed in the [experimental design](plan.md) and [results catalogue](../results/README.md).

Forward-pass concept erasure for grammatical number in `EleutherAI/pythia-160m`. The primary evaluation uses the controlled template test split. Numerical results and uncertainty summaries are in [interventions_results.md](interventions_results.md).

## Components

| Component | Interface | Notes |
|---|---|---|
| Dataset | `data.load_data()` | Restores nullable label and congruence dtypes |
| Model | `scoring.load_model()` | Float32, evaluation mode |
| Activation cache | `activations.load_acts()`, `item_ids()` | Explicit item-ID alignment |
| Probe directions | `probing.load_directions()` | Raw activation coordinates, `[13, 768]` per position |
| Cached erasers | `erasure.fit_leace()`, `fit_direction_ablation()` | Training-fitted affine transformations |
| Online erasers | `interventions.fit_edit()`, `AffineEdit` | Matching low-rank maps; supports saving and loading |
| Hook | `interventions.intervene()` | Context manager; reliable hook removal |
| Behavior | `interventions.score_templates()` | Per-item logits and correctness for single-token targets |
| Fresh probes | `interventions.reprobe()` | Training-only scaling and fitting; validation C selection |
| Runner | `python -m src.run_interventions` | Validation, causal effects, controls and output summaries |

## Layers, tokens and splits

- Layer 0 is the embedding output. Layer L is output of block index L−1 (`model.gpt_neox.layers[L - 1]`), before final LayerNorm.
- The original runner modifies the final real prefix token, `last`. `intervene()` also accepts a position callback, and `intervene_many()` applies simultaneous position-specific maps; see the mechanism runners for these extensions.
- Inputs are `BOS + prefix`, without the target verb. Right padding preserves token positions; `attention_mask.sum(1) - 1` identifies the last prefix token.
- Erasers and probes use training items only. Probe C is selected on validation nouns; behavioral results and reported probe accuracy use held-out test nouns.
- Probe weights are already in raw activation coordinates. Do not apply an additional StandardScaler transformation during an intervention.

## Fit and apply an intervention

From the repository root, after generating the template/last cache:

```python
import numpy as np
from src.config import load_config
from src.data import load_data
from src.scoring import load_model
from src.activations import load_acts, item_ids
from src.probing import load_directions
from src.interventions import align_templates, fit_edit, intervene, score_templates

cfg = load_config()
M = cfg['model']
tok, model = load_model(M)
tmpl = align_templates(load_data(cfg['data_dir']), item_ids(cfg, M, 'template'))
tr = (tmpl.split == 'train').to_numpy()
y = tmpl.subject_number.to_numpy(int)
test = tmpl[tmpl.split == 'test']
L = 7
X = load_acts(cfg, M, 'template', L, 'last')
directions = load_directions('results/probe_directions_pythia-160m.npz')['last']

baseline = score_templates(model, tok, test)
edit = fit_edit(X[tr], y[tr], 'leace')
with intervene(model, L, edit) as stats:
    erased = score_templates(model, tok, test)

assert erased.item_id.tolist() == baseline.item_id.tolist()
print(baseline.correct.mean(), erased.correct.mean())
print(np.mean(stats['edit_l2']))
```

For a reproducible full run, use the runner with the pinned revision shown in [the results guide](interventions_results.md#reproduce).

### Erasure transformations

- **LEACE:** `fit_edit(X[tr], y[tr], 'leace')`. Fitted on CPU float64, matching `erasure.fit_leace`; the stored map is evaluated in float32 on MPS.
- **Probe direction:** `fit_edit(X[tr], y[tr], 'probe_dir', directions[L])`.
- **Random direction:** `fit_edit(X[tr], y[tr], 'random_dir', seed=s)` for seeds 0–4.

Direction ablations normalize `u` and apply `x - ((x - mu) @ u) * u`, where `mu` is the training mean. The same random seeds define the same directions across layers. `AffineEdit.save()` stores the mean and low-rank factors; `AffineEdit.load()` restores them.

`intervene()` preserves output structure, shape, dtype and device. It checks finite edited values, records absolute and relative L2 edit magnitudes, and removes its hooks even if evaluation raises an exception. It supports prefix-only forward passes, not incremental generation or prefix-plus-continuation inputs.

## Validation

The runner checks identity-hook equivalence, batched/unbatched behavior, cached/online erasure agreement, unaffected earlier layers, hook cleanup, cache readout consistency and noun-split separation before evaluating the main conditions. Saved probe weights and intercepts are checked on the current cache. Lightweight tests run with:

```bash
.venv/bin/python -m pytest tests/test_interventions.py -q
```

## Post-erasure probing

`reprobe(X_erased, tmpl)` fits a fresh standardized logistic probe, choosing C on validation nouns with the same grid as `src/probing.py`. Erased train and held-out representations receive the same training-fitted transformation. Chance-level test accuracy is an empirical check for the tested linear decoding procedure, not a guarantee about every possible classifier.

For downstream re-probing, register the intervention before `activations.extract()` so its capture hooks see the edited output:

```python
from src.activations import extract
from src.interventions import reprobe

with intervene(model, L, edit):
    acts = extract(model, tok, tmpl, ['last'])['last']
for L2 in [7, 8, 12]:
    print(L2, reprobe(acts[L2], tmpl)['test_acc'])
```

The primary experiment includes this diagnostic for LEACE at layer 7. Fresh within-train selectivity is not used after erasure because the eraser has already used those training labels.

## Behavioral effect and uncertainty

The fraction of mean logit margin removed is:

```text
effect = 1 - mean(LD_erased) / mean(LD_none)
```

Both means use the same test items. A value of 0 indicates no mean-margin change, 1 indicates a zero mean margin after erasure, and values above 1 indicate a negative mean margin. Accuracy and absolute margin changes are also reported.

Random-direction results retain all five seeds and summarize their mean and sample standard deviation. Paired bootstrap intervals resample whole held-out noun lemmas (2,000 replicates, seed 0); intervals are descriptive because the test set has seven lemmas.

Random-direction edits are not matched to targeted edits in magnitude. An effect above these controls supports causal relevance under the tested intervention but does not fully isolate concept-specific disruption from perturbation severity. Compare the saved edit norms alongside behavior.

## Output formats

Outputs are stored in `results/interventions/`.

| File | Row key | Contents |
|---|---|---|
| `causal_item_scores.csv` | `item_id, layer, erasure, seed` | Paired baseline/intervened correctness and margins; absolute and relative edit L2 |
| `causal_summary.csv` | `layer, erasure, seed` | Probe accuracy, behavioral accuracy/margin changes, cluster intervals |
| `causal_method_summary.csv` | `layer, erasure` | Seed means and standard deviations |
| `causal_results.csv` | `layer, erasure, seed, dataset, condition, congruent` | `n, mean_logit_diff, acc` by condition; missing congruence retained |
| `reprobe_results.csv` | `layer, erasure, seed` | Fresh probe C and train/validation/test accuracy |
| `downstream_reprobe.csv` | `erase_layer, erasure, seed, probe_layer` | Fresh probe results on online intervened activations |
| `run_metadata.json` | Run | Model/tokenizer revision, base repository revision, packages, seeds, device and artifact hashes |
| `validation.json`, `reproducibility_checks.json` | Check | Numerical compatibility and result-integrity checks |

The erasure values are `none`, `leace`, `probe_dir` and `random_dir`; the current causal sweep uses layers 1–12 and dataset `template_test`. Figure helpers are in `src/intervention_plots.py`.

## Interpretation and evaluation boundaries

LEACE targets linear information. Nonlinear representations, unedited earlier tokens and downstream recovery can preserve useful concept information. A small behavioral effect therefore does not establish that the model never uses grammatical number.

BLiMP probing and baseline results are available, but BLiMP forward-pass interventions are outside the current causal evaluation. Multi-token targets require summed continuation log probabilities and a fixed intervention index at the final **prefix** token. The prefix-only template scorer must not be used for that evaluation.
