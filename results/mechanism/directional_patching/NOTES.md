# Directional activation patching

## Question and design

Does a logistic probe identify a direction whose donor-specific value can change the model's agreement decision? This experiment complements direction ablation (remove a component), LEACE (remove linear label covariance), and full activation patching (replace the entire state). It replaces **only the coordinate along the original exported probe direction**.

Pythia-160M uses revision `50f5173d932e8e61f858120bcb800b97af589f46`. Layers 1, 4, 6, 7, 9 and 12 are evaluated independently at the last subject subtoken (`subj`) and final prefix token (`last`). Layer L is the raw output of block L−1, before final LayerNorm. Model and donor caches are float32; no float16 quantization or online StandardScaler transformation is introduced.

The experiment reuses the strict minimal pairs and three same-number lexical donors from [full activation patching](../patching/NOTES.md), restricting all comparisons to **448 PP/RC recipients** (224 pairs, seven held-out noun lemmas). The input token sequences differ at exactly one aligned subject token; the rest of each prefix and target-verb pair match. Both singular donor → plural recipient and plural donor → singular recipient are evaluated. Same-number donors change lemma while matching number, context, verb pair and token length. This cohort is distinct from E2a's original 224 items.

Let x be the online recipient state, d the unedited donor state, and u the unit-normalized logistic coefficient vector in **raw activation coordinates**, loaded from `results/probe_directions_pythia-160m.npz`:

- **Probe component:** `x' = x + ((d − x) · u) u`.
- **Orthogonal complement:** `x' = x + (d − x) − ((d − x) · u) u`.
- **Full state:** `x' = d`, using the existing matched full-patching results.

The probe patch sets the original probe's raw score to the donor score while preserving the recipient's orthogonal coordinates. The complement preserves the recipient's original probe score. Any shared training mean cancels in the donor-minus-recipient difference; adding a scaler or a second centering operation would be incorrect. At the representation level the two displacements sum to the full displacement. Their behavioral effects need not add because downstream computation is nonlinear.

Five **norm-matched random-direction controls** (seeds 0–4) use random unit vectors, with each recipient's displacement norm matched to its probe patch and sign determined by the donor–recipient difference projected onto that random vector. Random controls use opposite-number pairs only. Probe, complement and full methods also have three same-number donor controls per recipient. Random seeds and lexical donors are averaged within recipient before uncertainty calculations, rather than treated as independent sentences.

## Results

Baseline accuracy is **443/448 (98.88%)**. Positive margin loss means reduction in the recipient's correct-minus-incorrect verb margin. Flip rate is conditional on baseline correctness (443 recipients); all 448 recipients remain in the continuous analysis. Full-state baselines are matched by recipient ID and checked against the new forwards.

| Layer | Position | Full margin loss | Probe margin loss | Complement margin loss | Norm-random margin loss | Probe flip |
|---|---|---:|---:|---:|---:|---:|
| 1 | subj | 6.9688 | 5.4924 | 1.4379 | 0.0596 | 81.94% |
| 1 | last | 0.0058 | 0.0031 | 0.0030 | -0.0002 | 0.00% |
| 4 | subj | 5.1804 | 4.3979 | 0.5221 | 0.0985 | 76.52% |
| 4 | last | 0.0187 | 0.0578 | -0.0347 | 0.0096 | 0.00% |
| 6 | subj | 3.5292 | 3.0141 | 0.3643 | 0.0669 | 36.34% |
| 6 | last | 0.3481 | 0.2554 | 0.0804 | 0.0054 | 1.13% |
| 7 | subj | 1.8535 | 1.5165 | 0.3524 | 0.0359 | 1.81% |
| 7 | last | 4.7596 | 4.0946 | 0.5720 | 0.0400 | 67.04% |
| 9 | subj | 1.7398 | 1.4029 | 0.3613 | 0.0386 | 1.35% |
| 9 | last | 5.1128 | 4.7053 | 0.3764 | 0.0597 | 81.26% |
| 12 | subj | -0.0000 | -0.0000 | -0.0000 | -0.0000 | 0.00% |
| 12 | last | 6.9913 | 6.4262 | 0.5650 | 0.0826 | 97.97% |

Probe-component patching reproduces much of the full-state margin effect at early subject positions and later last-token positions, with substantially smaller effects from same-norm random edits. This is positive evidence that the tested raw-space probe direction is behaviorally relevant under donor-coordinate replacement, beyond its decodability alone.

A descriptive ratio is `mean(probe margin loss) / mean(full margin loss)`. It is a ratio of matched mean effects, **not a mediated fraction, variance explained, uniquely attributable causal contribution, or percentage of the model's number information**. No additivity is assumed. Ratios are omitted when the absolute full effect is below 0.1 logit; bootstrap draws with similarly small denominators are also excluded. The table gives paired recipient-noun-cluster percentile intervals (2,000 resamples, seed 0):

| Layer / position | Probe / full margin-effect ratio [95% interval] |
|---|---:|
| 1 / subj | 78.81% [69.33%, 89.29%] |
| 4 / subj | 84.90% [78.58%, 92.62%] |
| 6 / subj | 85.41% [77.70%, 94.73%] |
| 7 / last | 86.03% [83.42%, 87.95%] |
| 9 / last | 92.03% [89.41%, 94.13%] |
| 12 / last | 91.92% [90.87%, 93.12%] |

At layer 7 last, full patching has margin loss 4.7596, probe patching **4.0946 [3.8112, 4.3936]**, and complement patching 0.5720 logits. The full effect exceeds the sum of the two separate component effects by 0.0930 logits. At layer 4 subject this non-additive difference is larger, 0.2604 logits. These differences are retained in `directional_effect_ratios.csv`; they reinforce why the ratios should not be presented as a causal decomposition.

![Directional patching](figures/fig_directional_patching.png)

*Opposite-number patches only, both directions pooled. Top: flip rate conditional on baseline correctness. Bottom: matched margin loss with noun-cluster intervals; random seeds are averaged per recipient. The subject and last positions are distinct throughout this PP/RC cohort.*

## Direction, structure and controls

At layer 7 last, probe patching flips **46.88%** of baseline-correct plural recipients given a singular donor, versus **87.67%** of baseline-correct singular recipients given a plural donor (denominators 224 and 219). These effects are not symmetric, even though both directions contribute to the main pattern. PP and RC probe-patch flip rates are **69.64% and 64.38%**, respectively. The summary retains both directions and structures separately.

Same-number probe patches have pooled flip rates of at most **0.45%** across the evaluated cells; at layer 7 last the rate is 0.15% and signed mean margin loss is −0.0197 logits. This is a lexical replacement control, not proof that other features are unchanged. Per-item absolute changes and non-verb KL remain available. Same-number donors are not lexical-identity- or norm-matched to opposite-number donors.

For layer 7 last, norm-random margin loss is **0.0400 ± 0.0419 logits** (mean ± sample SD across five seeds), versus probe loss 4.0946. At layer 9 last it is 0.0597 ± 0.0875 versus 4.7053. These seed SDs describe variability of the tested random directions, not confidence intervals or population uncertainty. Random and probe norms agree within the saved numerical tolerance for each recipient, not merely in aggregate.

The original exported probe remains highly decodable in the unedited paired cohort: subject accuracy is 100% at all six tested layers. Last-position accuracies are 82.14%, 97.10%, 95.76%, 99.78%, 100% and 98.88% at layers 1, 4, 6, 7, 9 and 12. These are direct evaluations of `X @ w + b > 0` using the exported raw weights/bias and the original float32 donor cache, without refitting. Despite 100% subject decodability at layer 12, patching that position has no behavioral effect because it cannot influence a distinct last-token readout after the final block. This illustrates why decodability alone is insufficient.

## Interpretation and validation

The original probe direction is sufficient to produce a substantial donor-aligned effect in the tested position/layer combinations. That does not establish its exclusive necessity in ordinary inference. Erasure can move a state toward a training mean, whereas donor-coordinate replacement can move it toward the opposite number; their behavioral effects need not coincide. The complement also retains some effect while preserving the original probe score, allowing alternative or nonlinear readouts, correlated features and interactions. Neither complement patching nor LEACE is guaranteed to remove all subject-number information.

Results depend on the particular trained logistic probe, its regularization, the raw Euclidean metric, the checkpoint and the controlled templates. Selecting a different equally accurate probe could define another direction. Whole-coordinate substitution may produce off-distribution states. Random-norm and same-number controls address different parts of this concern without eliminating it.

All **81 numerical checks** pass, covering matched baselines, projected displacement norms, five per-item random-norm matches at each position/layer, final-layer subject identity and hook cleanup. Algebraic tests verify that the probe patch copies the donor coordinate, complement patching preserves the recipient coordinate, and both displacements reconstruct the full displacement. Lightweight tests cover coordinate replacement, complementary reconstruction, row alignment, masking and reproducibility.

Uncertainty uses seven recipient-lemma clusters and paired rows. Reused donor lemmas and shared templates create dependence not fully captured by this bootstrap. Intervals are descriptive and pointwise, with no multiple-comparison correction. Random-control seed variation is saved separately. Layers and positions were chosen to match the existing representative-layer analyses.

## Files and reproduction

- `directional_item_scores.csv`: full, probe, complement and individual random-seed results, with recipient/donor IDs, margins, correctness, edit magnitudes and collateral metrics.
- `directional_summary.csv`: layer/position/direction/structure summaries and margin intervals; same-number controls are averaged within recipient.
- `directional_seed_summary.csv`: individual random-seed effects.
- `directional_paired_controls.csv`: opposite-number versus same-number comparisons.
- `directional_effect_ratios.csv`: paired effect ratios and non-additivity; unstable ratios are missing rather than forced into a bounded range.
- JSON metadata and validation retain checkpoint, source/input hashes, direction conventions, seeds and numerical tolerances. Pair definitions and donor caches are shared with the original patching experiment.

```bash
.venv/bin/python -m pytest tests -q -p no:cacheprovider
.venv/bin/python -m src.run_directional_patching --output results/mechanism/directional_patching_rerun
.venv/bin/python -m src.run_directional_patching --output results/mechanism/directional_patching --plot-only
```

Run from the repository root using the existing environment, cached model, exported probe directions, full-patching tables and ignored float32 donor cache. `src/mechanisms.py:DirectionalPatch` defines the component operations; `src/run_directional_patching.py` performs inference and matched summaries. A full rerun uses a new output directory.
