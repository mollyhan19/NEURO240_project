# Causal validation of train-selected attention heads

Code: `src/head_interventions.py`, `src/run_head_validation.py`. Tests: `tests/test_head_interventions.py`.

## Summary

All results use 448 strictly paired PP/RC recipients (224 pairs); baseline accuracy is **98.88%**, mean margin **3.496 logits**.

| Intervention | Mean margin loss (logits) | Flip rate among initially correct | Agreement accuracy |
|---|---:|---:|---:|
| L7H4 opposite-number patch | 4.375 | 74.94% | 24.78% |
| L7H4 same-number patches | −0.018 | 0.00% | 98.88% |
| L7H4 train-mean ablation | 1.950 | 10.61% | 88.39% |
| Top-6 opposite-number patch | 6.564 | 97.97% | 2.01% |
| Top-6 same-number patches | −0.040 | 0.00% | 99.03% |
| Top-6 train-mean ablation | 3.188 | 37.70% | 61.61% |

L7H4 has a substantial causal effect under both interventions. Its opposite-number margin loss has a descriptive 95% interval **[4.051, 4.707]**. Each other candidate produces a smaller individual effect: patch margin losses are 0.909 (L12H7), 0.532 (L10H3), 0.529 (L12H11), 0.088 (L5H2), and 0.267 (L8H1). Projection ranking is therefore useful for finding a prominent causally effective head, but projection ratios are not behavioral effect shares.

### Controls and direction dependence

Across five layer-matched random selections, the L7H4 comparator has patch margin loss −0.001 ± 0.003 logits and mean-ablation loss 0.010 ± 0.021 (mean ± seed SD). For top-6, these are 0.008 ± 0.021 and 0.020 ± 0.020. Random patch flip rates are zero for those sets. Random mean-ablation accuracy is 98.84% ± 0.10 percentage points for the L7H4 comparator and 98.79% ± 0.12 for top-6.

These comparisons are not norm-matched. Mean residual edit magnitudes for L7H4 patching are 2.518 (selected) versus 0.243 (random seed mean); top-6 values are 3.922 versus 0.989. Mean-ablation values are 1.978 versus 0.458 for L7H4 and 3.786 versus 1.438 for top-6. The random comparisons alone do not isolate number specificity from perturbation severity.

L7H4 patching flips **93.61%** of initially correct singular recipients (plural donor → singular recipient), versus **56.70%** of plural recipients (singular donor → plural recipient). The corresponding losses are 4.792 and 3.959 logits. Both structures show effects: PP flip rate 82.59%, RC 67.12%. Top-6 flip rates are 99.54% and 96.43% by recipient number; PP and RC rates are 99.55% and 96.35%. Thus neither direction nor structure should be represented solely by the aggregate rate.

### Joint effects

For top-6, D_joint − ΣD_individual is **−0.136 logits [−0.181, −0.101]** under opposite-number patching and **+0.151 [+0.108, +0.189]** under mean ablation. Joint effects are close to, but distinguishable from, the sum in these descriptive intervals. These contrasts do not identify a unique interaction mechanism or allow a partition of native behavior into independent head contributions.

The paired opposite-minus-same-number margin loss is 4.394 [4.130, 4.657] for L7H4 and 6.604 [6.381, 6.836] for top-6. Same-number donor effects are small on average and cause no flips among initially correct recipients in either set, supporting a donor-number-dependent effect under the tested replacements.

## Validation

- Identity and self-donor patches reproduce clean margins exactly in the smoke subset (maximum error 0.0).
- Batched versus singleton L7H4 patch margins agree within 0.001038 logits.
- Fresh/cached baseline is checked against the original E4 baseline with a 0.005-logit tolerance; the actual discrepancy is recorded in metadata.
- Train ranking was independently recomputed from the saved **927 training per-item projections**, reproducing every train gap exactly; no held-out labels were used for selection here.
- Tests verify block/head indexing, unchanged non-target token outputs, the W_O mapping, random layer/count matching, independence from held-out ranks, and hook removal on exceptions.
- 11 distinct primary sets × 6 selections (one selected, five random) produce **147,840** per-item intervention rows: each selection has 1,792 patch cases and 448 mean-ablation recipients. The full lightweight suite passes **50 tests**.

## Figures

![Causal head interventions](figures/fig_head_causality.png)

*Cumulative train-selected heads in fixed ranking order, k = 1–6, on 448 PP/RC recipients. Top: opposite-number patch margin loss and flip rate among initially correct predictions; bottom: train-mean ablation margin loss and agreement accuracy. Blue bands: pointwise 95% noun-lemma bootstrap intervals. Gray: layer-matched random-control mean ± one seed SD (five seeds); orange dashed: three same-number donors averaged per recipient. These uncertainty summaries describe different sources of variation. Random controls match layer/count, not edit norm. The k = 1 condition is L7H4.*

![Individual head effects](figures/fig_individual_heads.png)

*Each of the six fixed candidates intervened on individually, compared with random heads from the same layer. Left: opposite-number patching; right: train-mean ablation. Bars show mean paired margin loss. Selected-head error bars are 95% noun-lemma bootstrap intervals; random-head error bars are one SD across five seeds. Heads are ordered by absolute training projection gap, not behavioral effect.*

## Experimental design

Candidates are the six largest absolute `gap_ref_train` values in the saved head-projection analysis, fixed before inspecting this experiment's behavioral effects. The reference direction is the train-fitted layer-8 last-token class-mean difference, not a logistic probe weight. The original held-out ranking remains in `train_ranking.csv` as an exploratory comparison; it is not used to sort or choose candidates here. Both rankings happen to select the same first six heads: L7H4, L12H7, L10H3, L12H11, L5H2 and L8H1. This is a follow-up analysis, not a preregistered independent discovery.

Each head is tested individually, and cumulative sets use the first k heads, k = 1–6. The individual L7H4 condition supplies k = 1. For every set, five fixed random selections (seeds 0–4) preserve the exact number of heads at each layer. Sampling is without replacement within a layer and excludes all six primary candidates. Random controls may repeat across seeds and across related sets; they are not independent experimental replications.

| Intervention | Replacement | Controls | Behavioral metrics |
|---|---|---|---|
| Head-output patching | Clean opposite-number donor head output | Three context-matched same-number donors; layer-matched random heads | Paired margin loss; prediction flip among initially correct recipients |
| Mean ablation | Unconditional mean head output from original PP/RC training items | Layer-matched random heads | Paired margin loss; agreement accuracy |

### Indexing, coordinates and scope

`LxHy` means transformer block index x−1 and **zero-based** head index y. Thus L7H4 is `gpt_neox.layers[6]`, head chunk 4, or dimensions 256–319 of the concatenated 768-dimensional attention output (12 heads × 64 dimensions). The chunk is the attention-weighted value vector z_h immediately before `attention.dense` (W_O). Replacing z_h changes its residual contribution by W_O,h Δz_h through the existing, unchanged projection. It is not a replacement of an arbitrary 64-dimensional residual slice.

Only the final real prefix token is edited. Other tokens and other head chunks in that block are preserved, as is the shared output bias. Later layers process the edited state normally. In a multi-layer patch, each selected head receives its **clean donor** output; the donor is not itself run through the recipient's earlier patches. In a multi-layer mean ablation, downstream edits replace the selected chunks with their fixed training means.

### Cohorts and fitting

The existing strict minimal-pair builder supplies 224 PP/RC pairs and 448 recipients, with both singular→plural and plural→singular donor directions. Opposite-number pairs differ at exactly the single subject token, with all other token IDs matched. Same-number donors use different held-out noun lemmas while retaining number, suffix, verb candidates and token alignment; three donors are averaged per recipient in summary statistics. These controls necessarily change lexical identity and are not identical-content replacements.

The mean is estimated from last-token head outputs of **927 original PP/RC training items**, with float64 accumulation and float32 application. No validation/test activations or labels estimate means. Training and recipient noun lemmas are disjoint. Model revision is `50f5173d932e8e61f858120bcb800b97af589f46`; model/cache coordinates remain unquantized float32.

### Metrics and uncertainty

Margin is logit(recipient-correct verb) − logit(other-number verb). Loss is matched unedited margin minus edited margin. Positive loss weakens recipient agreement; in opposite-number patching it moves toward the donor-number verb. Flip rate counts baseline-correct recipients whose edited margin becomes nonpositive, divided by the number of initially correct recipients. Accuracy uses all recipients. Direction- and structure-specific summaries are saved separately.

Per-item magnitude is the root sum of squared residual-space edit norms across edited layers. It describes intervention size and is not a single accumulated residual displacement. Random-head controls match layers and head count, **not edit norms**. Mean ablation removes all input-dependent variation in selected head chunks, including features other than number, and can create atypical activations.

Pointwise descriptive 95% intervals resample the seven recipient noun lemmas, retaining all paired items and both directions together (2,000 draws, seed 0). Random-control variability is reported separately across five seeds, not mixed with noun-bootstrap uncertainty. Seven clusters limit generalization.

`paired_contrasts.csv` reports selected minus seed-averaged random margin loss, opposite-number minus mean same-number loss, and D_joint − ΣD_individual. The last contrast is computed on matched recipients with each individual intervention evaluated separately. Its sign describes non-additivity under these edits; it does not establish a unique redundancy, synergy or recovery mechanism.

## Interpretation boundaries

Projection magnitude measures what a head writes along a selected representation direction. The earlier approximately 74% projection ratio is not a prediction of behavioral contribution and is not a percentage of agreement causally explained. Patching tests the effect of substituting donor information; mean ablation tests sensitivity to removing input-dependent output variation. Neither alone establishes a unique necessary or sufficient circuit. Effects of multiple heads may be non-additive. These experiments do not include LEACE-conditioned late-head ablation and therefore do not directly identify the mechanism of recovery after LEACE.

## Reproduction

```bash
.venv/bin/python -m src.run_head_validation --output results/mechanism/head_validation_rerun
.venv/bin/python -m src.run_head_validation --plot-only
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_interventions.py
```

The pinned model must already be locally cached. Large clean donor activations are kept under the ignored `acts/` tree; a manifest checks model revision, prefix-pool contents and training item IDs. A completed output is protected by `metadata.json`; use a new directory to rerun, or plot-only mode for existing scores.

- `train_ranking.csv`, `head_sets.csv`: frozen train-derived ordering and every selected/random head set.
- `cases.csv`, `minimal_pairs.csv`: donor/recipient provenance and strict pairing.
- `train_means.npz`: mean head outputs and training item IDs.
- `baseline_scores.csv`, `item_scores.csv`: matched per-recipient scores and edit magnitudes.
- `summary.csv`: individual/top-k, seed, direction and structure summaries with intervals.
- `paired_contrasts.csv`: paired control and non-additivity diagnostics.
- `metadata.json`: model/package/source provenance, selection settings and validation.
