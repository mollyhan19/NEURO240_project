# Activation patching

Activation patching tests whether replacing a recipient's hidden state with an unedited donor state changes its next-verb preference. Pythia-160M uses checkpoint `50f5173d932e8e61f858120bcb800b97af589f46`. Each forward pass patches one position at one layer; layers 0–12 are evaluated independently. Layer 0 is the embedding output and layer L is the raw output of block L−1, before final LayerNorm. The positions are the last subject subtoken (`subj`) and final real prefix token (`last`).

## Strict pairs and controls

`src/patching.py:build_pairs` takes the union of contexts from the existing noun-held-out test set and constructs both singular and plural versions of each lemma/context/target-verb combination. The prefixes must have identical token lengths, aligned subject positions, and exactly one differing token ID: the subject token. All other input token IDs match. For example:

- Singular: `The [book] behind the [walls]` → **is** rather than **are**.
- Plural: `The [books] behind the [walls]` → **are** rather than **is**.

The first bracket marks `subj`; the second marks `last`. Only one bracketed activation is replaced in each run. For singular donor → plural recipient, the donor is the singular prefix and the recipient remains the plural prefix; plural donor → singular recipient reverses these roles. Direction labels always mean **donor → recipient**.

There are **238 strict pairs**: 112 PP, 112 RC and 14 simple, with no token-alignment exclusions. Both numbers give 476 recipients. The primary analysis has **448 PP/RC recipients**, comprising 224 pairs; simple sentences are reported separately because subject and last are the same position. This expanded counterfactual cohort is distinct from the original E2a 224-item cohort and E2b 223-item cohort. Their aggregates are not substituted for matched baselines here.

Each recipient also receives three distinct same-number donors from other held-out noun lemmas. These match context, target verbs, number, token length and the single changed subject-token position. Selection uses a seed-0 lemma permutation, independently of model predictions, with the same three donor lemmas used for both numbers of a pair. All seven subject lemmas remain held out from probe/eraser training. There are 1,904 donor–recipient cases and 1,460 unique prefixes.

**The control changes lexical identity.** Opposite-number donors retain the recipient lemma; nontrivial same-number donors necessarily use another lemma in these templates. This is a context-matched replacement control, not a lexical-identity- or perturbation-norm-matched control. Replacing a whole hidden state can alter features besides number.

## Readouts and uncertainty

The recipient margin is `M = logit(correct recipient verb) − logit(incorrect recipient verb)`. Margin loss is `M_baseline − M_patched`; positive values under opposite-number patching indicate movement toward the donor's number. Every comparison uses the identical recipient's saved baseline. Continuous metrics retain all recipients, including baseline errors.

Flip rate is the fraction of **baseline-correct** recipients whose patched margin becomes negative. Same-number results average the three donors within recipient before summarizing; they are not treated as three independent test sentences. The control-adjusted margin loss subtracts this mean same-number loss from the opposite-number loss. Absolute margin changes, edit L2 norms, full next-token KL and KL after excluding and renormalizing the six target verb tokens are also saved. Signed mean control loss can cancel nontrivial changes.

Pointwise 95% percentile intervals use 2,000 paired recipient-noun-lemma bootstrap resamples, seed 0, retaining both number forms, contexts and control bundles together. There are only seven clusters. Donor reuse creates crossed dependence that this recipient-cluster bootstrap does not fully represent; intervals are descriptive, without multiple-comparison correction.

## Results

Baseline PP/RC accuracy is **443/448 (98.88%)**: PP 224/224 and RC 219/224. The five errors are singular RC recipients. Main-cohort mean baseline margin is 3.4956 logits. The complete 476-recipient baseline is 471/476. Flip rates below use the 443 baseline-correct PP/RC recipients.

| Layer | Patched position | Opposite-number flip | Same-number flip | Opposite margin loss | Control-adjusted loss [95% interval] |
|---|---|---:|---:|---:|---:|
| 0 | last | 0.00% | 0.00% | -0.0000 | 0.0000 [0.0000, 0.0000] |
| 0 | subj | 98.87% | 0.38% | 6.9913 | 7.0330 [6.8323, 7.2475] |
| 4 | last | 0.00% | 0.23% | 0.0187 | 0.0108 [-0.0234, 0.0482] |
| 4 | subj | 87.13% | 0.23% | 5.1804 | 5.1953 [4.8729, 5.5190] |
| 6 | last | 1.13% | 0.23% | 0.3481 | 0.3413 [0.2441, 0.4480] |
| 6 | subj | 49.44% | 0.15% | 3.5292 | 3.5558 [3.3121, 3.7646] |
| 7 | last | 81.94% | 0.23% | 4.7596 | 4.7784 [4.5431, 5.0096] |
| 7 | subj | 9.48% | 0.15% | 1.8535 | 1.8610 [1.6981, 1.9902] |
| 9 | last | 91.42% | 0.30% | 5.1128 | 5.1237 [4.9425, 5.3147] |
| 9 | subj | 5.64% | 0.15% | 1.7398 | 1.7507 [1.5707, 1.8857] |
| 12 | last | 98.87% | 0.38% | 6.9913 | 7.0330 [6.8323, 7.2475] |
| 12 | subj | 0.00% | 0.00% | -0.0000 | 0.0000 [0.0000, 0.0000] |

Early subject patches strongly reverse number preference, while early last-token patches have little effect. Between layers 6 and 7, last-token sensitivity rises sharply and subject sensitivity decreases. The crossover occurs in both PP and RC. At layer 7, opposite-number subject/last flip rates are 7.14%/88.39% in PP and 11.87%/75.34% in RC. This supports a change in where full-state substitutions influence agreement; it does not identify a unique transfer circuit.

![Bidirectional patching](figures/fig_patching.png)

*PP/RC only. Solid lines show opposite-number patching and dashed lines show mean same-number controls. Bottom panels show control-adjusted margin loss with paired noun-cluster intervals. Direction labels indicate donor → recipient.*

The two directions share the crossover but differ substantially in strength:

| Layer | Position | Singular donor → plural recipient flip | Plural donor → singular recipient flip |
|---|---|---:|---:|
| 6 | subj | 24.11% | 75.34% |
| 6 | last | 0.45% | 1.83% |
| 7 | subj | 1.79% | 17.35% |
| 7 | last | 68.75% | 95.43% |
| 9 | subj | 0.45% | 10.96% |
| 9 | last | 83.93% | 99.09% |

The direction-specific denominators are 224 baseline-correct plural and 219 baseline-correct singular recipients. Bidirectionality therefore prevents a pooled effect from being mistaken for symmetric influence.

![PP and RC patching](figures/fig_patching_conditions.png)

*Structure-specific flip rates, retaining each structure's own baseline-correct denominator.*

Same-number patching rarely reverses agreement (at most 0.38% in the pooled PP/RC analysis), but is not distributionally inert. At layer 7, subject/last same-number mean absolute margin changes are 0.347/0.421 logits, and non-verb KL values are 0.071/0.108. Corresponding opposite-number KL values are 0.034/0.187. Same-number mean edit norms are 13.249/4.506, versus 8.836/3.956 for opposite-number patches. Thus opposite-number agreement effects cannot be explained merely by a larger average edit norm, but these controls do not exclude all correlated-feature or distributional effects.

## Validation and interpretation

`ActivationPatch` copies unedited **float32** donor activations directly, with no scaler, interpolation or eraser fitting. Cached vectors are indexed by explicit prefix IDs. Every batch checks recipient token sequences and padding before replacement. Existing intervention hooks preserve output structure and remove themselves on exit. There is no float16 cache/online mismatch.

All 15 saved numerical checks pass. Cached-versus-forward margin error is at most 4.77e−7; self-patch error is at most 2.38e−7. Batched/unbatched margin errors are 0.000916 (subject) and 0.000854 (last), below the documented 0.005-logit tolerance. Hook removal, simple-position equivalence and both donor-reproduction checks have zero maximum error.

Embedding subject patching reproduces donor behavior because the only changed input embedding is copied. Final-layer last patching reproduces the donor readout because final normalization and the output head operate pointwise. Conversely, final-layer subject patching cannot affect a distinct last-token readout. These are architectural calibration checks, not independent discoveries of a causal pathway. Simple sentences provide the overlapping-position check and are excluded from the main localization analysis.

The intermediate-layer results support causal influence of the replaced states on agreement under this intervention. They do not show that the logistic probe direction is the feature being used, distinguish a unique attention-mediated pathway, or resolve nonlinear/redundant coding and recovery after LEACE. Whole-state patching and linear erasure answer different questions. Conclusions remain limited to the controlled templates, seven held-out noun lemmas and this checkpoint.

## Files and reproduction

- `minimal_pairs.csv`, `patch_cases.csv`, `prefix_pool.csv`: source IDs, minimal pairs, both directions and all donor assignments.
- `baseline_scores.csv`, `donor_readouts.csv`: matched recipient baselines and unedited donor margins.
- `patch_item_scores.csv`: 49,504 per-case results across 13 layers and two positions, including signed margins, correctness, edit magnitude and collateral metrics.
- `patch_paired_controls.csv`: 12,376 opposite-versus-mean-control comparisons.
- `patch_summary.csv`: layer, position, direction and PP/RC/simple summaries with intervals.
- `patch_validation.json`, `patch_metadata.json`: checks, checkpoint, source/data hashes, package versions and seeds. Float32 activation caches and their manifest are under ignored `acts/pythia-160m/patching_float32/`.

From the repository root, with the existing environment and model available:

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m src.run_patching --output results/mechanism/patching_rerun
.venv/bin/python -m src.run_patching --output results/mechanism/patching --plot-only
```

A full rerun uses a new output directory to preserve completed results. `src/patching.py` supplies pairing and batch-aligned replacement; `src/run_patching.py` supplies inference, matched controls, summaries and figures. No probe or eraser is fitted for this experiment.
