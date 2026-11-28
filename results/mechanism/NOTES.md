# Subject-token erasure

Cross-experiment facts: [evidence summary](EVIDENCE.md). Detailed consistency checks, cohort definitions and reproducibility qualifications: [final validation](VALIDATION.md).

Subject-only LEACE and a matched last-token comparison in Pythia-160M. The experiment tests whether the behavioral effect of erasing subject number depends on the position edited, using the same checkpoint, noun-held-out splits and behavioral readout as the original intervention experiment.

## Method

- Model/tokenizer revision: `50f5173d932e8e61f858120bcb800b97af589f46`; float32, evaluation mode, MPS. Seeds: 0 for fitting/reproducibility and 0–4 for random controls. Versions and source/data hashes are recorded in `subject_metadata.json`.
- Data: 1,427 controlled templates; 985 train, 204 validation, 238 test examples, with 29/6/7 disjoint subject noun lemmas. All erasers use training rows only. Fresh logistic probes select regularization on validation rows and evaluate on test rows.
- Layer 0 is the embedding; layer L is the raw output of block L−1, before final LayerNorm. Inputs are BOS + prefix, without the target verb, with right padding.
- `subj` is the **last subject subtoken**, matching the existing extraction convention. Seventeen examples have two subject subtokens. Only the final subtoken is edited. `last` is the final real prefix token. `token_spans.csv` records both indices for every item.
- Primary erasers are fitted in float64 on the conventional float16 activation caches. The same affine map is applied to online float32 activations. Subject erasers are newly fitted; last-token erasers reuse the saved intervention/follow-up artifacts.
- Baseline and both intervention positions are scored in the same environment on the identical 238 items. The margin is logit(correct verb) − logit(incorrect verb); effect is 1 − mean(edited margin) / mean(baseline margin).
- Subject controls use five random directions, each rescaled item by item to match the subject LEACE edit norm. These are magnitude-matched edits, not ordinary orthogonal projection ablations. Individual seed results and edit magnitudes are retained.
- Intervals use 2,000 paired noun-lemma cluster bootstrap resamples. Seven held-out lemmas provide limited coverage; intervals are descriptive, not population-level guarantees.

## Validation

The original last-token activation caches match the new extraction exactly after float16 conversion at all 13 layers. The saved per-item baseline is reproduced exactly: 237/238 correct (99.58%), mean margin 3.673159. All subject positions match the final index of the independently computed subject spans; all split lemma sets are disjoint. Subject activations are stored as thirteen [1,427, 768] arrays under the ignored `acts/` directory.

Identity hooks at layers 0, 7 and 12 reproduce baseline logits exactly. At layer 7, direct affine editing and the captured online representation agree within 2.39e−7; earlier layers are unchanged. Batched versus unbatched subject-intervention margins differ by at most 0.00110. Hooks are removed after evaluation. Numerical checks and tolerances are saved in `subject_validation.json`; lightweight tests additionally cover selected positions, row reordering, padding rejection, invalid indices and cleanup on exceptions.

### Precision check

Fresh probes on the erased float16-derived caches score 50% at every layer. Applying those cache-fitted maps to unquantized float32 activations leaves small rounding residuals: fresh subject-probe test accuracy ranges from 35.71% to 57.14%, rather than uniformly 50%. These are recorded separately as `online_test_acc` in `subject_reprobe.csv`; cached chance should not be presented as proof of exact online erasure.

To assess this discrepancy, LEACE was also fitted directly on unquantized float32 **training** representations, using float64 fitting statistics. Fresh probes on the resulting erased representations score 50% on validation and test at every layer. Behavioral accuracy is identical to the primary run at every layer; the largest per-item margin difference is 0.00367 logits, and the largest change in the aggregate margin-removal fraction is below 0.00004. Results are in `subject_precision.csv`. Thus the position-dependent behavioral findings are stable to this fitting-precision choice. This check does not establish removal of nonlinear information.

## Results

Baseline accuracy: **99.58%**. Values below are from the cache-fitted primary experiment; effect is the percentage of baseline mean margin removed.

| Layer | Subject accuracy | Last accuracy | Subject effect | Last effect |
|---|---:|---:|---:|---:|
| 0 | 85.71% | 99.58% | 46.00% | 0.16% |
| 1 | 76.47% | 99.58% | 66.82% | 0.48% |
| 2 | 82.35% | 99.58% | 66.54% | 0.21% |
| 3 | 76.05% | 99.58% | 71.71% | 0.14% |
| 4 | 87.82% | 99.58% | 52.96% | 0.27% |
| 5 | 81.09% | 99.16% | 56.83% | 2.29% |
| 6 | 90.34% | 98.32% | 41.48% | 5.09% |
| 7 | 97.48% | 89.08% | 22.21% | 51.32% |
| 8 | 97.90% | 85.71% | 25.98% | 56.32% |
| 9 | 97.48% | 82.77% | 26.76% | 60.84% |
| 10 | 97.06% | 78.15% | 24.53% | 73.44% |
| 11 | 97.48% | 78.57% | 23.74% | 78.95% |
| 12 | 97.06% | 60.92% | 7.42% | 93.17% |

Findings:

- **Early subject erasure has substantial behavioral effects where last-token erasure has little effect.** At layer 1, subject erasure removes 66.82% of the margin (lemma-clustered interval 51.43–90.06%), compared with 0.48% at last. Layer 3 has the largest subject effect: 71.71%.
- **Sensitivity shifts toward the last position around layers 6–7.** At layer 6, subject/last effects are 41.48%/5.09%; at layer 7 they are 22.21%/51.32%. This supports a change in where a number-associated representation is behaviorally consequential under these interventions. It does not establish a single transfer layer or identify a unique pathway.
- **Subject erasure is not entirely ineffective in late layers.** At layers 8–11 it still reduces the margin by about 24–27%, although accuracy stays near 97–98%. For PP/RC separately, margin effects remain about 17–22%. Accuracy alone would miss this residual influence.
- **The final-layer subject effect is entirely from simple examples.** In simple items, subject = last; in PP/RC, final-layer subject editing has exactly zero margin effect. At the final block output, no later attention operation can transmit a subject-only edit to another position. This architectural fact should not be interpreted as independent evidence that transfer occurred earlier.
- **Magnitude-matched subject controls have small effects.** Across layers, five-seed mean margin removal ranges from approximately 0.003% to 0.978%; mean accuracy is 99.58%, except layer 2 at 99.66%. Seed-level variability is included in the summary. These controls weaken an edit-size-only explanation, but do not establish that all collateral effects are excluded.

Subject and last-token erasers are fitted separately on their respective training representations: the comparison changes both the intervention location and its position-specific affine map. It is not a test holding the numerical edit fixed across positions. Removing a number-correlated component can also affect correlated lexical features.

The results support the importance of intervention **position** when comparing decodability with behavior. They are consistent with the attention-knockout findings, but do not distinguish recovery from other tokens from nonlinear residual information. Joint subject/last erasure and activation patching are separate experiments; no results from them are implied here.

## Figure

![Subject and last-token LEACE](figures/fig_subject.png)

*Agreement accuracy (a) and fraction of baseline logit margin removed (b) under subject-token LEACE, last-token LEACE and subject magnitude-matched random edits. Shading shows paired noun-lemma bootstrap intervals. Panel (c) separates prepositional-phrase and relative-clause items, where subject and last positions differ. All conditions share per-item baselines.*

## Outputs and reproduction

- `subject_item_scores.csv`: item IDs, conditions, position, layer, method, seed, matched baseline/intervened correctness and margins, absolute and relative edit norms.
- `subject_summary.csv`: overall, sentence-condition and congruence summaries, original and erased probe accuracy, seed variability and cluster intervals. Probe columns describe the complete test set, not separately fitted subgroup probes. Random-control post-erasure probe accuracy is not evaluated.
- `subject_reprobe.csv`: cached and online-representation fresh-probe results; `subject_precision.csv`: full-precision-fit sensitivity results.
- `erasers/`: reusable subject affine maps; `token_spans.csv`: token-position audit; JSON files: numerical validation and provenance.

From the repository root, with the existing environment and pinned model cached:

```bash
.venv/bin/python -m pytest tests/test_interventions.py tests/test_followups.py tests/test_subject.py -q
.venv/bin/python -m src.run_subject --output results/mechanism_rerun
```

The runner validates the existing template/last cache, adds missing subject caches without overwriting existing ones, performs hook checks, runs the layer sweep and controls, checks fitting precision and generates figures. Completed output directories are protected; use a new directory for a new run. Reproducing the fixed model on a new machine first requires downloading the revision above and generating the original last-token caches and erasers using the existing intervention pipeline.

Redraw the saved figure without inference:

```bash
.venv/bin/python -m src.run_subject --output results/mechanism --plot-only
```


## Joint subject + last-token LEACE

The joint intervention applies two position-specific LEACE maps simultaneously to the original output of one layer. Both maps use float64 fitting statistics on **unquantized float32 training activations**. The online model remains float32. Saved float16 caches are not used to fit these maps. `src/run_joint.py` runs both the single-position comparators and joint intervention with matched per-item baselines.

### Fitting precision and sentence structure

`precision_by_condition.csv` compares the full-precision-fit subject-only and last-only runs against the preserved cache-fitted experiment, using identical test items. Maximum differences across layers and both positions are:

| Test subset | Absolute difference in mean margin | Maximum per-item margin difference | Absolute difference in margin removal (percentage points) |
|---|---:|---:|---:|
| all | 0.001762 | 0.039917 | 0.04796 |
| pp | 0.002456 | 0.039917 | 0.06399 |
| rc | 0.000993 | 0.019958 | 0.02968 |
| simple | 0.002359 | 0.029724 | 0.04736 |

Subject-only accuracy is identical between fitting precisions at every layer and in each subset. Last-only accuracy is identical except at layer 12: one PP item (ID 494) changes from margin +0.006409 to −0.003601, changing overall accuracy from 60.92% to 60.50%. The largest overall mean-margin difference is 0.001762 logits and the largest overall effect difference is 0.04796 percentage points. The continuous behavioral measures support the same qualitative findings, while near-zero-margin classifications remain precision-sensitive.

PP and RC independently show the subject/last crossover between layers 6 and 7 in the full-sample-fit comparison:

| Subset | Layer | Subject margin removed | Last margin removed | Subject accuracy | Last accuracy |
|---|---:|---:|---:|---:|---:|
| PP | 6 | 37.10% | 4.00% | 95.54% | 100.00% |
| PP | 7 | 17.76% | 50.31% | 100.00% | 91.96% |
| RC | 6 | 39.94% | 6.32% | 87.50% | 96.43% |
| RC | 7 | 19.00% | 58.06% | 97.32% | 84.82% |

### Overlap-free mechanism analysis

The primary joint-mechanism analysis uses **PP and RC only**, with 927 train, 192 validation and 224 test examples; subject noun lemmas remain disjoint (29/6/7). Both maps are refitted using this same training cohort, and recovery probes are trained and validated within it. Test counts are 112 PP and 112 RC. Baseline is 223/224 correct (99.55%). Simple examples are excluded from fitting as well as evaluation in this analysis, so subject and last are distinct physical tokens for every item. This analysis changes the fitting cohort relative to the original full-template analysis; its causal comparisons use its own identically fitted single-position controls.

A full-sample compatibility analysis is also retained in the parent directory. In its simple items, the subject map takes priority and the shared token is edited exactly once. The two maps were fitted on different position distributions; substituting the subject map for the last map on overlapping items changes the mixed last-position distribution. A fresh probe can consequently remain above chance at the intervention layer. Those mixed-cohort results must not be described as complete simultaneous erasure or used alone to claim recovery from an erased last representation. The overlap-free analysis avoids this ambiguity.

### Behavioral results (PP + RC)

| Layer | Subject accuracy | Last accuracy | Joint accuracy | Subject margin removed | Last margin removed | Joint margin removed |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 85.71% | 99.55% | 85.71% | 47.10% | -0.15% | 47.12% |
| 1 | 76.34% | 99.55% | 76.34% | 67.75% | -0.08% | 67.77% |
| 3 | 76.34% | 99.55% | 76.34% | 71.65% | -0.19% | 71.63% |
| 6 | 91.52% | 98.21% | 89.29% | 38.42% | 4.38% | 44.23% |
| 7 | 98.66% | 86.16% | 74.55% | 18.34% | 57.06% | 76.05% |
| 9 | 99.55% | 82.59% | 69.20% | 21.72% | 61.05% | 83.14% |
| 12 | 99.55% | 58.04% | 58.04% | 0.00% | 95.10% | 95.10% |

Findings:

- At early layers (0–3), joint erasure closely matches subject-only erasure; adding last-token erasure has little additional effect.
- Around layer 7, the joint intervention is stronger than either single-position intervention: accuracy is 74.55%, compared with 86.16% for last-only and 98.66% for subject-only; margin removal is 76.05%, compared with 57.06% and 18.34%.
- Joint erasure **does not prevent downstream recovery**. Both edited positions are at 50% same-layer fresh-probe accuracy at all 13 layers in this cohort. After layer-6 joint erasure, last-token decoding reaches 100% at layer 7 and 99.55% at layer 12, while agreement accuracy remains 89.29%. After layer-7 joint erasure it recovers to 88.39% by layer 12, lower than the 98.21% after last-only erasure. Recovery can therefore persist without recovering the original behavior.

Joint random controls use seeds 0–4 and match the LEACE edit norm separately at each position on each item. Across layers, seed-mean margin removal ranges from -0.19% to 1.52%; seed-mean accuracy ranges from 99.46% to 99.55%. Per-item joint edit magnitude is the Euclidean norm over the concatenated unique-token changes. Numerical checks confirm matching within 0.0001.

### Downstream decodability

Recovery is measured on representations captured during actual edited forward passes for all train/validation/test items. Each fresh logistic probe is fitted only on edited train representations, selects C on edited validation representations, and evaluates edited held-out nouns. Subset accuracies use predictions from that same probe, rather than separately training a probe on each subset. `joint_probe_predictions.csv` retains test-item predictions for independent checks.

| Erasure layer | Joint subject probe, same layer | Joint last probe, same layer | Joint last probe, next layer | Joint last probe, layer 12 | Last-only probe at layer 12 |
|---|---:|---:|---:|---:|---:|
| 0 | 50.00% | 50.00% | 57.14% | 81.25% | 100.00% |
| 1 | 50.00% | 50.00% | 79.02% | 64.29% | 100.00% |
| 3 | 50.00% | 50.00% | 91.07% | 71.88% | 100.00% |
| 6 | 50.00% | 50.00% | 100.00% | 99.55% | 100.00% |
| 7 | 50.00% | 50.00% | 89.29% | 88.39% | 98.21% |
| 9 | 50.00% | 50.00% | 79.46% | 75.89% | 95.98% |
| 11 | 50.00% | 50.00% | 78.12% | 78.12% | 95.98% |
| 12 | 50.00% | 50.00% | — | 50.00% | 50.00% |

A return of linear decodability is distinct from restoration of the original behavioral margin. These experiments do not identify the source of recovered information: intermediate unedited tokens and nonlinear residue remain possible. They also do not establish that the concept is globally unused when a local intervention has a small effect. Position-specific erasers can affect correlated lexical features, and random controls do not eliminate every collateral explanation.

At layer 12 there is no downstream transformer block: a subject edit cannot affect the distinct last position after that layer's output, so the joint and last-only behavior should agree on PP/RC. This is an architectural sanity check, not evidence of a specific earlier transfer path.

### Figures and reproduction

![Joint behavioral effects](non_simple/figures/fig_joint.png)

*Full-precision-fit subject, last and joint LEACE on the PP/RC cohort, with position-wise norm-matched random controls. Columns show the pooled cohort and each structure separately; rows show agreement accuracy and margin removal. Shading is the paired noun-lemma cluster bootstrap interval (2,000 resamples, seven held-out lemmas).*

![Joint recovery](non_simple/figures/fig_joint_recovery.png)

*Fresh last-position probe accuracy after subject-only, last-only or simultaneous erasure, evaluated at the intervention layer and every later layer. Blank cells precede the intervention; values are held-out test accuracy, not model agreement accuracy.*

The `non_simple/` directory contains the primary overlap-free results, while the parent `joint_*` outputs retain the full-sample comparison and `precision_by_condition.csv` records the precision audit. Both use the same implementation. Each contains reusable full-precision-fitted erasers, per-item scores, summary tables, fresh-probe metrics and predictions, numerical checks, figures and provenance. The original subject-only outputs provide the full-template precision reference.

```bash
# Full-sample comparison and fitting-precision audit
.venv/bin/python -m src.run_joint --output results/mechanism_joint_rerun
# Primary overlap-free mechanism analysis
.venv/bin/python -m src.run_joint --output results/mechanism_joint_pp_rc_rerun --non-simple
# Lightweight hook/regression tests
.venv/bin/python -m pytest tests/test_interventions.py tests/test_followups.py tests/test_subject.py -q
```

Run from the repository root with the existing environment, model revision and original subject-erasure reference outputs. Choose new output directories; completed joint results are protected. `--plot-only` redraws a completed directory without inference.


## Factorial interaction of subject and last-token erasure

The 2×2 analysis uses only the saved **E2a PP/RC** results in `non_simple/joint_item_scores.csv`: the same 224 test items, seven held-out noun lemmas, baseline and newly fitted single/joint erasers. E1's 238-item results and E2b's supported-frame cohort are not mixed into this analysis. There are no additional model forward passes.

For each item and layer, `I = M_subject + M_last − M_baseline − M_joint` (raw correct-minus-incorrect verb logits). Positive I means the joint margin loss exceeds the sum of the single-position losses; negative I means it is smaller. This sign is the negative of the usual interaction contrast on the margin itself. Estimates average the paired item-level contrasts. Intervals resample whole noun lemmas with replacement 10,000 times, preserving all four cells and using item-weighted means; seed 0. Intervals are pointwise 95% percentiles, without a multiple-comparison correction.

| Layer | PP + RC: I [95% interval] | PP: I [95% interval] | RC: I [95% interval] |
|---|---:|---:|---:|
| 0 | 0.0059 [-0.0057, 0.0156] | 0.0104 [-0.0089, 0.0271] | 0.0015 [-0.0036, 0.0065] |
| 1 | 0.0037 [0.0001, 0.0078] | 0.0043 [0.0009, 0.0073] | 0.0032 [-0.0014, 0.0085] |
| 2 | 0.0040 [0.0013, 0.0065] | 0.0060 [0.0032, 0.0084] | 0.0020 [-0.0011, 0.0052] |
| 3 | 0.0059 [0.0020, 0.0102] | 0.0114 [0.0069, 0.0160] | 0.0004 [-0.0040, 0.0051] |
| 4 | 0.0179 [0.0085, 0.0304] | 0.0251 [0.0145, 0.0393] | 0.0107 [-0.0014, 0.0236] |
| 5 | 0.0379 [0.0198, 0.0592] | 0.0418 [0.0222, 0.0642] | 0.0341 [0.0160, 0.0541] |
| 6 | 0.0514 [0.0279, 0.0771] | 0.0472 [0.0259, 0.0755] | 0.0556 [0.0286, 0.0859] |
| 7 | 0.0234 [0.0005, 0.0399] | -0.0012 [-0.0451, 0.0357] | 0.0480 [0.0242, 0.0709] |
| 8 | 0.0028 [-0.0220, 0.0212] | -0.0027 [-0.0402, 0.0359] | 0.0084 [-0.0194, 0.0327] |
| 9 | 0.0134 [-0.0083, 0.0308] | 0.0123 [-0.0211, 0.0428] | 0.0144 [-0.0127, 0.0374] |
| 10 | -0.0115 [-0.0222, -0.0021] | -0.0141 [-0.0422, 0.0195] | -0.0090 [-0.0334, 0.0115] |
| 11 | -0.0392 [-0.0575, -0.0227] | -0.0590 [-0.1021, -0.0178] | -0.0193 [-0.0438, 0.0002] |
| 12 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |

Non-additivity is modest on this margin scale: the largest positive pooled estimate is 0.0514 logits at layer 6 (about 1.43% of the baseline mean margin); layer 11 is −0.0392 logits. At layer 7 the PP interval includes zero while the RC interval does not. The stronger joint behavioral effect is therefore largely compatible with adding the two single-position margin losses. Neither a nonzero interaction nor approximate additivity distinguishes redundancy, downstream recovery, nonlinear computation or other mechanisms. Seven noun clusters and the many pointwise comparisons limit precision and population-level inference. Layer 12 gives exactly zero, consistent with the final-layer architectural check.

Outputs: `non_simple/factorial_item_scores.csv`, `factorial_summary.csv`, `factorial_metadata.json` and [the interaction figure](non_simple/figures/fig_factorial.png). Reproduce without inference:

```bash
.venv/bin/python -m src.factorial --input results/mechanism/non_simple/joint_item_scores.csv --output results/mechanism/non_simple
```

## All-token erasure

The all-token experiment uses separate supported-frame/position erasers, verifies individual slots and concatenated representations, and evaluates nonlinear probes and downstream recovery. It uses a coverage-defined 223-item cohort and its own matched subject+last comparator; it is not substituted into the 224-item factorial analysis. See [all-token methods, results and limitations](all_tokens/NOTES.md). The strongest position-wise removal claim remains **partial**: default logistic classifiers are at chance in balanced accuracy, but validation-calibrated thresholds reveal residual linear readout in some cells. Nonlinear probes also retain information.


## Activation patching

Strict singular/plural minimal pairs are evaluated in both donor-to-recipient directions, with three context-matched same-number lexical donors per recipient. The primary cohort contains 448 PP/RC recipients from 224 pairs, with separate matched baselines; simple cases are diagnostic only. Early subject sensitivity gives way to stronger last-token sensitivity near layers 6–7 in both structures, with substantial directional asymmetry. Same-number replacements rarely flip agreement but alter other predictions. See [patching methods, results and limitations](patching/NOTES.md).


## Recovery mechanism: LEACE × attention knockout

Joint interventions use the original 224-item E2a PP/RC cohort and existing float32-fit erasers. Downstream last-query cuts target subject tokens, the opening determiner or all prior positions, with matched knockout-only conditions and fresh condition-specific downstream probes. Attention contributes to the behavioral response around layers 7–9, but final number decodability persists even without subsequent cross-token input. See [methods, results and limitations](recovery_attention/NOTES.md).

## Feature-level causality: directional patching

On the expanded 448-recipient strict PP/RC pairs, donor-coordinate replacement along the original logistic probe direction produces substantial agreement effects relative to complementary and norm-matched random edits. At layer 7 last, probe/full margin losses are 4.0946/4.7596 logits; this descriptive ratio is not a unique causal contribution. Both directions, same-number lexical controls and structure-specific results are retained. See [directional methods, results and limitations](directional_patching/NOTES.md).
