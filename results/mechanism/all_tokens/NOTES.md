# All-token erasure

All-token LEACE tests whether erasing subject-number information at every prefix position has a stronger behavioral effect than editing subject and last alone, and whether number becomes decodable again downstream. The model is Pythia-160M at revision `50f5173d932e8e61f858120bcb800b97af589f46`. All methods are single-layer forward-pass edits at layers **1, 4, 6, 7, 9 and 12**, not a repeated all-layer erasure window.

## Alignment and coverage

`src/token_roles.py` aligns every real prefix token, including BOS, to its template role and within-word subtoken index. A frame is the complete role/subtoken sequence; a fitting cell is **frame × absolute token position**. This fixes structure, length and role at each slot. No eraser pools different positions, and no fallback eraser is applied to unsupported frames. Lexical variants such as different one-word prepositions may still share a frame; this does not establish erasure conditional on every lexical context.

There are ten observed PP/RC frames. Support was defined before inference using training data only: at least ten singular and ten plural examples in a frame. Four frames satisfy this criterion:

| Frame | Structure | Train | Validation | Test | Test singular / plural |
|---|---|---:|---:|---:|---:|
| f00 | PP: one-word preposition, one-subtoken attractor | 322 | 72 | 79 | 44 / 35 |
| f01 | PP: one-word preposition, two-subtoken attractor | 32 | 5 | 6 | 2 / 4 |
| f02 | PP: two-word preposition, one-subtoken attractor | 94 | 18 | 26 | 9 / 17 |
| f03 | RC: one-subtoken subject, attractor and relative verb | 456 | 96 | 112 | 56 / 56 |

The resulting cohort has **904 train, 191 validation and 223 test items** (111 PP, 112 RC). Subject noun lemmas remain disjoint across splits. Training-only exclusions remove 23 train items, one validation item and one test item. Test item 1229 has an unsupported two-word-preposition/two-subtoken-attractor frame (only 5 singular and 2 plural training items). Two-subtoken subject frames have only plural training examples and no test examples; they are also excluded. No noun-held-out labels were used to choose coverage. This is 99.55% coverage of the E2a test set, not a claim covering arbitrary tokenizations.

The f01 cell has only 32 train, five validation and six test examples. The minimum support rule enables fitting, but does not establish precise covariance estimation or reliable held-out decoding. Conclusions for that frame are particularly uncertain. All frame covariances are estimated in a high-dimensional space; LEACE's pseudoinverse does not remove finite-sample uncertainty.

## Intervention and matched comparisons

`src/run_all_tokens.py` extracts unquantized float32 activations, with float64 LEACE statistics fitted on **training rows only**. Float32 baseline caches live in the ignored `acts/pythia-160m/all_tokens_float32/` directory with provenance and row-order checks. Online editing preserves dtype, shape and device. The input is BOS + prefix without the target verb; layer L is the raw output of block L−1 before final LayerNorm. No cached KV state is reused.

Every physical token in a supported frame receives its own map exactly once. The matched `joint` comparator uses the **same fitted maps and cohort**, applied only at the last subject subtoken and last prefix token. Thus adding the intermediate/BOS/determiner edits is assessed without mixing E1/E2a fitting populations. Controls apply seeded random edits (0–4), matching the LEACE norm separately for each item and slot; combined norms are checked numerically. These controls address magnitude, not all potential changes to lexical or syntactic features.

## Behavioral results

Baseline accuracy is 222/223 (99.55%). Margin removal is `1 − mean(edited margin)/mean(baseline margin)`, using matched per-item baselines. Estimates below pool supported PP/RC frames; separate structure results and 2,000-resample paired noun-lemma bootstrap intervals are in `all_token_summary.csv`.

| Layer | Matched joint accuracy | All-token accuracy | Joint margin removed | All-token margin removed | Random-control mean margin removed |
|---|---:|---:|---:|---:|---:|
| 1 | 79.82% | 79.82% | 65.24% | 66.10% | 0.23% |
| 4 | 88.34% | 69.06% | 51.16% | 76.35% | 0.73% |
| 6 | 90.58% | 64.13% | 43.44% | 85.16% | 1.39% |
| 7 | 70.40% | 66.82% | 78.78% | 84.80% | 0.71% |
| 9 | 63.68% | 62.33% | 86.86% | 88.52% | 1.06% |
| 12 | 54.71% | 54.71% | 97.94% | 97.94% | 1.54% |

All-token erasure has a much larger effect than matched joint erasure at layers 4–6. At layer 6, PP and RC accuracies are 63.96% and 64.29%, with margin removal of 85.25% and 85.04%. At layer 12 all-token and joint margins agree item by item: only the final last-token representation can affect the pointwise readout after the last block. This is a numerical/architectural check, not evidence for a particular earlier pathway. Large effects remain subject to correlated-feature and distribution-shift caveats.

![All-token behavior](figures/fig_all_tokens.png)

*Behavior under all-token LEACE, its frame-matched subject+last comparator and position-wise norm-matched random controls. Shading gives paired noun-lemma bootstrap intervals. Pooled estimates retain seven noun clusters; intervals are descriptive and do not imply generalization beyond these templates.*

## Position-specific linear validation: partial

Fresh logistic probes are trained separately for **each frame and slot**, using train activations and the existing validation C grid. They evaluate activations captured during the actual edited forward pass. There are 162 erased slot/layer cells (27 slots × 6 layers), not just a pooled test. Balanced accuracy is reported because frame label proportions differ: a constant predictor can have raw test accuracy of 34.62%, 55.70% or 66.67% while balanced accuracy is 50%. `position_probes.csv` retains class counts, majority baseline, raw accuracy and AUC. The largest training class-mean difference after online editing is 1.35e−6 in L2 norm.

All 162 default-threshold logistic probes have **50% test balanced accuracy**. That is not sufficient to claim all possible linear readouts have been removed. A secondary audit selects a threshold using validation balanced accuracy only, keeping the same fitted logistic score and recording its range. It finds above-chance test readouts in some cells: at layer 6, RC slot 4 (the attractor determiner) reaches 64.29%. Maximum post-erasure score range is about 0.000893. The effects are small on the logistic-score scale and sensitive to threshold choice; numerical/optimization effects and remaining distributional structure are not disentangled. Many cells and thresholds are inspected, so these are exploratory diagnostics, not multiplicity-corrected evidence of a generalizable residual effect.

**The strong position-specific erasure criterion remains PARTIAL.** Default-probe chance is verified, but robust absence of linear information is not. Consequently downstream recovery cannot be assigned exclusively to nonlinear residue. Held-out labels are never used for regularization or threshold selection; an explicit test checks this separation.

![Position validation](figures/fig_position_erasure.png)

*Maximum single-slot test balanced accuracy within each role frame after erasure, under the default threshold (left) and a validation-calibrated threshold (right). Maxima across slots are exploratory summaries; they are not unbiased estimates of a selected probe's population accuracy. The low-support f01 frame has only six test items.*

## Multi-position and nonlinear diagnostics

For each fixed frame, all real-token activations are concatenated in role/absolute-position order; there is no variable-length zero padding that could encode a label. Fresh linear concatenation probes also have 50% balanced accuracy at the default threshold in all 24 frame/layer cells. Threshold-calibrated concatenation results are retained in `linear_probe_audit.csv`; these do not establish uniformly absent cross-position linear readout.

At layer 6, supporting nonlinear probes use a fixed one-hidden-layer MLP (64 units, alpha 0.01, maximum 300 iterations), train-fitted standardization and seeds 0–2. Early stopping uses an internal training split; the held-out validation and test nouns are not used to fit weights or choose this architecture. Baseline and erased representations are tested at each slot and in concatenation. These diagnostics are limited to layer 6 and the specified probe family.

Mean ± seed SD of erased balanced accuracy:

| Frame | Subject position | Intermediate position | Last position | Concatenated positions |
|---|---:|---:|---:|---:|
| f00 | 61.69 ± 9.18% | 85.16 ± 7.66% | 61.33 ± 4.44% | 83.94 ± 8.82% |
| f01 | 75.00 ± 12.50% | 70.83 ± 14.43% | 75.00 ± 25.00% | 66.67 ± 36.08% |
| f02 | 53.27 ± 14.17% | 74.07 ± 18.79% | 59.15 ± 8.25% | 60.78 ± 7.47% |
| f03 | 59.52 ± 10.91% | 73.81 ± 10.91% | 61.61 ± 13.95% | 74.70 ± 8.44% |

Intermediate columns identify the attractor determiner in f00/f02, the preposition in f01, and the relative marker in f03; these are descriptive examples, not positions selected through a held-out model-selection procedure. Seed SD is **not** a confidence interval. Results in f01 are particularly unstable because of its six test items.

Nonlinear decodability survives at individual positions. Concatenation also supports decoding, but does not clearly exceed the strongest single-position probe: for example f00 concatenation averages 83.94%, versus 85.16% at the attractor determiner. A concatenated MLP also has more input parameters. These results therefore do not establish a joint-only or XOR-like code, nor that the language model uses the MLP-decodable information. The residual calibrated linear readout also prevents a clean purely nonlinear interpretation.

## Downstream recovery

Each downstream last-token probe is fitted on the corresponding **edited** train representations, selects regularization on edited validation representations, and evaluates held-out nouns in the same frame. After layer-6 all-token erasure, default balanced accuracy is 50% at the edited last position in each frame. By layer 12:

| Frame | All-token erasure | Matched joint erasure |
|---|---:|---:|
| f00 | 66.17% | 97.44% |
| f01 | 50.00% | 100.00% |
| f02 | 60.13% | 100.00% |
| f03 | 69.64% | 98.21% |

Thus all-token erasure weakens but does not universally prevent later decoding. At the edited layer every real prefix position was modified, so recovery cannot simply be attributed to an untouched prefix token at that layer. Nonlinear information, cross-position computations, residual linear readout and finite-sample erasure limitations remain possible; the present data do not distinguish their causal contributions. Last-layer and nonlinear probe accuracy should not be confused with agreement accuracy or restoration of the baseline margin.

## Outputs and reproduction

- `token_alignment.csv`, `coverage.csv`, `frames.json`, `cohort.csv`, `excluded_items.csv`: complete alignment/support audit and item-level inclusion.
- `erasers/`: separate reusable full-precision-fitted affine maps per layer, frame and slot.
- `all_token_item_scores.csv`, `all_token_summary.csv`: behavior, matched baselines, seed-level controls, edit magnitudes and noun-cluster intervals.
- `position_probes.csv`, `position_edit_magnitudes.csv`, `linear_probe_audit.csv`: conditional decoding, numerical mean differences and threshold sensitivity.
- `multi_position_probes.csv`, `nonlinear_probes.csv`, `all_token_recovery.csv`: joint readouts and supporting recovery diagnostics.
- JSON metadata/checks record checkpoint, source/data hashes, package versions, seeds and numerical tolerances. Caches are float32 and ignored by Git.

Run from the repository root with the existing environment and pinned model cached:

```bash
.venv/bin/python -m pytest tests/test_interventions.py tests/test_followups.py tests/test_subject.py tests/test_all_tokens.py -q
.venv/bin/python -m src.run_all_tokens --output results/mechanism_all_tokens_rerun --layers 1 4 6 7 9 12
```

Use a new output directory to preserve completed results. The runner repeats the training-only coverage audit, reuses only provenance-matched float32 caches, fits maps, evaluates interventions/controls, trains probes and generates the figures. Probe threshold diagnostics are derived from the same fits without additional forward passes. `--plot-only` redraws a completed directory. The E2a factorial analysis remains a separate inference-free calculation on its original 224-item cohort.
