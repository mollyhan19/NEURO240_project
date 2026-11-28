# LEACE and downstream attention knockout

## Question and intervention

Does later recovery of subject-number information depend on attending to other prefix tokens? This experiment crosses last-position or subject+last LEACE with downstream attention knockout. It uses Pythia-160M revision `50f5173d932e8e61f858120bcb800b97af589f46`, unquantized float32 forward passes, and the **original E2a 224-item PP/RC test cohort** (112 per structure, seven held-out noun lemmas). It does not substitute the expanded activation-patching cohort or the all-token supported-frame cohort.

Existing E2a erasers are reused, fitted with float64 statistics on unquantized float32 **PP/RC training activations only**. Layer L is the raw output of block L−1. LEACE edits `last`, or both the last subject subtoken and `last` simultaneously. The subject and last positions are distinct in every included example.

At blocks **L+1 through 12**, all attention heads of the **last-token query** are prevented from reading one of:

- `subject`: all annotated subject noun subtokens;
- `determiner`: the opening `The`, a control location;
- `all_prior`: every earlier token, including BOS and intermediate tokens.

Causal masking and right-padding masking remain in place. Self attention is always allowed, with remaining attention weights renormalized. Other queries are not blocked. Thus all-prior knockout prevents subsequent cross-token input to the last-token state, while retaining context already encoded there before the knockout, its residual stream, self-attention transformation, MLPs and normalization. It does not remove all attention computation or all prior contextual information. The cut begins **after** the erased representation; it does not change how that representation was originally constructed. At layer 12 the downstream window is empty.

Each erasure layer (1, 4, 6, 7, 9, 12) has matched baseline, LEACE-only, knockout-only and joint-intervention cells. Both last-only and subject+last LEACE are evaluated. This separates an ordinary knockout effect from additional sensitivity following erasure. Determiner and all-prior cuts differ in information content and number of edges; neither is a fully matched feature-distribution control.

## Behavioral results

Baseline accuracy is **223/224 (99.55%)** and mean correct-minus-incorrect verb margin is **3.5915 logits**. The table reports accuracy after last-only LEACE, and retains knockout-only results for comparison.

| Erasure layer | LEACE only | Subject KO only | LEACE + subject KO | All-prior KO only | LEACE + all-prior KO |
|---|---:|---:|---:|---:|---:|
| 1 | 99.55% | 98.21% | 98.21% | 51.79% | 51.79% |
| 4 | 99.55% | 98.21% | 98.66% | 49.55% | 49.11% |
| 6 | 98.21% | 97.32% | 95.98% | 54.02% | 49.11% |
| 7 | 86.16% | 99.55% | 69.20% | 97.77% | 55.36% |
| 9 | 82.59% | 99.55% | 68.75% | 99.55% | 62.95% |
| 12 | 58.04% | 99.55% | 58.04% | 99.55% | 58.04% |

For each item, the extra erasure loss under knockout is

`I = M_KO − M_LEACE+KO − M_baseline + M_LEACE`.

Positive I means erasure has a larger margin cost when the specified attention edges are unavailable. It is an interaction contrast on the raw logit-margin scale, not a mediation proportion. Intervals resample the seven held-out noun lemmas 2,000 times with all four matched cells retained (seed 0; pointwise 95% percentiles; no multiple-comparison correction).

| Layer | Subject KO: I [95% interval] | All-prior KO: I [95% interval] |
|---|---:|---:|
| 1 | 0.0015 [-0.0003, 0.0032] | 0.0004 [-0.0050, 0.0062] |
| 4 | 0.0013 [-0.0009, 0.0032] | 0.0017 [-0.0086, 0.0112] |
| 6 | 0.0288 [0.0216, 0.0369] | 0.3647 [0.3041, 0.4105] |
| 7 | 0.1235 [0.0835, 0.1613] | 0.6760 [0.6421, 0.7080] |
| 9 | 0.1403 [0.0857, 0.1929] | 0.5666 [0.5311, 0.5965] |
| 12 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |

At layer 7, last-token LEACE reduces accuracy to 86.16%; adding subject knockout reduces it to 69.20%, while subject knockout alone retains 99.55%. However, subject knockout alone already reduces mean margin from 3.5915 to 2.8835 logits. The LEACE-specific interaction is therefore **0.1235 [0.0835, 0.1613] logits**, rather than the entire 0.8314-logit additional knockout effect. With all-prior knockout, the interaction is 0.6760 [0.6421, 0.7080]. Opening-determiner knockout has a small negative interaction (−0.0254 [−0.0364, −0.0148]).

The behavioral pattern appears in both structures: at layer 7, last-only LEACE versus LEACE+subject knockout gives **89.29% → 74.11% in PP** and **83.04% → 64.29% in RC**. Structure-specific margins and interaction intervals are retained in the summary files. Earlier all-prior knockout already severely disrupts unedited behavior; its near-chance joint accuracy cannot be assigned specifically to blocking recovery.

Subject+last LEACE is a supporting condition. At layer 6, adding subject knockout actually improves joint-erasure accuracy from 89.29% to 95.54%. This non-monotonic response rules out a simple universal account in which direct re-reading of the original subject always explains recovery. Nonlinear dynamics, intermediate-token information, changed routing and collateral effects remain possible.

![Recovery and attention knockout](figures/fig_recovery_attention.png)

*Accuracy after last-only and joint LEACE with each knockout (top). Extra erasure loss under knockout, controlling for knockout-only behavior (bottom). Shading gives paired noun-cluster intervals. Layer 12 is the empty-window check.*

## Fresh downstream decoding

For every intervention cell, fresh logistic probes are fitted separately at the edited last-token representation and the final layer. Training, C selection and threshold calibration use the existing train and validation noun splits; held-out labels are used only for evaluation. Each condition receives its own train-fitted standardization. This transformation belongs to the diagnostic probe and is never applied to the model intervention. Probe training uses representations produced under that same intervention, not a baseline-trained probe transferred across distributions.

Last-only LEACE has 50% default-threshold probe accuracy immediately after editing at all six tested layers. This is **not proof that all linear or nonlinear information is absent**: validation-calibrated thresholds reach 57.59% at layer 4 and 54.91% at layer 7, with small score ranges (about 0.000042 and 0.000236). These exploratory, threshold-sensitive residuals qualify the erasure claim.

Final-layer fresh-probe accuracy after last-only LEACE:

| Erasure layer | No KO | Subject KO | All-prior KO |
|---|---:|---:|---:|
| 1 | 100.00% | 98.66% | 77.68% |
| 4 | 100.00% | 99.11% | 87.95% |
| 6 | 100.00% | 98.66% | 85.71% |
| 7 | 98.21% | 92.86% | 87.95% |
| 9 | 95.98% | 81.70% | 73.66% |
| 12 | 50.00% | 50.00% | 50.00% |

Recovery persists even when all later cross-token input to the last position is blocked. At layer 7, final decodability is 87.95% under this cut while agreement accuracy is 55.36%. Decodability and use by the native verb readout therefore remain distinct. These results support **a contribution of downstream cross-token attention**, especially around layers 7–9, but do not establish that recovery requires it or that subject re-reading is the only source. Information already present in nonlinear or weak residual form may become linearly readable through subsequent local transformations. This experiment does not separate those possibilities.

## Validation and limitations

All 14 numerical checks pass. Eager/custom-mask baseline margins match the saved E2a baseline within 0.001648 logits (tolerance 0.005). Blocked attention weights are exactly zero; row sums differ from one by at most 2.38e−7. Batched/unbatched knockout margins differ by at most 0.000488 logits. The nine layer-12 empty-window comparisons and hook-removal check give exactly zero error. Lightweight tests verify masking roles, preserved self attention, upstream timing, exception cleanup and paired-contrast signs.

Attention knockout changes softmax normalization and the model's input distribution. Factorial contrasts control ordinary knockout effects on this scale, but do not isolate a unique causal recovery mechanism or prove mediation. Joint interventions can have nonlinear interactions and floor effects. Seven noun clusters and shared templates limit uncertainty estimates and generalization. Fresh-probe accuracy is specific to the tested probe family and threshold convention; none of these tests proves absence of all concept information.

## Files and reproduction

- `baseline_scores.csv`: aligned baseline behavior for train, validation and test.
- `recovery_attention_items.csv`: 16,128 held-out rows (6 layers × 3 erasure modes × 4 attention conditions × 224 items).
- `recovery_attention_summary.csv`: behavioral results and paired margin-loss intervals, including PP and RC.
- `recovery_attention_interactions.csv`, `recovery_attention_contrasts.csv`: item-level four-cell contrasts and clustered intervals.
- `recovery_attention_probes.csv`: fresh edit-layer/final-layer probes, validation selection, AUC and threshold diagnostics.
- JSON metadata and validation record checkpoint, source/eraser hashes, dependencies, split counts and tolerances.

```bash
.venv/bin/python -m pytest tests -q -p no:cacheprovider
.venv/bin/python -m src.run_recovery_attention --output results/mechanism/recovery_attention_rerun
.venv/bin/python -m src.run_recovery_attention --output results/mechanism/recovery_attention --plot-only
```

Run from the repository root with the existing environment, cached checkpoint and E2a erasers available. A full rerun uses a new output directory. `src/run_recovery_attention.py:collect` captures raw states and behavior in the same forward; `src/mechanisms.py:recovery_mask` defines the cuts and `paired_interaction` defines the contrast.
