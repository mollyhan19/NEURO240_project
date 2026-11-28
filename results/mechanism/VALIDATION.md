# Final validation checklist

Concise numerical findings are in [EVIDENCE.md](EVIDENCE.md). This checklist provides the detailed cross-experiment audit. Numerical values are checked against saved outputs; direct effects, supporting diagnostics and unresolved explanations are separated below. The inference-free audit is `src/validate_evidence.py`, with machine-readable findings in [evidence_validation.json](evidence_validation.json) and exact values/selectors in [evidence_summary.csv](evidence_summary.csv).

## Cohorts and common definitions

All experiments use Pythia-160M; the pinned intervention checkpoint/tokenizer is `50f5173d932e8e61f858120bcb800b97af589f46`. Noun lemmas are disjoint across train/validation/test (29/6/7). Inputs are BOS + prefix, without the target verb. **Layer 0 = embeddings; layer L = raw output of block L−1, before final LayerNorm.** `subj` means the last subject subtoken, not an average over the noun. There are 17 two-subtoken subjects in the original 1,427 templates.

| Evidence | Train / validation / test | Held-out behavioral baseline | Distinction |
|---|---|---|---|
| Original interventions, last-token follow-ups, original E1 | 985 / 204 / 238 | 237/238; mean margin 3.673159 | Includes 14 simple items where subject = last. Follow-up margins differ slightly within documented MPS tolerances. |
| E2a and E5 joint interventions | 927 / 192 / 224 | 223/224; E2a mean 3.591458; E5 mean 3.591495 | PP/RC only; both erasers fitted on PP/RC train rows. E5 re-scores using eager attention. |
| E2b all-token erasure | 904 / 191 / 223 | 222/223; mean 3.595715 | Training-supported role frames; its matched joint comparator is refitted on this cohort. |
| E4 and E6 patching | Original probe's training split; 448 PP/RC recipients from 224 pairs | 443/448; mean 3.495636 | Both number forms of each strict pair. 28 simple recipients are separate E4 diagnostics. |

B1 uses the original 224 PP/RC **subset**, but the original full-cohort-fitted erasers. It is not the same fitted experiment as E2a. Same item count does not imply identical intervention conditions. E1's non-simple subset plots also retain full-cohort fitting. For single-versus-joint claims, use E2a's own refitted single-position results.

- **Margin:** M = logit(correct recipient verb) − logit(incorrect recipient verb); accuracy = fraction M > 0.
- **Margin loss:** matched mean(M_baseline − M_edited), in logits. **Margin removed:** 1 − mean(M_edited)/mean(M_baseline). These are different units; removal can be negative or exceed 100% and is not clipped.
- **Patching flip:** baseline-correct recipients with edited M < 0, divided by the baseline-correct denominator. It is not 1 − overall accuracy. Continuous analyses retain baseline errors.
- **B1 contrasts:** coefficients for subject/attractor ±1 coding are multiplied by two to give plural-minus-singular contrasts; these are not the agreement margin itself.
- **KL:** KL(baseline || edited), in nats. “Other” excludes and renormalizes only the six target forms is/are, was/were, has/have; other number-sensitive verbs remain.
- Most intervals use 2,000 paired noun-lemma resamples; E2a factorial intervals use 10,000. All are pointwise/descriptive with seven noun clusters. Random/MLP seed SD is not a confidence interval. Patching donor reuse and shared templates are not fully captured by recipient-lemma clustering.

## Report-ready findings and evidence strength

| Experiment | Verified numerical evidence | What it directly supports |
|---|---|---|
| **E1: position** | Original 238-item layer 1 subject/last accuracies: **76.47% / 99.58%**. Layer 7: **97.48% / 89.08%**. [Source](subject_summary.csv) | Erasure effects depend on position and layer. PP and RC show the crossover separately; a small local effect does not establish global non-use. |
| **E2a: joint erasure** | On its matched 224 items at layer 7, subject/last/joint accuracy = **98.66% / 86.16% / 74.55%**; margin removed = **18.34% / 57.06% / 76.05%**. Joint final decoding recovers to **88.39%**. [Source](non_simple/joint_summary.csv), [recovery](non_simple/joint_recovery.csv) | Joint editing causes a larger effect, but does not prevent recovery. Layer-6 joint final decoding is **99.55%**, while agreement is **89.29%**. |
| **E2a: factorial** | I = M_subject + M_last − M_baseline − M_joint. Layer 6: **0.0514 [0.0279, 0.0771] logits**; layer 11: **−0.0392 [−0.0575, −0.0227]**. [Source](non_simple/factorial_summary.csv) | Non-additivity is modest on this scale. Neither interaction nor additivity identifies redundancy or recovery. |
| **E2b: all tokens** | Layer 6 all-token/joint accuracies = **64.13% / 90.58%**; margin removed = **85.16% / 43.44%**. All-token random mean removal = **1.39%**. [Source](all_tokens/all_token_summary.csv) | Adding intermediate/BOS edits matters relative to the frame-matched joint control. Complete erasure remains **PARTIAL**. |
| **E3: windows** | Window [1,6]: **97.90%** agreement, **5.41%** margin removed. Window [1,12]: **64.71%**, **86.38%** removed; [12,12]: **60.50%**, **93.12%** removed. Before the layer-7 eraser, probes recover **98.74–99.16%** for starts 1–6. [Source](../followups/window_effects.csv), [probes](../followups/window_recovery.csv) | Repeated local linear erasure does not prevent later decoding; earlier erasure is not exactly behaviorally irrelevant. Mechanism is not isolated. |
| **E4: full patching** | PP/RC subject/last flip rates: layer 6 **49.44% / 1.13%**, layer 7 **9.48% / 81.94%**, layer 9 **5.64% / 91.42%**. [Source](patching/patch_summary.csv) | Whole-state substitutions have an early-subject/later-last crossover in both structures. Effects are bidirectionally asymmetric. |
| **E5: LEACE × attention KO** | Layer 7: baseline/KO-only/last-LEACE/combined accuracies **99.55% / 99.55% / 86.16% / 69.20%** for subject KO. Extra erasure loss **0.1235 [0.0835, 0.1613] logits**. Under all-prior KO after LEACE, final probe accuracy is still **87.95%**. [Behavior](recovery_attention/recovery_attention_summary.csv), [contrast](recovery_attention/recovery_attention_contrasts.csv), [probes](recovery_attention/recovery_attention_probes.csv) | Downstream cross-token attention contributes under the tested intervention, but is not necessary for all later decodability. The entire KO effect is not LEACE-specific. |
| **E6: probe-coordinate patching** | Layer 7 last: full/probe/complement/random margin loss = **4.7596 / 4.0946 / 0.5720 / 0.0400 logits**. Layer 9 last: **5.1128 / 4.7053 / 0.3764 / 0.0597**. [Source](directional_patching/directional_summary.csv) | The original probe direction can causally influence behavior under donor-coordinate replacement. It does not establish unique necessity or a causal-share decomposition. |

**Last-token controls and diagnostics.** B1 baseline subject/attractor contrasts are **7.1829 / 0.9583 logits**; after layer-7 LEACE they are **3.3097 / 0.7071**, and after layer-12 LEACE **0.2904 / 1.0254**. A consistent increase in attractor influence is not observed. B3's maximum seed-mean margin removal is **0.676%** for random directions and **0.727%** for training-derived directions, with minimum accuracies **99.33% / 99.24%**. B4 online same-layer decoding is 50% at layers 0–11 and 49.58% at layer 12; its layer-7 LEACE decoding is **50% → 94.96% at layer 8 → 98.74% at layer 12**, on 238 items. B2 layer-7/layer-12 KL excluding the six target forms is **0.02237 / 0.07535 nats**. B5 layer-0 last LEACE removes **0.1595%** of the margin, with **99.58%** accuracy. Exact values and file selectors are in the evidence CSV.

Standalone attention knockout is different from the E5 joint experiment: The standalone attention experiment cuts all later queries → subject at blocks **L through 12** (inclusive), or last → subject at one/all blocks. Cutting last → subject at all 12 blocks retains **98.32%** accuracy but removes **26.35%** of the margin. This supports robustness to those cuts, not a quantified claim that information “mostly” travels via intermediate tokens. Attention weights are descriptive, not causal evidence on their own.

## E5 and E6 implementation checks

**E5 — PASS for implementation; PARTIAL for a unique recovery explanation.** LEACE is applied at output layer L. Knockout starts at block L+1 through 12 using 1-based output-layer labels (Python block indices L through 11), all heads, **last query only**. Subject, opening-determiner and all-prior masks preserve self attention and padding/causal masking; all-prior includes BOS. Blocked probabilities are exactly zero. At layer 12 the window is empty and all nine KO comparisons match exactly. Other queries can still exchange information, but cannot send it into last after the all-prior cut. Context already in last, self attention, MLPs and normalization remain.

Fresh E5 probes are trained on **condition-specific edited training states**, select C on edited validation states, and evaluate edited held-out noun states at the erase layer and layer 12. They are not frozen baseline probes. Threshold calibration also uses validation only. Default same-layer accuracy is 50%, but calibrated test accuracy reaches **57.59% at layer 4** and **54.91% at layer 7**. Consequently neither “all linear information erased” nor “recovery must be nonlinear” is established.

**E6 — PASS for implementation; PARTIAL for exclusivity.** Original directions are raw-coordinate weights `w = standardized_coefficient / training_scaler.scale_`, with the corresponding exported bias. Source training protocol uses 985 train items, C selection on 204 validation items and noun-held-out tests; the original exports do not carry an independent per-fit build manifest. Raw-score compatibility is verified, not an exact reconstruction of every historical fit. No scaler is applied to online states. Probe patch copies the donor coordinate; the complementary patch preserves the recipient coordinate. The five random seeds match the **probe patch** norm per recipient, not the LEACE norm, and run only with opposite-number donors. Same-number lexical donors are evaluated for probe/complement/full methods.

At layer 7 last, the two directional flip rates for probe patching are **46.88%** (singular donor → plural recipient) and **87.67%** (reverse); same-number pooled flip is **0.15%**. Its descriptive probe/full mean-margin ratio is **86.03% [83.42%, 87.95%]**, not a unique mediated fraction. Orthogonal-complement effects and nonlinear interactions remain nonzero. Random mean ± seed SD is **0.0400 ± 0.0419 logits**.

## Limitations that must accompany the findings

- Default-probe chance is a limited diagnostic. E2b has **162 position-specific** and **24 concatenated** erased cells at 50% default balanced accuracy, but validation-selected thresholds reach **64.29%** in an RC slot. Nonlinear probes also decode information. Raw accuracy in unbalanced role frames is not interchangeable with balanced accuracy.
- Position definitions and supported frame coverage are explicit; E2b is not a claim about arbitrary tokenizations. The smallest supported frame has only six test items.
- E1 originally fits float16-round-tripped caches. Float32 refitting preserves subject behavior, but small activation-precision residuals in the original cache-fitted online run produce unstable probe classifications (subject accuracies 35.71–57.14% in some layers); the unquantized refit gives 50% at all 13 subject layers. Across both single-position compatibility runs the largest mean-margin change is **0.001762 logits**; one near-zero last-layer PP decision changes. Prefer full-precision E2a for joint comparisons.
- Norm matching controls displacement size, not feature selectivity or manifold membership. The last-token follow-up legend “on-distribution” denotes same-number training-activation differences only. In E3, random-window norms are locally matched on their **own trajectory**, not verified against the actual LEACE trajectory. Only seed 0 is used for window controls.
- Full and directional patches may alter correlated features or produce off-distribution states. Same-number controls change lexical identity and are not norm-matched. Donor substitutions establish effects under these interventions, not an exhaustive account of ordinary inference.
- Original last-token windows, standalone knockouts and collateral summaries lack complete saved per-item forward outputs. Their aggregate inventories/code/seed summaries are verifiable; independently rebuilding every metric would require new forwards. Historical E1 hashes for `src/interventions.py` and `tests/test_subject.py` differ from current files; archived results are not a bitwise-current-source rerun claim.
- Embedding subject patches and final-layer last patches reproducing donors are architectural calibration checks. Final-layer subject edits cannot change a distinct last readout. These endpoints are not discoveries of a specific circuit.
- No direct attribution of recovery to a particular attention head/path, exclusive nonlinear mechanism, or globally unused concept is established. BLiMP intervention behavior and additional models are outside the completed scope.

## Figure and reproduction checklist

All **23 PNG figures** were opened for visual inspection; each has a PDF companion. Plotting sources and numeric inputs were checked. Captions must retain the cohort, precision/fit variant, readout and uncertainty definition. The mixed 238-item joint figure is compatibility evidence; the [PP/RC joint figure](non_simple/figures/fig_joint.png) is the primary joint-mechanism figure. The [setup figure](../followups/figures/fig_setup.png) now includes BOS in all-token erasure, labels bidirectional one-position patching, and identifies synthetic probe values as in-sample. The synthetic majority baseline is 54%, not a held-out language-model result.

Representative figures include the setup schematic plus selected panels from [E2a](non_simple/figures/fig_joint.png), [E5](recovery_attention/figures/fig_recovery_attention.png) or [E6](directional_patching/figures/fig_directional_patching.png). Their companion NOTES provide captions. The E5 accuracy panel alone omits KO-only effects; retain the four-cell table or interaction panel when discussing recovery. The E6 figure pools both directions; retain the directional asymmetry in text/caption. Nonlinear-probe seed ranges and calibrated slot maxima are exploratory diagnostics, not confidence bounds or multiplicity-corrected evidence.

The nine documented CLI entry points accept `--help`; full experiment commands were inspected without rerunning model inference. Use the configured environment and pinned model/cache dependencies. Large activation caches are ignored by Git. E6 requires the E4 cache; E5 requires the saved E2a erasers. A fresh machine must recreate these inputs in that order. Audit and lightweight tests:

```bash
.venv/bin/python -m src.validate_evidence
.venv/bin/python -m pytest tests -q -p no:cacheprovider
```

Full rerun commands, each from the repository root and targeting a new directory:

```bash
.venv/bin/python -m src.run_subject --output results/mechanism_subject_rerun
.venv/bin/python -m src.run_joint --non-simple --output results/mechanism_joint_rerun
.venv/bin/python -m src.run_all_tokens --layers 1 4 6 7 9 12 --output results/mechanism_all_tokens_rerun
.venv/bin/python -m src.run_patching --output results/mechanism_patching_rerun
.venv/bin/python -m src.run_recovery_attention --output results/mechanism_recovery_attention_rerun
.venv/bin/python -m src.run_directional_patching --output results/mechanism_directional_rerun
```

Last-token follow-ups: `.venv/bin/python -m src.run_followups TASK --output results/followups_rerun`, with TASK in `error_direction`, `sweep`, `windows`, `attention`, `collateral`; run `sweep` before `collateral`. These runners read the original intervention artifacts; a new output path does not replace their input configuration. Original-input regeneration is described in the repository README. Plot-only commands and full methods are linked from [last-token follow-up notes](../followups/NOTES.md), [E1/E2 notes](NOTES.md), [all-token notes](all_tokens/NOTES.md), [patching notes](patching/NOTES.md), [E5 notes](recovery_attention/NOTES.md) and [E6 notes](directional_patching/NOTES.md).

**Evidence boundary:** position-specific causal effects and donor-coordinate effects are directly measured. Recovery and attention sensitivity are supporting mechanism evidence. A unique subject → intermediate → last circuit, exclusive nonlinear recovery, and a uniquely attributable causal percentage for the probe direction remain hypotheses.
