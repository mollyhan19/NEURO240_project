# Source-specific L7H4 interventions and LEACE-conditioned head ablation

Code: `src/source_heads.py`, `src/run_source_recovery.py`. Tests: `tests/test_source_heads.py`.

## Scope and common setup

Both analyses use the original controlled PP/RC cohort: 927 training, 192 validation and 224 test items, with disjoint subject-noun lemmas. This is not the 448-recipient synthetic patching cohort. Test baseline accuracy is 99.55%; mean signed verb margin is 3.591 logits. The pinned model is Pythia-160M revision `50f5173d932e8e61f858120bcb800b97af589f46`, evaluated in float32 on MPS with eager attention.

Layer L is the raw output of transformer block L−1, before final LayerNorm. `LxHy` is block x−1, zero-based head y. LEACE at residual layer 7 follows L7H4; an intervention on L7H4 is therefore not a downstream intervention in that condition.

## L7H4 source contribution and knockout

### Methods

The existing H2/H3 saved clean decomposition is reused, without repeating its model extraction. For each source token t, contribution along the fixed train-derived layer-8 last-token number direction u is

`attention[last,t] × (W_O,h value_t) · u`.

These contributions reproduce the head's number projection when summed over a disjoint partition of real tokens. Test-only plural-minus-singular differences are reported separately from train values. The direction is the H1 class-mean direction, not a logistic probe weight. Pointwise source-gap intervals resample the seven test noun lemmas, retaining both numbers (2,000 draws, seed 0).

Source-specific knockouts modify **only head index 4 in block index 6, only the final real prefix query**, setting the specified attention logits to the float32 minimum before softmax. Other heads, queries, causal masking and padding masking are preserved. The remaining source weights renormalize. These are interventions on access to a source, not an additive deletion of its clean contribution.

Sources:

- **Subject:** all subject-noun subtokens.
- **Intermediate:** preposition words in PP, or the relative marker “that” in RC; all their subtokens. This does not mean every word between subject and last.
- **Attractor:** the full attractor-noun token span.
- **Opening determiner:** “The”, the control source.
- **Self:** the final real prefix token.

The full attractor and self overlap in PP, where the last token is the attractor's final subtoken; in RC self is the relative-clause verb. Thus these two knockout conditions are not mutually exclusive source classes. `source_contribution_items.csv` retains the original disjoint partition (attractor excluding self, and self separately); `source_group_items.csv` additionally aggregates the knockout-aligned groups and explicitly allows the PP overlap. Grouped contributions must not be summed as a partition. Multi-token attractors can make full-attractor and self knockouts differ even in PP.

### Results

Test PP/RC results:

| Source | Clean number-projection gap | Knockout accuracy | Knockout margin loss (logits) |
|---|---:|---:|---:|
| Subject | 0.688 | 99.11% | +0.267 [0.210, 0.320] |
| Intermediate | 1.021 | 97.77% | +0.338 [0.290, 0.381] |
| Full attractor | −0.006 | 100.00% | −0.091 [−0.113, −0.066] |
| Opening determiner | 0.001 | 99.55% | −0.035 [−0.045, −0.027] |
| Self | 0.013 | 99.55% | −0.032 [−0.038, −0.027] |

Subject and intermediate sources account for most of the head's **clean projected number gap** (total across the original disjoint partition: 1.805 on test items). Removing access to either source produces measurable margin loss but preserves most agreement decisions. This does not establish that either source is globally dispensable: softmax redistributes attention, the other source remains available, and other heads/layers are intact. The head-output patching experiment tests a different operation and cohort; its much larger effect must not be compared as an additive source decomposition.

Intermediate-source knockout differs by structure: PP accuracy remains 100%, margin loss 0.178; RC accuracy is 95.54%, loss 0.498. Subject knockout causes losses of 0.254 (PP) and 0.280 (RC). The small improvements under attractor/self/control knockout are specific to this head, query and intervention; they do not establish universal harmfulness of those tokens.

## LEACE-conditioned head ablation

### Temporally valid interventions

The primary analysis keeps the existing **layer-7 last-token LEACE** and intervenes on downstream candidates L8H1, L10H3, L12H7 and L12H11, individually and jointly. Five random groups match the joint group's layer counts and exclude its selected heads (seeds 0–4). A supporting analysis uses **layer-6 last-token LEACE followed by L7H4 ablation**, with five same-layer random-head controls. Every selected head is strictly later than the erased block output; the runner asserts this boundary.

For each head set, the full paired factorial includes clean baseline, LEACE only, head ablation only, and LEACE + head ablation. Ablation replaces only the selected last-token pre-W_O chunks with the fixed unconditional clean-training means from H4. The same means are used in the head-only and combined cells, making the intervention map consistent across the comparison. Means are not refitted on test or condition-specific test activations. Their source is the same 927 PP/RC training items; this is not a norm-matched control and could impose atypical activations on erased trajectories.

An additional four-cell comparison blocks last-query attention to **all earlier tokens at every block after layer 7**, across all heads; self remains available. The four cells vary LEACE and the late-head group within this fixed attention-blocked background. It tests candidate-head effects when new cross-token reads are unavailable, without assuming that remaining decodability must be nonlinear.

### Recovery readout and behavioral contrasts

Fresh logistic probes are fit independently in each intervention condition and readout layer. The same edits are applied to train, validation and test. Train data fit the scaler and classifier; validation selects C; test noun lemmas evaluate the result. The runner records default-threshold accuracy, AUC, validation-calibrated threshold accuracy, score ranges and class counts using the established `linear_probe` procedure. Scalers belong only to the new readout probes; no additional scaler is applied to LEACE or head edits.

Readout depths are the erased layer, the next layer and layer 12. A capture hook registered after the eraser records the edited representation. Downstream head ablations are checked not to change the immediate post-erasure representation. A single probe threshold at chance is not evidence that all linear or nonlinear information is absent; calibrated scores can expose residual information.

Behavior uses the same per-item clean baseline. Signed margin is logit(subject-correct verb) minus logit(other-number verb). The factorial interaction is

`(margin_LEACE − margin_LEACE+head) − (margin_clean − margin_head)`.

Positive values mean the tested head edit causes greater margin loss after LEACE. Pointwise descriptive 95% intervals resample the seven paired noun-lemma clusters (2,000 draws, seed 0). They do not identify the mechanism of non-additivity. Random-seed variability is separate from noun uncertainty.

### Recovery results

All entries below are the same 224 original PP/RC test items. Final decoding is a **fresh condition-specific probe at layer 12**, default threshold.

| LEACE condition | Head ablation | Agreement accuracy | Mean margin | Final decoding accuracy |
|---|---|---:|---:|---:|
| Layer 7 | None | 86.16% | 1.542 | 98.21% |
| Layer 7 | Four late heads | 60.71% | 0.378 | 92.86% |
| Layer 7 + all later earlier-token reads blocked | None | 55.36% | 0.299 | 87.95% |
| Layer 7 + all later earlier-token reads blocked | Four late heads | 55.80% | 0.255 | 86.16% |
| Layer 6 | None | 98.21% | 3.434 | 100.00% |
| Layer 6 | L7H4 | 87.05% | 1.367 | 97.32% |

The layer-7 erasure-only comparison reproduces recovery from 50% immediately after erasure to 94.64% at layer 8 and 98.21% at layer 12. These differ from rounded original 238-item results because this is the matched PP/RC cohort. After late-group ablation, default layer-8 accuracy is 87.95%, but AUC is 0.997 and validation-calibrated accuracy is 98.66%; that default-threshold decrease must not be interpreted as eliminating linearly readable information. Final-layer AUC remains 0.984 with calibrated accuracy 92.86%.

The late group causes **1.164 logits** additional margin loss after layer-7 LEACE. However, head ablation alone already removes **1.101 logits** on clean inputs (accuracy 98.21%). The erasure-specific interaction is therefore only **+0.063 [0.026, 0.095] logits**, not the entire 1.164. These heads influence agreement in both contexts; the large combined accuracy drop does not by itself identify a dedicated recovery mechanism.

Individual additional losses after layer-7 LEACE are 0.187 (L8H1), 0.266 (L10H3), 0.454 (L12H7) and 0.238 (L12H11) logits. L8H1 has a positive interaction +0.099 [0.073, 0.124]; the others have small or negative interactions, retained in `recovery_interactions.csv`. Five layer-matched random groups under LEACE retain mean agreement accuracy 86.07% ± 1.39 percentage points and final probe accuracy 98.04% ± 0.40 (seed SD). They are not norm-matched replacements.

When all later last-query reads to earlier tokens are blocked, late-group ablation adds only **0.044 logits** loss. Final default decoding changes 87.95% → 86.16%, while AUC changes **0.942 → 0.946** and validation-calibrated accuracy 84.82% → 86.16%. There is no basis for treating this default-accuracy decrease as evidence that the candidate heads explain the residual decodability. Strong linearly readable signal remains in the tested final representations.

In the temporally valid layer-6 → L7H4 experiment, default decoding at layer 7 changes 100% → 94.64%, and final decoding remains 97.32%. L7H4 ablation adds 2.067 logits loss after erasure, compared with 1.955 without it; interaction **+0.112 [0.084, 0.142]**. L7H4 contributes to behavior after earlier erasure but is not the sole source of downstream decodability.

## Validation

- Saved E2a baseline agreement is reproduced; maximum per-item margin discrepancy is 0.001648 logits.
- Source identity-mask margin discrepancy is at most 0.001404 logits. Targeted attention probabilities are exactly zero; row-normalization error is at most 2.39e−7.
- Non-target heads and non-target query rows match the identity-mask attention tensors exactly in the scope check. Source-knockout batched versus singleton margins differ by at most 0.001343 logits.
- All-prior attention weights to earlier keys are exactly zero in blocks 8–12.
- Clean source decomposition sums reproduce the projected head output within 4.60e−7.
- Downstream head conditions leave the immediate post-erasure activations identical (maximum difference 0). Hook-cleanup margins match the clean baseline exactly.
- All head sets are strictly downstream of their erasure output; training-mean item IDs match the original training cohort. Fresh probe counts remain 927 / 192 / 224 in every condition.
- 40 recovery cells produce 8,960 held-out behavioral rows and 120 depth-specific probe records. Source analysis retains 6 × 224 = 1,344 knockout rows. The lightweight suite passes **52 tests**.

## Figures

![L7H4 source contributions and source-specific behavior](figures/fig_head_sources.png)

*Left: clean attention-weighted value contributions through W_O,h onto the train-derived number direction, summarized as plural-minus-singular gaps on 224 PP/RC test items. Right: matched behavioral margin loss when L7H4's final query cannot attend to each source. Error bars are pointwise 95% noun-cluster bootstrap intervals. Intermediate = preposition words or “that”; full attractor and self overlap in PP and must not be summed as independent roles. Source knockout renormalizes the remaining attention weights; its effect is not a direct removal of the displayed projection.*

![LEACE-conditioned head ablation](figures/fig_conditioned_heads.png)

*Top: agreement accuracy; bottom: default-threshold fresh layer-12 probe accuracy. Left: layer-7 LEACE with individual or grouped downstream heads. Middle: layer-6 LEACE with L7H4, respecting computation order. Right: layer-7 analysis when last-query attention to every earlier token is blocked in blocks 8–12 (self allowed). Gray = specified head condition without LEACE; blue = the same head condition plus LEACE. “None” means no head ablation. Bars are descriptive point estimates; matched margin-loss intervals and threshold/AUC diagnostics are in the tables. Chance for the balanced number probe is 50%; high decoding does not imply restored agreement.*

## Interpretation limits

A large conditioned head-ablation effect establishes sensitivity under the specified replacement, not an exclusive recovery circuit. High fresh-probe accuracy after intervention does not imply restored agreement; a drop in default probe accuracy alone does not quantify information removal. Residual linear signal, local transformations, other heads and redundant features may remain. These experiments do not identify upstream writers onto intermediate tokens, or isolate MLP/LayerNorm contributions.

## Reproduction and outputs

```bash
.venv/bin/python -m src.run_source_recovery --output results/mechanism/source_recovery_rerun
.venv/bin/python -m src.run_source_recovery --plot-only
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_source_heads.py
```

The pinned model must already be cached. The saved H2/H3 decomposition, E2a full-precision erasers and H4 training means are required inputs. A new run requires no probe/eraser refitting beyond the fresh recovery readouts. A completed output is protected by `metadata.json`.

- `source_contribution_items.csv`, `source_contribution_summary.csv`: original disjoint clean source decomposition.
- `source_group_items.csv`, `source_group_summary.csv`: knockout-aligned source groups, with documented PP attractor/self overlap.
- `source_items.csv`, `source_summary.csv`: fresh matched source-knockout behavior.
- `head_sets.csv`: fixed selected/random heads and erasure boundaries.
- `baseline_scores.csv`, `recovery_items.csv`, `recovery_summary.csv`: original-cohort paired behavior.
- `recovery_probes.csv`: condition-specific train/validation/test probe diagnostics at all readout depths.
- `recovery_interactions.csv`: factorial behavioral interactions and paired intervals.
- `metadata.json`: source/model provenance, versions and validation checks.

Large unquantized recovery states stay in the ignored `acts/pythia-160m/source_recovery_float32/` cache; Git-facing outputs contain scores and diagnostics rather than activation matrices.
