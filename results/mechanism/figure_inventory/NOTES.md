# F3: figure inventory for the interim report

This inventory maps reported numerical findings to supporting figures.

This inventory covers the interim-report findings. The [Phase 1 consolidation inventory](../phase1_audit/NOTES.md) additionally covers F1, F2, H4 and the source/recovery analyses.

Code for new figures: `src/fig_inventory.py` (saved results only). All paths below are under `results/`.

## Summary

| | Count |
|---|---|
| Numbers in the interim report text | 21 |
| Shown in the original figure set | 17 |
| Supporting figures | 2 (#10 `fig_recovery_decoding`, #21 `fig_directional_asymmetry`) |
| Covered by the F2 extension | 1 (#6) |
| Left as text (baseline value) | 1 (#7) |

Contents: [Inventory](#inventory) · [Supporting figures](#supporting-figures) · [Figure conventions](#figure-conventions) · [Duplicates](#duplicates)

## Inventory

Status: ✅ figure available · 🆕 supporting figure · ➡️ covered by F2 · 📝 textual reference.

| # | Interim number | Figure | Status |
|---|---|---|---|
| 1 | Baseline agreement accuracy 99.6% (238 test items) | `interventions/figures/fig_causal.png` b (dashed line) | ✅ |
| 2 | Last-token LEACE: decoding at chance at every layer, behavior barely affected at layers 1–6, 51–93% of margin removed at 7–12 | `interventions/figures/fig_decodability_causal.png`; `figures/fig_main.png` c–d | ✅ |
| 3 | After layer-7 last-token erasure, fresh-probe accuracy 50% → 95% (layer 8) → 99% (layer 12) | `followups/figures/fig_recovery_heatmap.png` (LEACE, row 7); `mechanism/geometry/figures/fig_direction_summary.png` b | ✅ |
| 4 | Repeated erasure at layers 1–6: 98% accuracy, ~99% decoding before the layer-7 eraser | `followups/figures/fig_windows.png` a (margin effect 5%), c (decoding) | ✅ / 📝 accuracy (97.9%) in text |
| 5 | Blocking all later tokens → subject hurts from layers 1–6 onward, not from 7 onward | `followups/figures/fig_attention_knockout.png` (interim Fig. 2) | ✅ |
| 6 | Blocking last → subject at all layers: 98% accuracy, 26% margin loss | `mechanism/attention_extension/figures/fig_attention_extension.png` (all cohort, L = 1; accuracy and paired margin loss) | ✅ F2 complete |
| 7 | Knockout alone 99.55% (224 PP/RC) | baseline of `mechanism/recovery_attention/figures/fig_recovery_attention.png` | 📝 |
| 8 | Layer-7 LEACE 86.16% → 69.20% with last → subject knockout | `fig_recovery_attention.png` top-left at layer 7 (none vs subject) | ✅ |
| 9 | Additional margin loss 0.124 logits [0.084, 0.161] | `fig_recovery_attention.png` bottom-left at layer 7 (subject) | ✅ |
| 10 | All later last-token attention blocked: 87.95% final-layer decoding | `mechanism/figure_inventory/figures/fig_recovery_decoding.png` a, layer 7 | 🆕 |
| 11 | Subject vs last erasure accuracy: layer 1 76.47% vs 99.58%; layer 7 97.48% vs 89.08% | `mechanism/figures/fig_subject.png` a | ✅ |
| 12 | Subject influence 7.2 → 3.3 (layer-7 erasure) → 0.3 (layer 12); attractor ~1 logit | `followups/figures/fig_error_direction.png` (LEACE panel) | ✅ |
| 13 | Layer-7 joint erasure 74.55% vs 98.66% (subject) and 86.16% (last) | `mechanism/non_simple/figures/fig_joint.png` a (matched PP/RC cohort) | ✅ |
| 14 | Modest non-additivity | `mechanism/non_simple/figures/fig_factorial.png` | ✅ |
| 15 | Layer-6 erasure, all prefix tokens 85.16% vs joint 43.44% margin removed (223 items) | `mechanism/all_tokens/figures/fig_all_tokens.png` bottom-left, layer 6 | ✅ |
| 16 | After layer-7 joint erasure, final-layer probe accuracy 88.39% | `mechanism/non_simple/figures/fig_joint_recovery.png` (subj+last, row 7, column 12) | ✅ |
| 17 | Calibrated linear and nonlinear probes reveal residual information | `mechanism/all_tokens/figures/fig_position_erasure.png` (calibrated linear); nonlinear: table only (`all_tokens/nonlinear_probes.csv`) | ✅ / 📝 nonlinear results remain a saved supporting table; R1 is the separate mean/variance/norm diagnostic |
| 18 | Patching crossover: subject flips 49.44% → 9.48%, last 1.13% → 81.94% (layers 6 → 7) | `mechanism/patching/figures/fig_patching.png` | ✅ |
| 19 | Both structures show the crossover | `mechanism/patching/figures/fig_patching_conditions.png` | ✅ |
| 20 | Layer-7 last-token margin loss: full 4.760, probe 4.095, complement 0.572, random 0.040 | `mechanism/directional_patching/figures/fig_directional_patching.png` (interim Fig. 3) | ✅ |
| 21 | Probe-patch flip asymmetry: 46.88% (singular → plural) vs 87.67% (plural → singular) | `mechanism/figure_inventory/figures/fig_directional_asymmetry.png` b | 🆕 |
| — | Norm-matched controls remove < 1% of the margin; same-number patches rarely flip | `followups/figures/fig_norm_matched.png`; `fig_patching.png` (dashed) | ✅ |

## Supporting figures

- **`fig_recovery_decoding`.** Layer-12 decoding after erasure under each attention knockout (E5 data). Blocking all earlier tokens after layer-7 last-token LEACE still leaves 88% decoding. Blocking only the subject leaves 93%. Recovered decodability persists under the tested later cross-token attention block. H1 separately shows increasing alignment of recovered class-mean directions with reduced norm; this does not identify a unique recovery mechanism.
- **`fig_directional_asymmetry`.** Directional patching split by donor direction (E6 data). At the last token, plural → singular patches flip more than singular → plural, for both the full state (95% vs 69% at layer 7) and the probe component (88% vs 47%).

## Figure conventions

| Figure | Reading guidance |
|---|---|
| `fig_recovery_attention.png` | Legend identifies the knockout targets; the lower panel reports the factorial interaction defined in its caption. |
| `fig_position_erasure.png` | Role frames identify sentence structure and test sample size. |
| `fig_attention_extension.png` | Primary attention figure with matched query/layer scopes; prefer it to the original standalone knockout figure. |

## Duplicates

- `mechanism/figures/fig_joint.png` (all 238 items, including simple sentences) and `mechanism/non_simple/figures/fig_joint.png` (matched PP/RC cohort). **Use the non_simple version** in slides and the report. The interim numbers come from it, and `VALIDATION.md` names it the primary joint figure. In simple sentences the subject is the last token, so "subject + last" erasure is not a two-position edit there. The all-items version is kept only as a compatibility check. The same applies to `fig_joint_recovery.png`.
- `followups/figures/fig_attention.png` c duplicates `fig_attention_knockout.png`.
- `figures/fig_main.png` c–d overlap with `interventions/figures/fig_decodability_causal.png` and `fig_causal.png`.
