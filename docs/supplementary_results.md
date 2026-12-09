# Supplementary results

These supporting figures complement the [main report](report.md). Cohorts, coordinates and uncertainty follow its Methods; the panels are not independent replications.

## Figure S1. Original probing and erasure

![Figure S1](../results/report_figures/fig02_decodability_behavior.png)

238 noun-held-out templates. Panels retain original probe accuracy, same-layer post-LEACE decoding and behavior under matched clean references. Shading is noun-cluster uncertainty, not random-seed SD.

## Figure S2. Number-direction geometry

![Figure S2](../results/report_figures/fig06a_direction_geometry.png)

Directions use 985 training items; transfer AUC uses 238 test items. Cosine/AUC describe alignment and readout, not causal effect.

## Figure S3. Head identification

![Figure S3](../results/report_figures/fig06b_head_identification.png)

Training projection gaps select heads on 927 items; descriptive attention uses 416 validation+test PP/RC items. Projection ratios are not behavioral causal shares.

## Figure S4. L7H4 source contributions

![Figure S4](../results/report_figures/fig08_head_sources.png)

224 PP/RC items. Clean source projections and source-knockout losses are distinct measurements; intervals are 95% noun-cluster intervals. Remaining attention renormalizes, and attractor/self overlap in PP.

## Figure S5. Conditioned heads and recovery

![Figure S5](../results/report_figures/fig09_conditioned_heads.png)

224 matched PP/RC items after L7 LEACE. +heads ablates four later candidates; +block prevents last-query reads to earlier keys; +both combines them. Agreement, default accuracy and AUC are distinct descriptive metrics.

## Figure S6. Residual class moments

![Figure S6](../results/report_figures/fig10_residual_moments.png)

224 PP/RC test items. Normalized mean gap, covariance-trace and norm contrasts compare LEACE with/without later attention blocking. These are descriptive sample moments without inferential intervals.

## Figure S7. All-token effects

![Figure S7](../results/mechanism/all_tokens/figures/fig_all_tokens.png)

223 supported PP/RC items; all-token and joint edits share role-frame maps and examples. Random controls match per-item/slot edit norms. Shading represents paired noun-cluster uncertainty.

## Figure S8. Post-erasure position-wise probes

![Figure S8](../results/mechanism/all_tokens/figures/fig_position_erasure.png)

Default and validation-calibrated balanced accuracy are separate. Role-frame maxima across slots are exploratory; default chance accuracy does not establish complete erasure.

## Figure S9. Factorial joint-erasure effects

![Figure S9](../results/mechanism/non_simple/figures/fig_factorial.png)

224 PP/RC items and separate PP/RC strata. Positive interaction means extra joint margin loss; intervals use 10,000 paired noun-cluster draws.

## Figure S10. Magnitude-matched controls

![Figure S10](../results/followups/figures/fig_norm_matched.png)

Original single-position follow-ups use each condition’s own paired baseline. Magnitude matching addresses severity without guaranteeing feature specificity.

## Detailed outputs

Per-item margins, structural and donor-direction strata, confidence endpoints, calibrated probes and control-seed variability are retained in the [results catalogue](../results/README.md). Full recovered-direction methods and subgroup values are in [recovered patching](../results/mechanism/recovered_patching/NOTES.md).
