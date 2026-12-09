# H1: number-direction geometry across positions and layers

Code: `src/run_geometry.py` (`static`, `recovery`, `plot`). Tests: `tests/test_geometry.py`.

## Summary

| Question | Answer | Key numbers | Figure |
|---|---|---|---|
| Is the subject's number direction (layers 1–6) the same as the last token's (layers 7–11)? | **Mostly no.** | Cosine mean 0.20, only 0.02 above the per-cell null | `fig_direction_geometry` a–b |
| Can the subject's direction still read number at the late last token? | Partly, by ranking rather than alignment. | Transfer AUC 0.58–0.90 | `fig_direction_geometry` c |
| Where does the last token's direction change? | Between layers 6 and 7; stable afterwards. | Cosine 0.58 (6 vs 7), 0.90 (7 vs 8) | — |
| Do the two positions become more aligned? | Greater alignment late (layers 9–11). | 0.2–0.38 above null; transfer AUC 0.818–0.955 | `fig_direction_summary` a |
| After layer-7 LEACE, is the number signal that returns the original direction? | **Increasing class-mean alignment, with reduced norm.** | Class-mean cosine 0.55 → 0.89; class-mean-difference norm 29–41% of clean (layers 8–11). Logistic cosine is 0.28–0.51. | `fig_direction_summary` b |

Contents: [Method](#method) · [Results](#results) · [Interpretation](#interpretation) · [Caveats](#caveats) · [Files](#files)

## Method

- **Directions.** Plural-minus-singular class-mean difference ("meandiff") at each (position, layer), fit on the 985 train items, in raw residual coordinates. The saved logistic probe weights are also compared (`direction=logistic` in `direction_pairs.csv`). Standardization rescales those weights by 1/sd per dimension, so meandiff is the reference geometry.
- **Cosine null.** 200 train-label permutations, shared across all keys. For each cell, the 95th percentile of |cosine| between the permuted-label directions. Activations of the same items at two keys share sentence context, so random-label directions are correlated, and by an amount that differs per pair. Same-layer subject-vs-last null q95 ranges from 0.16 to 0.79. A single pooled null (q95 = 0.82) is therefore misleading and is not used.
- **Transfer.** Test-noun AUC (238 items) of the score `X_B @ w_A`, with the direction from key A and the activations from key B. AUC is threshold-free, so it is unaffected by offsets between layers.
- **Recovery.** The causal run's saved layer-7 last-token LEACE eraser (`results/interventions/erasers/layer07_leace_seed0.npz`) is applied in a forward pass, and last-token activations at layers 7–12 are re-extracted. A clean re-extraction matches the activation cache to within 7.8e-3 (MPS).

## Results

1. **Subject layers 1–6 vs last token 7–11: not the same direction.** In this block the cosine has mean 0.20 (max 0.34). Above the per-cell null, the mean excess is 0.02 (max 0.14). The subject direction still reads the late last token above chance, with AUC 0.58–0.90 rising with last-token layer. This is ranking, not alignment: at late layers the last token's class separation is large, so a direction with a small overlap ranks items well.
2. **The last-token direction is re-formed at layer 6→7.** Within the last token, cosine is 0.41 for layers 5 vs 7, 0.58 for 6 vs 7, 0.90 for 7 vs 8, and 0.23 for 3 vs 8. Within the subject token the direction is stable (cosine 0.64 for layers 1 vs 6).
3. **The two positions converge late.** Subject layers 9–11 vs last-token layers 9–11 have cosine 0.5–0.74, 0.2–0.38 above the null, with transfer AUC 0.818–0.955; not every cell exceeds 0.9.
4. **After layer-7 last-token LEACE, the recovered class-mean difference increasingly aligns with the clean direction, at 29–41% of its norm (layers 8–11).**

   | layer | 8 | 9 | 10 | 11 |
   |---|---|---|---|---|
   | cos(recovered, original) | 0.55 | 0.63 | 0.79 | 0.89 |
   | original logistic probe AUC on erased run | 0.84 | 0.90 | 0.95 | 0.94 |
   | class-mean-difference norm, erased / clean | 0.34 | 0.29 | 0.41 | 0.34 |

   Fresh-probe accuracy at layers 8–11 is 0.91–0.97, while the class-mean-difference norm stays at 29–41% of clean. Strong decoding reappears; the norm does not fully recover. The 0.55–0.89 cosines describe class-mean directions; recovered logistic weights instead have cosine 0.28–0.51 with their clean logistic weights. This is consistent with the partial behavioral recovery (subject influence 7.2 → 3.3 logits after layer-7 erasure). That comparison is descriptive and was not tested directly.

## Interpretation

Number is carried by a stable direction at the subject token. It arrives at the last token around layers 6–7 in a direction that is largely new, not a copy of the subject's direction. This is consistent with attention heads whose OV maps transform the representation; H2–H4 test this. After erasure, downstream class-mean directions become increasingly aligned with clean directions, with a reduced norm. This does not establish identical logistic readouts or a unique rewriting mechanism.

## Caveats

- At layer 12, meandiff directions are dominated by high-norm dimensions (own-position AUC 0.63 subject, 0.74 last token; logistic probes reach 1.0). Layer-12 meandiff cells are unreliable.
- At the erased layer (7), the measured class-mean-difference norm is numerically small (ratio 0.000132 to clean), rather than exactly zero. Its cosine is unstable and excluded from the recovery plot. This analysis reuses the original cache-fitted eraser, not the later E2a unquantized-training fit.
- One erasure seed; seven held-out test lemmas.

## Files

- `direction_pairs.csv`: cosine, transfer AUC and per-cell null for every (position, layer) pair; `direction ∈ {meandiff, logistic}`.
- `meandiff_directions.npz`: meandiff directions `subj`, `last` [13, 768] (input to H2).
- `recovery_layer07.csv`, `recovery_layer07_metadata.json`.
- `figures/fig_direction_geometry.*`: subject × last-token blocks: cosine, excess over null, transfer AUC.
- `figures/fig_direction_summary.*`: (a) same-layer subject vs last token; (b) recovery after layer-7 LEACE.

## Consolidation qualification

The Phase 1 audit verifies the saved cosine table against the saved directions. Reconstructing directions and transfer AUCs from the current local activation caches has small numerical discrepancies (maximum transfer-AUC difference 0.00120). The original execution cache manifest is not recorded, so the cause cannot be established from metadata alone. Saved results remain unchanged; exact cache replay is PARTIAL. See the [consolidation audit](../phase1_audit/NOTES.md).

## Historical-cache sensitivity

The [H1 provenance audit](../phase1_audit/h1_provenance/NOTES.md) inventories current caches and historical source identities, locates all 17 strict replay failures, and recomputes the static geometry and permutation null. Its headline block cosine is 0.195486 versus the saved 0.195487; the main static interpretation is stable. Complete historical recovery replay remains unavailable because erased states and recovered weights were not exported.

## Current provenance qualification

The original-cache replay reproduces 26/26 training class-mean directions and 1,352/1,352 transfer AUCs exactly; cosine differences are at floating-point precision. The alternative local cache retains 16 vector failures plus one aggregate AUC failure. Fixed saved directions give 90 AUC mismatches; refitting mean directions gives 102. Cache files differ, but their exact numerical extraction cause is not established. Historical recovery states/weights and a fully specified H1 environment remain unavailable. New R4 uses a different full-precision PP/RC setup and is not an exact replay. See [provenance](../phase1_audit/h1_provenance/NOTES.md) and [R4](../recovered_patching/NOTES.md).
