# H1: number-direction geometry across positions and layers

Code: `src/run_geometry.py` (`static`, `recovery`, `plot`). Tests: `tests/test_geometry.py`.

## Summary

| Question | Answer | Key numbers | Figure |
|---|---|---|---|
| Is the subject's number direction (layers 1–6) the same as the last token's (layers 7–11)? | **Mostly no.** | Cosine mean 0.20, only 0.02 above the per-cell null | `fig_direction_geometry` a–b |
| Can the subject's direction still read number at the late last token? | Partly, by ranking rather than alignment. | Transfer AUC 0.58–0.90 | `fig_direction_geometry` c |
| Where does the last token's direction change? | Between layers 6 and 7; stable afterwards. | Cosine 0.58 (6 vs 7), 0.90 (7 vs 8) | — |
| Do the two positions ever share a direction? | Yes, late (layers 9–11). | 0.2–0.38 above null; AUC ≥ 0.9 | `fig_direction_summary` a |
| After layer-7 LEACE, is the number signal that returns the original direction? | **Yes, at about 1/3 strength.** | Cosine 0.55 → 0.89; signal strength 29–41% of clean | `fig_direction_summary` b |

Contents: [Method](#method) · [Results](#results) · [Interpretation](#interpretation) · [Caveats](#caveats) · [Files](#files)

## Method

- **Directions.** Plural-minus-singular class-mean difference ("meandiff") at each (position, layer), fit on the 985 train items, in raw residual coordinates. The saved logistic probe weights are also compared (`direction=logistic` in `direction_pairs.csv`). Standardization rescales those weights by 1/sd per dimension, so meandiff is the reference geometry.
- **Cosine null.** 200 train-label permutations, shared across all keys. For each cell, the 95th percentile of |cosine| between the permuted-label directions. Activations of the same items at two keys share sentence context, so random-label directions are correlated, and by an amount that differs per pair. Same-layer subject-vs-last null q95 ranges from 0.16 to 0.79. A single pooled null (q95 = 0.82) is therefore misleading and is not used.
- **Transfer.** Test-noun AUC (238 items) of the score `X_B @ w_A`, with the direction from key A and the activations from key B. AUC is threshold-free, so it is unaffected by offsets between layers.
- **Recovery.** The causal run's saved layer-7 last-token LEACE eraser (`results/interventions/erasers/layer07_leace_seed0.npz`) is applied in a forward pass, and last-token activations at layers 7–12 are re-extracted. A clean re-extraction matches the activation cache to within 7.8e-3 (MPS).

## Results

1. **Subject layers 1–6 vs last token 7–11: not the same direction.** In this block the cosine has mean 0.20 (max 0.34). Above the per-cell null, the mean excess is 0.02 (max 0.14). The subject direction still reads the late last token above chance, with AUC 0.58–0.90 rising with last-token layer. This is ranking, not alignment: at late layers the last token's class separation is large, so a direction with a small overlap ranks items well.
2. **The last-token direction is re-formed at layer 6→7.** Within the last token, cosine is 0.41 for layers 5 vs 7, 0.58 for 6 vs 7, 0.90 for 7 vs 8, and 0.23 for 3 vs 8. Within the subject token the direction is stable (cosine 0.64 for layers 1 vs 6).
3. **The two positions converge late.** Subject layers 9–11 vs last-token layers 9–11 have cosine 0.5–0.74, 0.2–0.38 above the null, with transfer AUC ≥ 0.9.
4. **After layer-7 last-token LEACE, number returns in the original direction at about one-third amplitude.**

   | layer | 8 | 9 | 10 | 11 |
   |---|---|---|---|---|
   | cos(recovered, original) | 0.55 | 0.63 | 0.79 | 0.89 |
   | original logistic probe AUC on erased run | 0.84 | 0.90 | 0.95 | 0.94 |
   | class-mean gap, erased / clean | 0.34 | 0.29 | 0.41 | 0.34 |

   Fresh-probe accuracy recovers to 0.91–0.97, but the class separation stays at 29–41% of clean. Decoding is threshold-based and recovers fully; the amplitude does not. This is consistent with the partial behavioral recovery (subject influence 7.2 → 3.3 logits after layer-7 erasure). That comparison is descriptive and was not tested directly.

## Interpretation

Number is carried by a stable direction at the subject token. It arrives at the last token around layers 6–7 in a direction that is largely new, not a copy of the subject's direction. This is consistent with attention heads whose OV maps transform the representation; H2–H4 test this. After erasure, downstream layers rewrite the same late direction, but only weakly.

## Caveats

- At layer 12, meandiff directions are dominated by high-norm dimensions (own-position AUC 0.63 subject, 0.74 last token; logistic probes reach 1.0). Layer-12 meandiff cells are unreliable.
- At the erased layer (7), the train class-mean gap is exactly zero (LEACE guarantee), so cosines there are undefined and are not plotted.
- One erasure seed; seven held-out test lemmas.

## Files

- `direction_pairs.csv`: cosine, transfer AUC and per-cell null for every (position, layer) pair; `direction ∈ {meandiff, logistic}`.
- `meandiff_directions.npz`: meandiff directions `subj`, `last` [13, 768] (input to H2).
- `recovery_layer07.csv`, `recovery_layer07_metadata.json`.
- `figures/fig_direction_geometry.*`: subject × last-token blocks: cosine, excess over null, transfer AUC.
- `figures/fig_direction_summary.*`: (a) same-layer subject vs last token; (b) recovery after layer-7 LEACE.
