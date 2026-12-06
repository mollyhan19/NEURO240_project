# H2 + H3: heads that write subject number into the last token

Code: `src/run_heads.py` (`run`, `plot`). Tests: `tests/test_heads.py`. Direction input: `results/mechanism/geometry/meandiff_directions.npz` (H1).

## Summary

| Question | Answer | Key numbers | Figure |
|---|---|---|---|
| Which heads write subject number into the last token? | **One dominant head, L7H4**, then five smaller ones. | L7H4 gap 1.82 = 74% of the layer-8 signal; 6 heads exceed the family-wise null (0.17) | `fig_heads` a |
| Does that explain the layer 6→7 handoff? | **In this projection.** L7H4 is the dominant attention contribution at layer 7; behavioral causality is tested separately in H4. | Signal 0.65 (layer 6) → 2.32 (layer 7); all layer-7 heads add 1.90, L7H4 alone 1.82 | `layer_gaps.csv` |
| Do the top heads attend to the subject? | L7H4 only partly (0.23); the late heads strongly (0.54–0.72). | See table below | `fig_heads` b |
| Where do the top heads read number from? | L7H4: from the subject **and from intermediate preposition words or the relative marker** (preposition / "that"). Late heads: predominantly from the subject. | L7H4: subject 0.69, pooled intermediate tokens 1.03 | `fig_heads` c |
| Is the ranking stable? | Yes. | Spearman 0.85, train vs held-out nouns | — |

Contents: [Method](#method) · [Results](#results) · [Relation to causal validation](#relation-to-causal-validation) · [Interpretation](#interpretation) · [Caveats](#caveats) · [Files](#files)

## Method

- **Cohort.** PP and RC templates only; in simple sentences the last token is the subject. Ranking uses held-out nouns (val + test, n = 416); train nouns (n = 927) check stability.
- **Head contribution.** Pythia blocks are parallel-residual (layer L = layer L−1 + attn_L + mlp_L). Head h of block L therefore adds `W_O[:, h] z_h` directly to residual layer L. Names: `LxHh` = head h writing into residual layer x (block index + 1), matching the activation cache. Per-head contributions sum to the attention output to within 3.8e-6. Hooked residuals match the cache to within 7.9e-3 (MPS).
- **Number direction.** Last-token class-mean difference from H1 (train nouns), unit-normalized.
  - `ref`: the shared layer-8 direction. H1 found it forms at 6→7 and is stable through 11 (cosine 0.90 with layer 7). This direction is used for ranking.
  - `dest`: the direction at the head's own layer.
- **Score.** `gap` = mean projection for plural subjects minus singular subjects. `frac_ref` = gap / the residual's gap along the same direction at layer 8. Null: 95th percentile, over 1,000 label permutations, of the **largest** |gap| across all 144 heads (family-wise).
- **Source decomposition (H3).** For source token t, `A[last, t] · (W_O,h v_t) · u_ref`. Summed within each word role (BOS, first "the", subject, preposition(s), "that", attractor "the", attractor, last token itself), it reproduces the head's projection exactly (error < 4e-6). It shows where the number comes from, which attention weight alone does not.

## Results

Top heads, held-out nouns (sorted by |gap|; `*` = exceeds family-wise null):

| head | gap (ref) | % of layer-8 signal | attention → subject | read from subject | read from intermediate prepositions / "that" | read from attractor + its "the" |
|---|---|---|---|---|---|---|
| L7H4* | 1.82 | 74% | 0.23 | 0.69 | 1.03 | 0.09 |
| L12H7* | 0.48 | 19% | 0.72 | 0.47 | 0.00 | 0.00 |
| L10H3* | 0.39 | 16% | 0.54 | 0.29 | 0.04 | 0.05 |
| L12H11* | 0.31 | 12% | 0.69 | 0.28 | 0.00 | −0.01 |
| L5H2* | 0.22 | 9% | 0.01 | 0.00 | 0.16 | 0.05 |
| L8H1* | 0.22 | 9% | 0.26 | 0.07 | 0.12 | 0.02 |
| L6H1 | 0.17 | 7% | 0.10 | 0.06 | 0.09 | 0.02 |
| L6H8 | 0.14 | 6% | 0.15 | 0.16 | 0.03 | −0.06 |
| L4H8 | 0.13 | 5% | 0.13 | 0.07 | 0.06 | 0.00 |

- **L7H4 by structure.** PP: subject 0.69, prepositions 1.10. RC: subject 0.69, "that" 0.96. Both constructions have number-related projections from intermediate source values; the PP category pools its preposition words.
- **L7H4 attention profile.** BOS 0.15, subject 0.23, preposition(s) 0.26, "that" 0.15, attractor "the" 0.10, attractor 0.05.
- **Layer totals (ref direction).** Last-token signal by layer: 0.06 (3), 0.28 (4), 0.48 (5), 0.65 (6), **2.32 (7)**, 2.45 (8), 3.05 (9), 4.90 (12). The MLPs add little at layer 7.
- **Earlier writing (layers 4–6) is smaller and partly in the earlier direction.** For example, L4H8 writes 50% of its own layer's signal (`frac_dest`) but only 5% in the late direction. This matches H1: the early last-token direction differs from the late one.

## Relation to causal validation

The exploratory ordering in `head_scores.csv` uses validation + test projections and is descriptive. The completed [H4 causal validation](../head_validation/NOTES.md) fixes its candidates using **training-only** absolute projection gaps, before evaluating test behavior. The top six training-selected heads are L7H4, L12H7, L10H3, L12H11, L5H2 and L8H1. H4 compares individual and cumulative top-k opposite-number patching and mean ablation with same-number donors and layer/count-matched random heads.

The [source-specific and conditioned analyses](../source_recovery/NOTES.md) separately test L7H4 input sources and the late head group. L7H4 precedes layer-7 erasure; its conditioned experiment therefore erases at layer 6. Heads in blocks 8–12 are tested after layer-7 erasure.

## Interpretation

Along the shared reference direction, L7H4 is the dominant layer-7 attention contributor. Its clean projected number gap includes 0.69 from the subject and 1.03 from pooled intermediate preposition / "that" sources. These are projection components, not independent behavioral shares. This identifies number-related input from pooled intermediate-token values before the layer-7 attention output. It does not identify a particular first-word writer. A route through intermediate positions is consistent with the interim all-token result that layer-6 erasure at all prefix tokens removes far more of the margin than joint subject + last-token erasure (85% vs 43%).

Later heads (L10H3, L12H7, L12H11) have clean number projections predominantly from the subject. They are candidate contributors through direct subject attention after the handoff. The [conditioned head experiment](../source_recovery/NOTES.md) shows behavioral effects while substantial recovered decodability persists.

These are direct-path projections, so they show what each head writes, not what the model uses. The completed [H4 interventions](../head_validation/NOTES.md) test behavior with train-only head selection.

## Caveats

- Projections onto one direction ignore anything a head writes outside it. The direction is a train-noun class-mean difference.
- Attention weights and source decomposition use clean runs only; nothing here tests the erased runs.
- Which upstream heads write number-related information onto individual intermediate positions is not identified; a unique two-step route has not been established.
- One model, one dataset; held-out nouns: val + test lemmas.

## Files

- `head_scores.csv`: one row per head: `gap_ref`, `gap_ref_train`, `frac_ref`, `gap_dest`, `frac_dest`, `attn_<role>`, `gap_from_<role>`, `attn_subject_pp/rc`, `rank`, `exceeds_null`.
- `layer_gaps.csv`: residual and total-attention gap by layer.
- `head_items.npz`: per-item projections (`proj_ref`, `proj_dest`), attention and source decomposition by role, residual projections.
- `heads_metadata.json`: sanity checks, null threshold, rank stability.
- `figures/fig_heads.*`: (a) number written per head; (b) attention to subject; (c) source decomposition of the heads above the null.

## Presentation clarification

The source category `prep` pools all PP preposition words, not only the first word after the subject. The `fig_heads` source legend now uses pooled intermediate prepositions / “that”; it was corrected from saved results only. Ranking in that figure is exploratory (validation + test); H4 independently uses its saved training scores. The approximately 74% value is a projection ratio, not a causal share of behavior.
