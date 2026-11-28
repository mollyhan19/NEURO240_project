# Track A notes: last-token follow-ups

Code: `src/run_followups.py`. Inputs: the completed causal run in `results/interventions/` (238 test items, 7 held-out subject nouns).

## B1. Error direction (no model run)

Run: `python -m src.run_followups error_direction`

Outputs: `error_direction_effects.csv`, `error_direction_cells.csv`, `figures/fig_error_direction.{png,pdf}`.

Method: plural preference = logit(plural verb) − logit(singular verb), per item. On attractor items (pp + rc; balanced 2 × 2 of subject × attractor number), regress it on ±1 codes for subject and attractor number. *Subject* and *attractor* effects are plural-minus-singular differences in logits; *bias* is the mean preference (positive = plural verb). Random seeds averaged within item. 95% intervals resample the 7 test nouns (descriptive).

Findings:
- Without erasure, the verb preference is driven by subject number (7.2 logits), with a small attractor effect (1.0) and a slight plural bias (0.2).
- LEACE and probe-direction ablation remove the **subject** effect in step with the behavioral effect: unchanged through layer 6, ~3.3 at layer 7, ~0.3 (LEACE) / 0.7 (probe direction) at layer 12.
- LEACE leaves the **attractor** effect at its baseline (~1.0 at every layer). Errors after erasure are therefore not the model switching to agree with the attractor; removing the subject signal exposes the attractor influence that was always there, plus a plural bias that grows to ~0.5–0.8 logits at layers 7–10.
- This refines the midterm statement that errors "agree with the attractor": accuracy on mismatched-attractor items falls below chance because the attractor effect is now the largest remaining term, not because it grew.
- Probe-direction ablation also shrinks the attractor effect at layers 7, 8, 10 and 12 (to ~0.3), so the fitted probe direction partly carries attractor number too; LEACE does not.
- Random directions change nothing (all three effects at baseline).
- Simple sentences (no attractor, n = 14) keep much of their subject preference at layer 12 under LEACE (accuracy 86% plural / 100% singular). Small n; worth checking against E1/E2.

Figure caption: *Effect of subject number, attractor number and bias on the model's plural-verb preference after erasure at each layer of the last token. Dotted lines show the unedited model.*

## B5, B3, B4. Layer 0, norm-matched controls, downstream recovery

Run: `python -m src.run_followups sweep` (~80 s on MPS; redraw only: `plot_sweep`)

Outputs: `sweep_item_scores.csv`, `sweep_summary.csv`, `downstream_reprobe_all.csv`, `sweep_metadata.json`, `erasers/` (layer 0 only), `figures/fig_norm_matched.*`, `figures/fig_recovery_heatmap.*`.

Setup: same pinned model snapshot, test items, saved erasers (layers 1–12) and effect metric as the causal run. Fresh baseline matches the saved one within 0.0018 logits (MPS noise; mean margin 3.67).

### B5. Layer 0 (embeddings)
- No condition changes behavior: LEACE effect 0.2%, accuracy 99.58%. The LEACE edit is tiny (mean L2 0.04), because the embedding of the last word carries little subject-number information (original probe 60%).

### B3. Norm-matched random controls
- Two controls, 5 seeds each: (i) the existing random directions, (ii) on-distribution directions (difference of two train activations with the same subject number). Each item is moved along the direction by exactly the L2 norm of its own LEACE edit. Like LEACE for a binary label, these are rank-one edits, so rank and size are matched.
- Effect stays below 1% at every layer (largest: 0.7%), versus 51% (layer 7) to 93% (layer 12) for LEACE; accuracy stays ≥ 99.2%.
- **Edit size does not explain the late-layer effects.** This closes the main caveat from the midterm report for these two families of directions.

### B4. Downstream recovery after erasure at every layer
- LEACE always gives 50% at the erased layer, but a fresh probe one layer later is well above chance at every erasure layer.
- Erasure at layers 0–6: decodability at later layers is essentially the same as without erasure (e.g. ≥ 99% from layer 7 on). The edit leaves no trace downstream — consistent with no behavioral effect.
- Erasure at layers 7–11: recovery is partial at first (82–95% one layer later) and reaches 93–99% by layer 12. **Yet behavior does not recover** (51–79% of the margin removed). From layer 7 on, number becomes decodable again downstream without being used for the verb.
- Probe-direction and random edits leave decodability near the unedited curve throughout.
- This diagnostic does not say where recovered number comes from (earlier, unedited tokens vs. nonlinear residue at the last token); Track B's multi-token erasure (E2) tests that.

Figure captions:
- `fig_norm_matched`: *(a) Fraction of the correct-minus-incorrect logit margin removed by each edit at each layer of the last token; bands are 95% intervals over held-out nouns. (b) Mean L2 size of each edit; norm-matched controls equal LEACE by construction.*
- `fig_recovery_heatmap`: *Test accuracy of a fresh linear probe for subject number at each layer (x) after erasing at one layer (y) of the last token.*

## E3. Erasure over a window of layers

Run: `python -m src.run_followups windows` (~130 s; redraw only: `plot_windows`)

Outputs: `window_effects.csv`, `window_recovery.csv`, `window_metadata.json`, `figures/fig_windows.*`.

Design change from the plan: "layer L and every later layer" always includes layer 12, whose erasure alone removes 93% of the margin, so every condition would look the same. Instead, all 78 windows [start, end] with 1 ≤ start ≤ end ≤ 12 are measured. LEACE is applied at the last token at every layer of the window. The eraser for layer k is **refitted on train activations that already carry the edits at start..k−1**, so number is linearly erased at every layer of the window (checked: fresh probe exactly 50% after each eraser). Single-layer windows reproduce the causal run within 0.001. Control: a LEACE-norm-matched random edit (seed 0) at every layer of the same window.

Findings:
- **The effect is set by the last erased layer; erasing earlier layers adds nothing.** Each column of the effect heatmap is nearly constant (e.g. end = 9: 60–61% for every start). Erasing all of layers 1–6 removes 5% of the margin (accuracy 98%), the same as layer 6 alone.
- **Number re-appears at the last token even when every earlier layer has been erased there.** Before its own eraser, a fresh probe reads number at 99% at layer 7 for every start, and at 78–95% at layers 8–12.
- Since the last-token representation is linearly number-free at every earlier layer, the re-appearing number must come from other tokens via attention, or be rebuilt from nonlinear residue at the last token. The jump to 99% at layer 7 fits the hypothesis that number is moved from the subject around layer 7. Track B's multi-token erasure (E2) and patching (E4) distinguish the two.
- Earlier erasure slightly *weakens* later erasure: windows ending at 11 or 12 with an early start remove 69–70% / 86% of the margin, versus 79% / 93% for that layer alone. Behavior is never fully removed: accuracy stays at 58–67% for every window ending at layer 12 (65% with number linearly erased at all 12 layers), likely through the final LayerNorm (nonlinear) and the nonlinear residue noted in the midterm.
- Norm-matched random windows: effect ≤ 2% for every window.

Figure caption: *(a) Fraction of the logit margin removed when erasing number at the last token at every layer from start to end, compared with erasing only the end layer. (b) Effect for every window. (c) Fresh-probe accuracy for number at each layer just before its own eraser, given erasure at all earlier layers of the window.*

## E5. Attention from the last token, and attention knockouts

Run: `python -m src.run_followups attention` (~1 min; redraw only: `plot_attention`)

Outputs: `attention_weights.csv` (mean weight per layer × head × condition × target), `attention_knockout.csv`, `attention_metadata.json`, `figures/fig_attention.*`.

Setup: eager attention with our own additive mask (causal + padding − blocked pairs); reproduces the saved baseline within 0.0014 logits. "Layer L" = attention inside the block that writes layer L (same convention as the activations). Knockouts cut all heads. Only queries strictly after the key span are cut, so simple items ("The dog", subject = last token) are never affected by subject knockouts. Control key: the determiner "The" (position 1). Token positions: in pp items the **last token is the attractor noun** ("…next to the *cabinets*"); in rc items it is the embedded verb, which agrees with the attractor.

Findings:
- **Number leaves the subject in layers 4–7.** Blocking every later token from attending to the subject from layer L on:
  - L = 1–3: agreement accuracy falls to chance (53–56%; pp/rc items at 48–55%).
  - L = 4: 76%; L = 5–6: 82–83%; L = 7: 97%; L ≥ 8: 99.6% (baseline).
  - Once the blocks writing layers 4–7 have read the subject, it is no longer needed. This matches the jump in LEACE's behavioral effect at layer 7.
- Control: blocking "The" the same way keeps accuracy at 93–99.6%. It shrinks margins at early layers on every item, including simple ones (65% of the margin at L = 1), so it is general disruption, not agreement-specific; **accuracy, not margin, is the right comparison for this control.**
- **The direct last → subject route is not necessary.** Cutting it at any single layer leaves accuracy at ≥ 98.7% (largest margin effects: 7% at layer 7, 14% at layer 12); cutting it at all 12 layers at once removes 26% of the margin but keeps 98.3% accuracy. Number therefore reaches the last token mostly through intermediate tokens (subject → later tokens → last), not only by direct attention to the subject.
- Attention weights: from the last token, attention to the subject is weak through layer 9 (strongest head ≤ 0.42) and strong in late heads (0.86–0.92 at layer 12) — after the subject has stopped being necessary. In rc items, some heads attend strongly to the attractor at layers 2, 4, 6 and 8 (0.66–0.92).
- Connection to E3: number re-appears at the last token at layer 7 even after erasure at every earlier layer; E5 shows it is copied out of the subject by then, consistent with recovery through attention from other (unedited) tokens. Track B's multi-token erasure (E2) is the direct test.

Figure caption: *(a) Mean attention from the last token to the subject, by layer and head. (b) Strongest head's attention to subject and attractor (rc: last token is the embedded verb; pp: last token is the attractor itself). (c) Agreement accuracy when attention to the subject is cut from the last token at one layer, or from every later token at layers L–12, with the determiner "The" as control.*

## B2. Collateral damage

Run: `python -m src.run_followups collateral` (~1 min; needs the layer-0 erasers from `sweep`; redraw only: `plot_collateral`)

Outputs: `collateral.csv` (seed-averaged), `collateral_seeds.csv`, `collateral_metadata.json`, `figures/fig_collateral.*`.

Method: full next-token distribution at the last token, 238 test items, for every edit and layer (same erasers and B3 controls). Measures: KL(unedited ‖ edited) over the whole vocabulary; the same KL after removing the six agreement verbs (is/are, was/were, has/have) and renormalizing; change in total verb probability; change in log-probability of the correct and wrong verb; whether the top non-verb token is unchanged. Baseline matches the saved one within 0.002 logits.

Findings:
- **Erasure swaps verb number rather than suppressing verbs.** At layers 7–11, LEACE raises the wrong verb's log-probability by 1.6–2.2 and lowers the correct one's by 0.3–0.75; total verb probability changes by ≤ 4 percentage points (−9 at layer 12). The model still expects a verb, it just no longer knows which number.
- **Damage outside the agreement verbs is small** in absolute terms: KL 0.02–0.04 nats at layers 7–11 and 0.075 at layer 12. The top non-verb prediction is unchanged for 92–95% of items, no worse than the norm-matched random edits (85–95%).
- It is, however, 2–5× larger than for norm-matched random edits at layers 7–10 (0.004–0.015 nats). Part of this may still be number-related: the non-verb distribution includes other number-sensitive continuations (e.g. *do/does*, *seem/seems*), which the six-verb exclusion does not remove.
- Layers 0–6: every edit changes the distribution by ≤ 0.003 nats — consistent with no behavioral effect.
- Probe-direction ablation has slightly less collateral than LEACE at most layers, with the same verb-swap pattern.

Figure caption: *(a) KL divergence between the unedited and edited next-token distributions at the last token. (b) The same after removing the six agreement verbs. (c) Change in log-probability of the correct (solid) and wrong (dashed) verb.*

## F1–F3. Setup figure (TA presentation feedback)

Run: `python -m src.setup_figure` → `figures/fig_setup.{png,pdf}`. Code: `src/setup_figure.py`.

- (a) F1: four real dataset items (ids 0, 17, 8, 15): simple singular/plural, prepositional phrase and relative clause with a mismatched attractor.
- (b) F3: Pythia tokens of item 8 (*The dog next to the rivers → is / \*are*), marking where each experiment reads, erases, patches or cuts attention. Shows that the last token is the attractor in pp items. Track B rows are grey; update the figure if Track B's design changes.
- (c) F2: 2-D synthetic illustration with the project's own `fit_direction_ablation` / `fit_leace`. Removing the probe direction leaves the class means apart (fresh probe 66%); LEACE makes them coincide (54%, in-sample fit on 300 points; chance is 50%).

Figure caption: *(a) Example agreement items: the verb's number follows the subject (bold), not the attractor (italic). (b) Token positions for one item: where linear probes read subject number, and where each experiment edits activations or cuts attention. In prepositional-phrase items the last token is the attractor noun. (c) Two-dimensional illustration of the erasure methods: probe-direction ablation removes one direction but leaves the class means apart, so number remains decodable; LEACE removes all linear information, making the class means coincide.*
