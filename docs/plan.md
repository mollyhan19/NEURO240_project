# Experimental design

The project tests whether grammatical number that is linearly decodable from Pythia-160M is causally relevant to subject–verb agreement. The experimental sequence separates representation readout, erasure, recovery, attention access and donor-based activation replacement.

## Common setup

- Model/checkpoint: `EleutherAI/pythia-160m`, revision `50f5173d932e8e61f858120bcb800b97af589f46` for intervention experiments.
- Concept: subject grammatical number, singular (0) versus plural (1).
- Inputs: BOS plus a controlled agreement prefix, without the target verb.
- Representations: raw residual-stream outputs; layer 0 is embeddings and layer L is block L−1 output, before final LayerNorm. `subj` denotes the final subject subtoken and `last` the final real prefix token.
- Evaluation: noun-lemma-held-out splits, matched per-item baselines, agreement accuracy and correct-minus-incorrect verb logit margins. Cohort sizes differ by experiment and must remain explicit.
- Statistical summaries: paired noun-lemma bootstrap intervals, with seed variability reported separately. Seven held-out lemmas limit generalization.

## Completed experiments (through the interim report)

All experiments below are complete. Final-phase tasks and their status are tracked in the [final phase plan](#final-phase-plan-post-interim).

| Experiment | Intervention or diagnostic | Implementation | Results |
|---|---|---|---|
| Original probing | Logistic regression, selectivity, BLiMP generalization | `src/probing.py` | `results/probe_results.csv` |
| Original causal sweep | Last-token LEACE, probe-direction and random-direction ablation | `src/run_interventions.py` | [Original intervention report](interventions_results.md) |
| Last-token controls | Error direction, magnitude matching, downstream probes and collateral effects | `src/run_followups.py` | [Follow-up methods and results](../results/followups/NOTES.md) |
| E1 | Subject-only LEACE and same-cohort last-token comparisons | `src/run_subject.py` | [Position-specific erasure](../results/mechanism/NOTES.md) |
| E2a | Simultaneous subject + last LEACE; matched single edits; factorial interaction | `src/run_joint.py`, `src/factorial.py` | [Overlap-free PP/RC results](../results/mechanism/non_simple/) |
| E2b | Separate role-frame/position erasers for all prefix tokens; slot, concatenated and nonlinear probes | `src/run_all_tokens.py`, `src/token_roles.py` | [All-token analysis](../results/mechanism/all_tokens/NOTES.md) |
| E3 | Last-token erasure across layer windows, with sequential train-only refitting | `src/run_followups.py windows` | [Window results](../results/followups/NOTES.md#e3-erasure-over-a-window-of-layers) |
| E4 | Strict minimal pairs; bidirectional full-state patching and same-number controls | `src/run_patching.py` | [Full activation patching](../results/mechanism/patching/NOTES.md) |
| E5 | Last/joint LEACE crossed with downstream last-query attention knockout | `src/run_recovery_attention.py` | [Recovery and attention](../results/mechanism/recovery_attention/NOTES.md) |
| E6 | Probe-component, complementary and probe-norm-matched random patches | `src/run_directional_patching.py` | [Directional patching](../results/mechanism/directional_patching/NOTES.md) |

## Interpretation

Directly measured effects establish causal sensitivity under the specified interventions. Recovered probe accuracy does not imply restoration of the native verb margin. Chance accuracy for one logistic threshold does not establish complete removal of linear or nonlinear information. Attention weights, architectural endpoint checks and effect ratios do not identify a unique information-transfer circuit.

The [evidence summary](../results/mechanism/EVIDENCE.md) gives verified findings; the [validation checklist](../results/mechanism/VALIDATION.md) records cohort definitions, precision checks, control limitations and reproducibility qualifications.

## Open scientific questions (from the interim report)

| Question | Addressed by | State |
|---|---|---|
| Which heads or local transformations transfer number to the last token and contribute to recovery after erasure? | H2–H4 | Transfer: mainly head L7H4 (H2–H3, direct projection); causal test (H4) pending. Recovery: late subject-reading heads are candidates. |
| How much recovery reflects weak residual linear information versus nonlinear information? | R1 (after erasure, and with later attention blocked) | Open |
| How do recovered number directions differ geometrically and causally from the original probe directions? | H1 (geometry), R4 (causal) | Geometry answered: same direction, at about one-third strength. Causal comparison planned (R4). |

Out of scope: see [Future directions](#future-directions-report-only-not-run). BLiMP is used for probing and baseline behavior only.

# Final phase plan (post-interim)

Milestones: **Phase 1 complete Sun 2026-12-06 12:00** (presentation on Mon 2026-12-07); Phase 2 from 2026-12-07 until the final report deadline (Mon 2026-12-14, LaTeX, 8–10 pages NeurIPS style). Phase 1 covers the interim-feedback requirements needed for the presentation; Phase 2 covers the additional analyses and the report. Remaining items are reported as future directions.

Central claim: a linear probe can identify a causally effective number direction, but the causal relevance of that direction depends on position and layer. Number is carried at the subject through layers 1–6 and transferred to the last token around layers 6–7, which explains why early last-token erasure has little behavioral effect.

## Results index (final phase)

Each task writes to its own folder; every folder has a `NOTES.md` that opens with a summary table. Add a row here when a task produces results.

| Task | Notes | Figures | Code |
|---|---|---|---|
| H1 direction geometry | [geometry/NOTES.md](../results/mechanism/geometry/NOTES.md) | `fig_direction_geometry`, `fig_direction_summary` | `src/run_geometry.py` |
| H2 + H3 heads and their sources | [heads/NOTES.md](../results/mechanism/heads/NOTES.md) | `fig_heads` | `src/run_heads.py` |
| P1 tokenization audit | [tokenization/NOTES.md](../results/mechanism/tokenization/NOTES.md) | — (tables only) | `src/run_tokenization.py` |
| F3 figure inventory | [figure_inventory/NOTES.md](../results/mechanism/figure_inventory/NOTES.md) | `fig_recovery_decoding`, `fig_directional_asymmetry` | `src/fig_inventory.py` |

## Phase 1 — required by Sun 12-06 12:00

| ID | Task | Owner | Inputs | Deliverable | Status |
|---|---|---|---|---|---|
| P1 | **Tokenization audit.** Four nouns are multi-token under the GPT-NeoX tokenizer: *geese* (subject; 17 train items), *benches*, *desks*, *fences* (attractors; 55 items, 7 test). All test subjects and all verbs are single tokens. Refit subject and last probes after excluding affected items and compare accuracy and direction cosine with the original probes. | Person A | `data/agreement_template.jsonl`, `src/probing.py` | Audit table and robustness check. If results change materially, replace the nouns and rerun in Phase 2. | **Done** 2026-12-04. Only these 4 of 161 prefix words split. Excluding affected items changes probe directions by cosine ≥ 0.95 and headline results by ≤ 0.8 points; no rerun needed. See [notes](../results/mechanism/tokenization/NOTES.md). |
| H1 | **Direction geometry.** Cosine-similarity matrix of probe directions across positions (subject, last) and layers (0–12). Include the direction recovered after layer-7 last-token erasure (from the post-erasure fresh probe). Question: is the subject direction at layers 1–6 the same as the last-token direction at layers 7–12, and is the recovered direction the original one? | Person A | `results/probe_directions_pythia-160m.npz`, cached activations in `acts/` | Heatmap figure plus short note | **Done** 2026-12-04. Mostly no: number reaches the last token in a new direction; after erasure it returns in the original direction at about 1/3 strength. See [notes](../results/mechanism/geometry/NOTES.md). |
| H2 | **Per-head direct projection.** For each head in layers 3–8, project its output at the last token onto the number direction (last-token probe direction at the next layer), separated by subject number. Rank heads by the singular–plural difference. | Person A | Model hooks on per-head attention outputs before `dense` | Ranked head table plus heatmap (layer × head) | **Done** 2026-12-04. One head, L7H4, writes 74% of the late number signal and accounts for the layer 6→7 jump; 6 heads exceed the null. See [notes](../results/mechanism/heads/NOTES.md). |
| H3 | **Attention check.** For the top-ranked heads, measure attention from the last token to the subject, compared with attention to the attractor and to `The`. | Person A | Same forward pass as H2 | Bar plot or table | **Done** 2026-12-04 (same run as H2). L7H4 reads number from the subject and from the word right after it (preposition / "that"); late heads L10H3, L12H7, L12H11 read from the subject only. Added a source-token decomposition, because attention weight alone understates the subject's role. |
| H4 | **Causal head test.** Patch top-k heads' outputs at the last token from the opposite-number donor (E4 strict pairs), and mean-ablate them separately. Compare with k random heads from the same layers. Report margin loss and flip rate as functions of k. Build the infrastructure first, using heads selected by attention to the subject; switch to the H2 ranking when it is available. | Person B | `src/patching.py` pairs; H2 ranking | Figure: margin loss vs k (top vs random heads) | Not started. **H2 ranking ready:** `results/mechanism/heads/head_scores.csv` (column `rank`); suggested contrasts in [notes](../results/mechanism/heads/NOTES.md#handoff-to-h4). |
| F1 | **Erasure split by attractor congruence.** For subject and last-token LEACE separately: accuracy and mean margin vs erasure layer, split into congruent and incongruent attractors. Distinguish failure modes: mean margin near 0 (blind guess) versus negative margin on incongruent items (shift to attractor number). Show the item margin distribution at representative layers. No new runs required. | Person B | `results/followups/sweep_item_scores.csv`, `results/mechanism/subject_item_scores.csv` (both include `congruent`) | Two-panel figure | Not started |
| F2 | **Missing knockout condition and per-item knockout scores.** Rerun the Fig. 2 knockouts, saving item-level scores, and add *last token → subject, layers L–12*. Apply the F1 congruence split to the all-later-tokens curve. Plot margin loss as well as accuracy: at L = 1 the new condition is the interim's all-layer last → subject knockout (98% accuracy, 26% margin loss; F3 #6). | Person B | `src/mechanisms.py` / attention knockout runner | Updated Fig. 2 (4 conditions) plus congruence panel | Not started |
| F3 | **Figure inventory** (TF: numbers scattered in the text should be figures). List every number in the interim report text and map it to an existing figure (`results/followups/figures`, `results/mechanism/*/figures`) or a needed new one. Covers joint erasure, all-token erasure (85% vs 43%), recovery decoding (95% / 99%), attention knockout × LEACE (E5), subject vs attractor influence (7.2 → 3.3 logits) and patching flip rates. Make missing figures that existing results support; list the rest for R2. | Person A | Interim report; existing results and figures | Inventory table (number → figure) plus any new figures | **Done** 2026-12-04. 17 of 21 interim numbers already have a figure; made 2 new ones (decoding under knockout, patching asymmetry); 1 left to F2; 2 existing figures need relabeling. See [notes](../results/mechanism/figure_inventory/NOTES.md). |

Status values: Not started / In progress / **Done** (date, one-line result, link to notes).

Dependencies and checkpoints:
- **Sat 12-05 evening sync:** Person A hands the H2 ranking to Person B for H4. Review H1 and F1 together.
- **Sun 12-06 12:00:** figures frozen for the slides. After that, both prepare slides.
- Planned presentation figures: setup (existing), erasure dissociation with F1 congruence split, Fig. 2 with F2, directional patching (existing Fig. 3), H1 geometry, H2–H4 head results, plus figures identified by F3.

## Phase 2 — 12-07 to 12-14

| ID | Task | Owner | Deliverable | Status |
|---|---|---|---|---|
| R1 | **Residual information after LEACE.** On held-out sentences immediately after erasure: class-mean difference versus within-class variance and norm differences, per layer. Distinguishes weak residual linear information (small mean gap) from equal-mean spread differences that LayerNorm or MLPs can make decodable again. Run in two conditions: (a) right after layer-7 last-token LEACE; (b) LEACE plus blocking all later last-token attention to earlier tokens (E5; final-layer decoding still 87.95%), as asked in interim next step 2. Time limit: about half a day. | Person B | Small panel or table | Not started |
| R2 | **Unified summary figure.** Decodability and causal effect by position × layer in one figure, consolidating probing, erasure, patching and head results. | Person A | Summary figure (report Fig. 1 or closing figure) | Not started |
| R3 | Full tokenization rerun, **only if** P1 shows a material difference. | Person A | Updated results | **Not needed** (P1: no material difference). |
| R4 | **Causal effect of the recovered direction** (interim next step 1). After layer-7 last-token LEACE, patch only the component along the recovered direction (H1) at layers 8–11 from opposite-number donors, as in E6. Compare with the orthogonal complement and norm-matched random directions. Question: does the weak recovered signal (about 1/3 strength) still drive the remaining agreement? If not run, move to Future directions. | Person A | Margin loss vs layer, recovered direction vs controls | Not started |
| W1 | **Final report** in LaTeX (NeurIPS template): abstract, introduction, related work, methods (cite software, model, LEACE, BLiMP), results, discussion, AI reflection (tools used, what for, where they helped or did not, how output was checked, e.g. `tests/` and `VALIDATION.md`), references. Each person writes the methods and results for their own tasks. | Person A + Person B | PDF on Canvas | Not started |
| W2 | **Code bonus:** README describing each file and how to run it; verify that the public repo opens in a private browser window. | Person A + Person B | Repo link | Not started |
| W3 | **Demo video bonus (optional):** 2–3 min screen recording running one erasure and one patch in a notebook. | Person A + Person B | Video | Not started |

## Optional extensions (only if time allows)

| ID | Task | Owner | Why | Status |
|---|---|---|---|---|
| H5 | **Upstream writers.** Which heads write subject number onto the word right after the subject (preposition / "that") before layer 7? Same direct-projection and source decomposition as H2–H3, at that position. | Person A | L7H4 reads more than half its number from that word; this would complete the route subject → following word → last token. | Not started |
| H4b | **Late heads and recovery.** After layer-7 last-token LEACE, ablate the late subject-reading heads (L10H3, L12H7, L12H11) and measure how much decoding and agreement recovery remains. | Person B | Tests a candidate mechanism for the recovery that E5 left unresolved. | Not started |

## Future directions (report only, not run)

- Additional models (other Pythia sizes, GPT-2) and other concepts (truth, sentiment).
- Training dynamics across Pythia checkpoints.
- Forward-pass intervention evaluation on BLiMP.
- Full path patching or circuit discovery beyond the top-k head analysis.
- MLP contributions to recovery after erasure.
