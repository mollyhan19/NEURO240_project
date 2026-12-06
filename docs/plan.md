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
| Which heads or local transformations transfer number to the last token and contribute to recovery after erasure? | H2–H4 | H4 confirms causal effects of train-selected heads; L7H4 source knockouts implicate subject and intermediate reads under the tested masks. H4b shows late-head ablation affects agreement after LEACE, while substantial decoding persists. A unique transfer/recovery circuit remains unresolved. |
| How much recovery reflects weak residual linear information versus nonlinear information? | R1 (after erasure, and with later attention blocked) | Descriptive moments complete; the mechanism remains unresolved |
| How do recovered number directions differ geometrically and causally from the original probe directions? | H1 (geometry), R4 (causal) | Geometry: recovered class-mean directions increasingly align with clean ones (cosine 0.55–0.89 at layers 8–11); their norm is 29–41% of clean. Recovered logistic directions have lower cosine (0.28–0.51). Direction-specific causal comparison remains planned (R4). |

Out of scope: see [Future directions](#future-directions-report-only-not-run). BLiMP is used for probing and baseline behavior only.

# Final phase plan (post-interim)

Presentation: **2026-12-07**. Final report: **2026-12-14**, LaTeX, 8–10 pages in NeurIPS style. Phase 1 provides the completed presentation evidence. Phase 2 covers residual diagnostics, synthesis and the final report; uncompleted extensions must be identified as future work.

Central claim: a linear probe can identify a causally effective number direction, but behavioral relevance depends on position and layer. Erasure and patching show a subject-to-last-token shift in causal sensitivity around layers 6–7. Train-selected head interventions support a substantial role for L7H4. The exact upstream route and the mechanism of recovered decodability remain unresolved.

## Results index (final phase)

Each task writes to its own folder; every folder has a `NOTES.md` that opens with a summary table. Add a row here when a task produces results.

| Task | Notes | Figures | Code |
|---|---|---|---|
| Source-specific heads and conditioned recovery | [source_recovery/NOTES.md](../results/mechanism/source_recovery/NOTES.md) | `fig_head_sources`, `fig_conditioned_heads` | `src/run_source_recovery.py`, `src/source_heads.py` |
| H4 causal head validation | [head_validation/NOTES.md](../results/mechanism/head_validation/NOTES.md) | `fig_head_causality`, `fig_individual_heads` | `src/run_head_validation.py`, `src/head_interventions.py` |
| F2 attention knockout extension | [attention_extension/NOTES.md](../results/mechanism/attention_extension/NOTES.md) | `fig_attention_extension`, `fig_attention_congruence` | `src/run_attention_extension.py` |
| F1 erasure failure | [erasure_failure/NOTES.md](../results/mechanism/erasure_failure/NOTES.md) | `fig_erasure_failure`, `fig_erasure_failure_structures` | `src/erasure_failure.py` |
| H1 direction geometry | [geometry/NOTES.md](../results/mechanism/geometry/NOTES.md) | `fig_direction_geometry`, `fig_direction_summary` | `src/run_geometry.py` |
| H2 + H3 heads and their sources | [heads/NOTES.md](../results/mechanism/heads/NOTES.md) | `fig_heads` | `src/run_heads.py` |
| P1 tokenization audit | [tokenization/NOTES.md](../results/mechanism/tokenization/NOTES.md) | — (tables only) | `src/run_tokenization.py` |
| R1 residual moments | [residual_diagnostics/NOTES.md](../results/mechanism/residual_diagnostics/NOTES.md) | `fig_residual_moments` | `src/residual_diagnostics.py` |
| F3 figure inventory | [figure_inventory/NOTES.md](../results/mechanism/figure_inventory/NOTES.md) | `fig_recovery_decoding`, `fig_directional_asymmetry` | `src/fig_inventory.py` |

## Phase 1 — completed presentation evidence

**Status, 2026-12-05:** all Phase 1 model experiments are complete. The [consolidation audit](../results/mechanism/phase1_audit/NOTES.md) records evidence, figure readiness and reproduction qualifications. Scientific figure-label corrections are included in the audit; remaining work before presentation is figure selection, readable panel sizing and slide preparation; the existing model experiments support presentation preparation.

| ID | Task | Inputs | Deliverable | Status |
|---|---|---|---|---|
| P1 | **Tokenization audit.** Four nouns are multi-token under the GPT-NeoX tokenizer: *geese* (subject; 17 train items), *benches*, *desks*, *fences* (attractors; 55 items, 7 test). All test subjects and all verbs are single tokens. Refit subject and last probes after excluding affected items and compare accuracy and direction cosine with the original probes. | `data/agreement_template.jsonl`, `src/probing.py` | Audit table and robustness check. If results change materially, replace the nouns and rerun in Phase 2. | **Done** 2026-12-04. Only these 4 of 161 prefix words split. Minimum probe-direction cosine after exclusion is 0.946; clean-test probe accuracy changes by at most 3.46 points (early layers), while headline behavioral results change by at most 0.77 points; no full rerun needed. See [notes](../results/mechanism/tokenization/NOTES.md). |
| H1 | **Direction geometry.** Cosine-similarity matrix of probe directions across positions (subject, last) and layers (0–12). Include recovered raw-logistic and class-mean-difference directions after layer-7 last-token erasure, with their metrics labeled separately. Question: is the subject direction at layers 1–6 the same as the last-token direction at layers 7–12, and is the recovered direction the original one? | `results/probe_directions_pythia-160m.npz`, cached activations in `acts/` | Heatmap figure plus short note | **Done** 2026-12-04. Mostly distinct early-subject and late-last class-mean directions. Recovery becomes increasingly aligned with the clean class-mean direction; its norm is 29–41% at layers 8–11. This is not identical to logistic-weight geometry. See [notes](../results/mechanism/geometry/NOTES.md). |
| H2 | **Per-head direct projection.** For each head in blocks 1–12, project its last-token residual contribution onto a shared train-derived layer-8 class-mean direction (`ref`), and separately its own output-layer direction (`dest`). Rank exploratory heads by the plural–singular difference on val + test; use train-only scores for H4 selection. | Model hooks on per-head attention outputs before `dense` | Ranked head table plus heatmap (layer × head) | **Done** 2026-12-04. L7H4 projection gap is 1.818, 74.2% of the layer-8 residual gap along the shared reference direction; this is not a behavioral causal share. Six heads exceed the family-wise exploratory null. See [notes](../results/mechanism/heads/NOTES.md). |
| H3 | **Attention check.** For the top-ranked heads, measure attention from the last token to the subject, compared with attention to the attractor and to `The`. | Same forward pass as H2 | Bar plot or table | **Done** 2026-12-04 (same run as H2). L7H4 has clean number projections from the subject and pooled intermediate prepositions / "that"; late heads L10H3, L12H7, L12H11 read predominantly from the subject. Added a source-token decomposition, because attention weight alone understates the subject's role. |
| H3b | **Source-specific L7H4 analysis.** Reuse clean attention-weighted value decomposition; intervene only on L7H4 last-query reads to subject, intermediate prepositions/that, full attractor, opening determiner and self. | Saved H2/H3 decomposition and role-aligned templates | Source-projection and behavioral-knockout figure | **Done** 2026-12-05. PP attractor/self overlap and attention renormalization are explicit. [Results](../results/mechanism/source_recovery/NOTES.md). |
| H4 | **Causal head test.** Patch top-k heads' outputs at the last token from the opposite-number donor (E4 strict pairs), and mean-ablate them separately. Compare with k random heads from the same layers. Report margin loss and flip rate as functions of k. Fix candidates using absolute H2 train-only projection gaps before inspecting test effects; preserve the held-out ranking only as exploratory context. | `src/patching.py` pairs; H2 ranking | Figure: margin loss vs k (top vs random heads) | **Done** 2026-12-05. Train-selected individual/top-k patching and mean ablation with same-number and layer-matched random controls; L7H4 patch flip rate 74.94%. See [notes](../results/mechanism/head_validation/NOTES.md). |
| H4b | **LEACE-conditioned head ablation.** Layer-7 LEACE with downstream L8H1, L10H3, L12H7 and L12H11 (individual/group), with head-only/random controls; supporting layer-6 LEACE → L7H4 and all-prior-read-blocked comparisons. | E2a erasers, H4 fixed training means and original PP/RC cohort | Behavior, fresh recovery probes and factorial contrasts | **Done** 2026-12-05. Decoding remains substantial after candidate-head ablation. [Results](../results/mechanism/source_recovery/NOTES.md). |
| F1 | **Erasure split by attractor congruence.** For subject and last-token LEACE separately: accuracy and mean margin vs erasure layer, split into congruent and incongruent attractors. Distinguish failure modes: near-zero item margins versus negative margins on incongruent items (preference for the attractor-number verb); a pooled mean near zero alone does not establish blind guessing. Show the item margin distribution at representative layers. No new runs required. | Primary: `results/mechanism/non_simple/joint_item_scores.csv` (same-cohort full-precision single-position comparators). E1 same-ID sensitivity: `results/mechanism/subject_item_scores.csv`; follow-up sweep LEACE entries cover layer 0 only. | Two-panel figure | **Done** 2026-12-05. Existing matched PP/RC scores cover both congruence groups at all layers; see [failure analysis](../results/mechanism/erasure_failure/NOTES.md). |
| F2 | **Missing knockout condition and per-item knockout scores.** Rerun the Fig. 2 knockouts, saving item-level scores, and add *last token → subject, layers L–12*. Apply the F1 congruence split to the all-later-tokens curve. Plot margin loss as well as accuracy: at L = 1 the new condition is the interim's all-layer last → subject knockout (98% accuracy, 26% margin loss; F3 #6). | `src/mechanisms.py` / attention knockout runner | Updated Fig. 2 (4 conditions) plus congruence panel | **Done** 2026-12-05. Full query × layer scope design and per-item scores; cumulative last-only knockout retains 98.32% accuracy with 26.35% margin loss (238 items). See [notes](../results/mechanism/attention_extension/NOTES.md). |
| F3 | **Figure inventory.** List every number in the interim report text and map it to an existing figure (`results/followups/figures`, `results/mechanism/*/figures`) or a needed new one. Covers joint erasure, all-token erasure (85% vs 43%), recovery decoding (95% / 99%), attention knockout × LEACE (E5), subject vs attractor influence (7.2 → 3.3 logits) and patching flip rates. Make missing figures that existing results support; list the rest for R2. | Interim report; existing results and figures | Inventory table (number → figure) plus any new figures | **Done** 2026-12-04. Original inventory complete; two supporting figures added. F2 now covers the missing attention combination and margin panel. Figure conventions and readability recommendations are in the consolidation inventory. See [notes](../results/mechanism/figure_inventory/NOTES.md). |

Status values: Not started / In progress / **Done** (date, one-line result, link to notes).

Presentation preparation: select readable panels for setup, position-specific erasure, congruence-specific failures, attention scopes, directional patching and causal head validation. Preserve cohort sizes, layer conventions and control limitations in captions.

## Phase 2 — 12-07 to 12-14

**Current status:** R1 is complete using existing caches. Before the final report, complete R2 (unified figure), decide whether to execute or explicitly defer R4 (recovered-direction patching), and finalize methods, results, limitations and reproduction instructions. R3 is not required by the tokenization audit; H5 and the demonstration video are optional. Presentation preparation can use the completed Phase 1 results and R1.

| ID | Task | Deliverable | Status |
|---|---|---|---|
| R1 | **Residual information after LEACE.** Measure held-out class-mean differences, within-class variance and norm differences immediately after layer-7 last-token LEACE. This immediate state is identical with or without later attention blocking, so measure it once; compare subsequent layer-8/layer-12 representations under LEACE alone versus LEACE plus blocking all later last-token reads to earlier tokens. Existing ignored float32 caches support this analysis without another model pass. These are descriptive residual-information diagnostics, not a complete identification of nonlinear recovery. | Small panel or table | **Done 2026-12-05**. [Residual moments](../results/mechanism/residual_diagnostics/NOTES.md). |
| R2 | **Unified summary figure.** Decodability and causal effect by position × layer in one figure, consolidating probing, erasure, patching and head results. | Summary figure (report Fig. 1 or closing figure) | Not started |
| R3 | Full tokenization rerun, **only if** P1 shows a material difference. | Updated results | **Not needed** (P1: no material difference). |
| R4 | **Causal effect of the recovered direction** (interim next step 1). After layer-7 last-token LEACE, patch only the component along the recovered direction (H1) at layers 8–11 from opposite-number donors, as in E6. Compare with the orthogonal complement and norm-matched random directions. Specify the recovered raw-logistic direction versus the class-mean direction explicitly: H1 reports different geometries. The 29–41% value is a class-mean-difference norm ratio, not a logistic effect share. Question: can the recovered component causally change remaining agreement? H4b is head ablation and does not complete R4. If not run, move to Future directions. | Margin loss vs layer, recovered direction vs controls | Not started |
| W1 | **Final report** in LaTeX (NeurIPS template): abstract, introduction, related work, methods (cite software, model, LEACE, BLiMP), results, discussion, AI reflection (tools used, what for, where they helped or did not, how output was checked, e.g. `tests/` and `VALIDATION.md`), references. | PDF on Canvas | Not started |
| W2 | **Reproducible code release:** README describing each file and how to run it; verify that the public repo opens in a private browser window. | Repo link | Not started |
| W3 | **Demonstration video (optional):** 2–3 min screen recording running one erasure and one patch in a notebook. | Video | Not started |

## Optional extensions (not required for Phase 1 or the final report)

| ID | Task | Why | Status |
|---|---|---|---|
| H5 | **Upstream writers.** Which heads write subject number onto the word right after the subject (preposition / "that") before layer 7? Same direct-projection and source decomposition as H2–H3, at that position. | The clean decomposition identifies pooled intermediate prepositions / "that" as number-related sources; identifying upstream writers would test, rather than assume, a specific subject → intermediate → last route. | Not started |

## Future directions (report only, not run)

- Additional models (other Pythia sizes, GPT-2) and other concepts (truth, sentiment).
- Training dynamics across Pythia checkpoints.
- Forward-pass intervention evaluation on BLiMP.
- Full path patching or circuit discovery beyond the top-k head analysis.
- MLP contributions to recovery after erasure.
