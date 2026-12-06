# Phase 1 consolidation audit

## Scope and readiness

All Phase 1 model experiments are complete. This consolidation uses saved scores, activation caches, directions, figures and source history; it does not load a language model, run model inference or fit new probes.

The evidence supports a position- and layer-dependent dissociation between decodability and behavior, a prominent causal effect of train-selected L7H4, and persistent downstream decodability after the tested erasure/head interventions. It does not establish a unique number-transfer circuit, complete concept removal or an exclusive causal contribution of a probe direction.

**Audit status: PARTIAL for exact H1 cache replay; other checked Phase 1 results are numerically consistent.** *Update 2026-12-06:* on the original machine's cache, which H1 actually used, the static H1 checks pass exactly (0/17 failures); see [H1 provenance](h1_provenance/NOTES.md#original-cache-replay). The remaining open item is H1's unexported recovery states and weights. Strict failed replay checks remain in `audit.json`; no tolerances were relaxed and no original scientific results were overwritten. The existing evidence validator passes after explicitly verifying the two rendering-only source variants against archived source. The lightweight suite passes 55 tests. The legacy validator passes 2,540 saved-evidence checks; the consolidation retains 17 failed strict H1 replay checks, reported as PARTIAL rather than waived.

## Evidence and numerical traceability

`evidence.csv` maps each consolidated headline number to its source CSV and exact condition. `legacy/evidence_summary.csv` retains the earlier E1–E6 evidence coverage. `audit.json` records strict checks; `artifact_inventory.csv` records the new deliverables' sizes and hashes.

| Evidence | Cohort and relevant baseline | Verified key result | Source |
|---|---|---|---|
| F1 | 224 original PP/RC, full-precision E2a single-position fits; 99.55% baseline | Last L12: incongruent accuracy 41.07%, margin −0.328; congruent 75.00%, +0.680 | `erasure_failure/summary.csv` |
| F2 | 238 original templates; PP/RC subset reported separately | Cumulative last→subject at L1: 98.32%, 26.35% margin removed (238); 98.21%, 28.63% (224) | `attention_extension/summary.csv` |
| F2 failure mode | 224 PP/RC | All-later-query cumulative knockout at L1: congruent +1.043, incongruent −0.970 logits; pooled +0.037 is not uniform indifference | `attention_extension/congruence_summary.csv` |
| H1 | Static geometry: 985 train / 238 test; recovery uses original cache-fitted eraser | Recovered class-mean cosines 0.549–0.894 and norm ratios 0.287–0.408 at L8–11; logistic cosines only 0.282–0.513 | `geometry/recovery_layer07.csv` |
| H2/H3 | 927 training; exploratory ranking on 416 validation+test PP/RC | L7H4 gap 1.818; 74.2% of layer-8 residual gap along the fixed reference direction | `heads/head_scores.csv`, `heads/head_items.npz` |
| H4 | 448 strictly paired recipients, baseline 98.88%; train-only selection | L7H4 patch loss 4.375 logits, flip 74.94%; top-6 loss 6.564, flip 97.97%; mean ablation accuracies 88.39% and 61.61% | `head_validation/summary.csv` |
| Source-specific | 224 original PP/RC | Subject/intermediate clean gaps 0.688/1.021; respective source-knockout losses 0.267/0.338 logits | `source_recovery/source_group_summary.csv`, `source_summary.csv` |
| Conditioned heads | 224 original PP/RC, existing E2a maps and fixed H4 clean train means | Layer-7 LEACE accuracy 86.16% → 60.71% with four late heads ablated; final fresh decoding 98.21% → 92.86% | `source_recovery/recovery_summary.csv`, `recovery_probes.csv` |
| Conditioned heads, all-prior block | Same 224 items | Final default decoding 87.95% → 86.16%, but AUC 0.942 → 0.946; candidate-head ablation adds only 0.044 logits loss | Same files; `all_prior=True` |

Paths in this table are relative to `results/mechanism/`.

### Cohorts must remain separate

- Original full-template E1: 985 / 204 / 238 train/validation/test, cache-fitted primary erasers with precision diagnostics.
- F1 and E2a/E5/new conditioned recovery: 927 / 192 / 224 PP/RC; E2a erasers fit on unquantized training activations. All eight test structure × congruence × subject-number cells have 28 examples.
- E2b: supported role-frame cohort, 904 / 191 / 223; not interchangeable with the 224-item joint cohort.
- H1: full-template static geometry and original cache-fitted recovery, not the newer E2a conditioned run.
- H2/H3: training subset 927; exploratory validation+test subset 416. H4 selects heads solely from saved training gaps.
- H4/E4/E6: 448 synthetic strict-pair recipients, 224 pairs; different from the 224 original test sentences, even though noun lemmas are shared.
- Seven test noun clusters support descriptive paired intervals, not broad population generalization. Same-number donors and random seeds are averaged within recipients before paired comparisons where applicable.

## Definitions and interpretation checks

### Layers and reference directions

Layer 0 is embeddings; layer L is block L−1 output before final LayerNorm. Head L7H4 is block index 6, zero-based head 4. It runs **before** layer-7 LEACE. Its recovery experiment therefore uses layer-6 LEACE. Layer-7 LEACE is paired only with heads in blocks 8–12; suffix attention masks start at block 8 in that experiment. F2's cumulative mask starting at L instead includes block L through 12.

H1 separately reports raw logistic probe directions and class-mean-difference directions. Its cosine 0.55–0.89 and norm ratio 29–41% refer to the latter, not to logistic weights or a causal effect fraction. The class-mean representation at layer 12 has known high-norm sensitivity and should not support a headline geometry claim. H2's shared reference is the train-derived last-token class-mean direction at layer 8; `dest` instead refers to the head's own output layer. H4 edits pre-W_O head chunks and retains the original output projection and shared bias. E6 uses exported raw logistic weights, without an additional online scaler.

### Behavioral metrics and factorial contrasts

Signed margin is correct-minus-other-number verb logit; negative means attractor preference only on incongruent sentences. Equal candidate-verb margins are not a claim about total vocabulary uncertainty. A near-zero pooled mean can mix confident opposite preferences; the F1 distributions and F2 congruence split make that visible. Flip rates use initially correct recipients as the denominator, while accuracy uses all recipients.

| Contrast | Definition | Interpretation boundary |
|---|---|---|
| E2a subject/last | M_subject + M_last − M_baseline − M_joint | Positive means extra joint margin loss beyond additive single losses; mechanism unidentified |
| H4 multi-head | D_joint − Σ D_individual, with D = M_baseline − M_edited | Not independent head-effect shares |
| LEACE × head/attention | (M_LEACE − M_combined) − (M_baseline − M_head_or_KO) | Separates extra conditioned loss from the edit's clean-run effect |

For example, the four late heads add 1.164 logits loss after LEACE but already cause 1.101 without LEACE: the erasure-specific interaction is only +0.063 [0.026, 0.095]. A large combined accuracy drop does not imply a dedicated recovery circuit.

### Probes and controls

Fresh recovery probes are independently fit on condition-matched training representations; validation chooses C and a separate diagnostic threshold. Default accuracy, validation-calibrated accuracy and AUC are different metrics. At L8 after LEACE plus the late group, default accuracy is 87.95% but calibrated accuracy is 98.66% and AUC 0.997. Chance at a default threshold is not complete linear or nonlinear erasure. Fitted probe coefficients/test predictions for these new recovery conditions are not exported; this audit verifies their recorded metrics, split counts, exact source provenance and consistency, rather than independently reconstructing every decision. Raw condition states are available locally for readout reproduction without a model pass.

H4 random heads match layers/counts and exclude selected candidates; they are **not norm-matched**, and their edit magnitudes are smaller. H4 same-number donors retain number/context but alter noun identity. Mean ablation removes all input-dependent head-output variation, not only number. Source knockout changes only the selected head/query but renormalizes remaining attention; source importance is not an additive decomposition of behavior. In PP, full attractor and self overlap; intermediate means pooled preposition words or “that”, not a verified single following-word pathway. E6 norm-matched controls match the probe patch's per-item norm, while earlier LEACE-norm controls use a different reference intervention.

## Reproducibility qualifications

### Exact H1 cache replay: PARTIAL

*Update 2026-12-06:* the discrepancies below arise from replaying against a separately extracted cache. On the original machine's cache, all 26 mean directions and 1,352 transfer AUCs match exactly ([details](h1_provenance/NOTES.md#original-cache-replay)). The strict failures in `audit.json` are retained as a record of cache sensitivity across machines.

Saved H1 directions reproduce all 1,352 saved cosines at the strict audit tolerance. Recomputing train directions from the current local activation caches instead gives coordinate differences up to 0.000270; their normalized directions remain extremely close. Replaying transfer AUCs from the current cache differs for 90/1,352 entries beyond the strict 2e−6 check, with a maximum discrepancy of 0.00120048 (0.120 percentage points of AUC); the largest observed discrepancies are in layer-0 readouts. The archived H1 execution cache manifest is absent, so a precision/cache-history cause cannot be proven. The strict failures are retained in `audit.json`, with full diagnostics in `h1_cache_replay.csv` and `h1_transfer_replay.csv`. The saved outputs and current-cache replay are reported separately.

H1's recovered raw states and fitted recovered probe weights were not exported by its runner. R4 must explicitly choose its cohort, recovered direction type and condition-matched donor/recipient states; H4b does not supply a recovered-direction causal experiment.

The [dedicated H1 provenance and sensitivity audit](h1_provenance/NOTES.md) inventories cache identities and timestamps, separates fixed-direction replay from fully recomputed mean directions, and confirms stability of the main static geometry summaries. Historical recovery is evaluated only for clean-reference sensitivity, not independently rerun.

### Source provenance

`results/source_provenance.json` distinguishes execution byte hashes from current documentation and rendering variants. The validator checks archived source bytes and identical executable statements outside explicitly identified rendering functions. Original execution hashes remain the reference for saved measurements. F1 metadata uses repository-relative input paths; its recorded portability variant changes only source-key formatting.

## Figure inventory and presentation readiness

All **37 PNG figures have PDF companions**. [The complete inventory](figure_inventory.csv) lists dimensions, core/supplementary/legacy role and readability recommendations. Core candidates are alternatives for a compact story, not a requirement to show every panel.

| Role | Figure candidates | Presentation action |
|---|---|---|
| Core | Setup; F1 erasure failure; F2 complete scopes and congruence; E6 directional patching; H1 direction geometry; H2/H3 head overview; H4 head causality | Select a compact sequence; retain cohort and control definitions |
| Supplementary | F1 structure split/ECDF detail; individual heads; source-specific interventions; conditioned heads; H1 recovery summary; joint/all-token/windows; recovery decoding and directional asymmetry | Use for supporting questions; some can replace core panels depending on emphasis |
| Legacy/duplicate | Full-template joint figures including simple-token overlap; original attention-only figure superseded by F2; older main composite | Keep for provenance, avoid using as primary comparisons |

**Figure conventions:** H2/H3 pools intermediate prepositions / “that”; it does not identify a single following-word pathway. H1 distinguishes class-mean cosine/AUC/norm from logistic-weight geometry and flags the sensitive layer-12 endpoint. Preserve these distinctions in captions.

**Readability improvements:** split F1's six panels across slides; crop/enlarge the correctly labeled F2 cohort row; enlarge H1 heatmaps and H2 head panels; split the three-column conditioned-head figure. Keep source overlap, random-control norm limitations and probe-threshold/AUC qualifications in captions or adjacent text. No additional model experiment is required for these improvements.

## Storage and required artifacts

The F1, F2, H4 and source/recovery result folders total approximately 35 MiB: F1 1.6 MiB, F2 2.0 MiB, H4 29 MiB and source/recovery 2.6 MiB (filesystem-reported rounded sizes). Largest item-level output is the H4 item-score CSV, 28.4 MB, the largest individual table in these folders. The whole results tree is approximately 160 MiB. Local ignored activations are approximately 797 MiB and the ignored environment 1.3 GiB. `cache_inventory.csv` and `artifact_inventory.csv` record exact current byte sizes.

Required saved inputs are available: datasets/splits, raw probe directions, H1 mean directions, H2 per-item head decomposition, E2a layer-6/layer-7 full-precision maps, H4 training means and item IDs, and matched per-item baselines. Local `template`, `patching_float32`, `head_validation_float32`, `all_tokens_float32` and `source_recovery_float32` activation folders are outside tracked content. Model weights remain in the external pinned model cache. Score-only F1/figure reconstruction needs no model. The full legacy/cache audit depends on the ignored original and patching caches; another machine must regenerate or separately obtain them. New recovery caches retain item IDs, conditions and provenance for later readout analyses.

## Remaining work

The [canonical progress and future-work plan](../../../docs/plan.md) records completed presentation evidence and remaining final-report tasks. R1 is complete; its [residual-moment report](../residual_diagnostics/NOTES.md) documents nonzero held-out mean, variance and norm differences. R2 (unified summary figure), the decision to execute or defer R4 (recovered-direction patching), and final report/reproduction preparation remain. Optional circuit extensions are separate from these deliverables.

## Essential corrections versus blockers

- **Before presenting:** use corrected cohort/direction/source labels; avoid 74%-causal-share, uniform-blind-guessing, complete-erasure or unique-circuit claims. Preserve the contrast between behavior and recovered decoding.
- **Exact reproducibility qualification:** static H1 replays exactly on the original machine's cache; on the other machine's cache it differs by at most 0.0012 AUC. H1's recovered states and weights are missing, so the recovery numbers are a single unreplicated run. This does not require another Phase 1 inference run for presentation.
- **Phase 1 model experiments are complete.** Remaining presentation work concerns figure selection and readable layouts.

## Reproduce this audit without model inference

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests
.venv/bin/python -m src.validate_evidence --output results/mechanism/phase1_audit/legacy
.venv/bin/python -m src.validate_phase1
```

The legacy validator reports saved numerical/provenance/link checks. The consolidation validator reports **PARTIAL** when the only strict failures are the explicitly retained H1 cache-replay discrepancies; any other failed check produces FAIL and a nonzero exit. Numerical bounds for other checks are unchanged. The inventories and evidence maps are regenerated from saved artifacts only.
