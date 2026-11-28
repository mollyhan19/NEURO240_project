# Experimental evidence summary

Verified numerical findings and interpretation boundaries. Full cohort/method/figure qualifications and commands are in [VALIDATION.md](VALIDATION.md). Exact values, output paths and row selectors are in [evidence_summary.csv](evidence_summary.csv); automated checks are in [evidence_validation.json](evidence_validation.json).

## Cohorts and readouts

Pythia-160M, checkpoint `50f5173d932e8e61f858120bcb800b97af589f46`. Layer 0 = embeddings; L = raw output of block L−1, before final LayerNorm. `subj` = last subject subtoken; `last` = final real prefix token.

| Experiment | Evaluation cohort | Baseline accuracy / mean verb margin |
|---|---|---|
| Last-token follow-ups and original E1 | 238 templates, including 14 simple | 99.58% / 3.673159 logits |
| E2a and E5 joint | 224 PP/RC; PP/RC-only eraser fitting | 99.55% / 3.591458 (E2a), 3.591495 (E5) |
| E2b | 223 supported-frame PP/RC; separate matched fitting | 99.55% / 3.595715 |
| E4 and E6 | 448 recipients from 224 strict PP/RC pairs | 98.88% / 3.495636 |

Do not combine these aggregates. All comparisons use matched per-item baselines. Margin loss is baseline minus edited correct–incorrect verb margin; margin removed is that mean loss divided by mean baseline margin. Patching flip rate uses only baseline-correct recipients (443 for pooled E4/E6); continuous metrics retain all recipients.

## Direct results

| Experiment | Verified finding | Supported statement |
|---|---|---|
| **E1: subject versus last** | At layer 1, original 238-item subject/last LEACE accuracy is **76.47% / 99.58%**; at layer 7, **97.48% / 89.08%**. | Local erasure effects depend on position and depth. |
| **E2a: joint** | On matched 224 items, layer-7 subject/last/joint accuracy is **98.66% / 86.16% / 74.55%**. Joint final-probe accuracy recovers to **88.39%**. | Joint erasure has a stronger behavioral effect but does not prevent later decodability. |
| **E2b: all-token** | Layer-6 all-token versus its own matched joint accuracy is **64.13% / 90.58%**; margin removed **85.16% / 43.44%**. | Editing additional positions matters. Complete information removal remains unverified. |
| **E3: windows** | Erasing layers [1,6] leaves **97.90%** agreement; [1,12] leaves **64.71%**. Number is **98.74–99.16%** decodable immediately before the layer-7 eraser after earlier window erasures. | Repeated local erasure does not prevent downstream decoding. |
| **E4: full patching** | Subject/last flip rates change from **49.44% / 1.13% at layer 6** to **9.48% / 81.94% at layer 7**. Both PP and RC show the crossover. | Whole-state causal sensitivity shifts across positions/layers. |
| **E5: LEACE × attention KO** | Layer-7 baseline / subject-KO-only / last-LEACE / combined accuracies: **99.55% / 99.55% / 86.16% / 69.20%**. Extra erasure loss under KO: **0.1235 [0.0835, 0.1613] logits**. | Downstream attention contributes under this intervention. It is not the sole source of recovery. |
| **E6: directional patching** | Layer-7 last full/probe/complement/norm-random margin losses: **4.7596 / 4.0946 / 0.5720 / 0.0400 logits**. | The original raw-space probe direction has a substantial donor-directed behavioral effect beyond same-norm random changes. |

## Supporting controls and limits

- **Last-token controls:** norm-matched random controls remove at most **0.73%** of the mean margin across tested layers/control families. Layer-7 LEACE fresh decoding recovers **50% → 94.96% → 98.74%** at layers 7/8/12 on 238 items. Online same-layer layer-12 decoding is **49.58%**, not exactly 50%.
- **Recovery is not exclusively cross-token:** in E5, cutting all later last-query reads of earlier tokens after layer-7 LEACE still gives **87.95% final probe accuracy**, while agreement is **55.36%**. The cut preserves self attention, local transformations and context already encoded before erasure.
- **Erasure claims are partial:** default-probe chance does not exclude every linear threshold. E2b calibrated slot probes reach **64.29%**; E5 reaches **57.59%** immediately after layer-4 erasure. Nonlinear and weak residual information remain possible.
- **Direction is not a unique causal share:** E6's layer-7 probe/full margin-effect ratio is **86.03%**, a descriptive ratio only. Effects are asymmetric: probe flips **46.88%** for singular donor → plural recipient and **87.67%** in reverse. Same-number pooled probe flip is **0.15%** there.
- **Controls have limits:** same-number donors change lemma; norm matching does not ensure feature selectivity. The last-token follow-up “on-distribution” label means training-derived directions only. E3 window controls are locally norm-matched on their own trajectory, not verified against actual LEACE-trajectory norms.
- **Uncertainty and provenance:** seven held-out noun clusters; pointwise descriptive intervals. Donor reuse/shared templates are incompletely captured. Some historical last-token analyses retain aggregates only, and original probe exports lack independent per-fit manifests. These limits do not invalidate saved effects, but preclude stronger replication/mechanism claims.

**Still hypotheses:** a unique subject → intermediate → last pathway; recovery caused exclusively by nonlinear computation; a globally unused concept when one local intervention has little effect; an exclusive percentage of behavior attributable to one probe direction. Attention weights and architectural endpoint checks do not establish those mechanisms.

Representative figures are the [setup schematic](../followups/figures/fig_setup.png) and a relevant panel from [E5](recovery_attention/figures/fig_recovery_attention.png) or [E6](directional_patching/figures/fig_directional_patching.png), keeping cohort/control definitions in the caption. The setup's 2-D probe values are in-sample synthetic examples, with a 54% majority baseline.
