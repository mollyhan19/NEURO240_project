# R4: recovered-direction causal patching

## Summary

After full-precision layer-7 last-token LEACE, fresh logistic decoding recovers strongly, while agreement on the strictly paired cohort remains below its clean baseline. Replacing only the recovered logistic coordinate produces positive donor-directed margin losses at every tested downstream layer. Effects are larger than matched random controls but smaller than full-state replacement, with substantial complementary-component effects. This supports causal sensitivity to recovered probe-aligned information under the tested intervention; it does not identify its native exclusive contribution or the mechanism that reconstructs it.

**Cohort:** 448 recipients from 224 strict PP/RC pairs, seven held-out subject noun lemmas. Clean agreement is 443/448 (98.88%); L7 LEACE-only agreement is **372/448 (83.04%)**, with mean margin **1.443887 logits**. These are not the 224 original PP/RC items whose LEACE-only agreement is 86.16%. Every patch comparison below uses its recipient's newly measured LEACE-only baseline.

## Primary results: recovered logistic direction

| Layer | Recovered probe accuracy (448) | Logistic patch loss [95% CI] | Full patch loss | Complement loss | Random loss mean ± seed SD | Patched agreement | Flip / LEACE-correct |
|---|---:|---|---:|---:|---|---:|---:|
| 8 | 94.64% | 0.232 [0.204, 0.264] | 0.883 | 0.649 | +0.0022 ± 0.0110 | 79.02% | 4.84% |
| 9 | 97.32% | 0.087 [0.072, 0.101] | 0.948 | 0.859 | -0.0012 ± 0.0043 | 81.92% | 1.34% |
| 10 | 94.64% | 0.330 [0.306, 0.351] | 1.459 | 1.123 | +0.0129 ± 0.0219 | 77.90% | 6.18% |
| 11 | 94.20% | 0.282 [0.250, 0.310] | 1.526 | 1.242 | +0.0058 ± 0.0156 | 78.35% | 5.65% |

Losses are logits. Flip denominators are the 372 recipients correct under LEACE only, rather than the 443 clean-correct recipients used in E6. Accuracy uses all 448. Random values are mean ± sample SD across five seeds, distinct from the noun-cluster intervals. Small random mean losses should not be mistaken for identically zero effects. The three same-number donors have mean logistic-patch losses from −0.00345 to +0.00087 logits and baseline-correct flip rates of 0.27–0.81% across layers; their small signed means do not imply every item is unaffected. Same-number-adjusted primary losses remain 0.232, 0.086, 0.334 and 0.285 logits at L8–11.

Both bidirectional subsets and both PP/RC structures have positive mean primary losses. Structure-specific losses at L8–11 are PP: 0.244, 0.095, 0.328, 0.294; RC: 0.219, 0.079, 0.332, 0.269 logits. Full subgroup intervals and baseline-correct/incorrect strata are saved, not pooled as independent experiments. The 76 recipients already wrong after LEACE also show positive mean donor-directed losses; a flip-only metric would miss their further movement toward the opposite-number donor.

## Secondary class-mean direction

Plural-minus-singular means use the same intervened training representations. Opposite-number class-mean patch losses at L8–11 are **0.275, 0.257, 0.839 and 1.000 logits**, compared with corresponding random means 0.0024, 0.0008, 0.0197 and 0.0100. Effects are especially larger than logistic-coordinate effects at L10–11. However, the projected donor differences and edit magnitudes differ: mean L11 class-mean edit norm is 1.869 versus logistic 1.246. Each has its own matched random controls; the two direction types are not norm-matched to one another. This is not evidence of a unique causal direction or an equal-size perturbation comparison.

## Methods

- **Model:** frozen `EleutherAI/pythia-160m`, revision `50f5173d932e8e61f858120bcb800b97af589f46`, float32, evaluation mode, explicit eager attention, batch size 64, MPS. The environment is documented in `complete.json` and the [reproduction guide](../../../docs/reproducibility.md).
- **Erasure:** unchanged `results/mechanism/non_simple/erasers/layer07_last_float32fit_leace.npz`, fitted previously in float64 on unquantized original PP/RC training states. Its hash is checked. Applied after block 7, last token only, throughout donor extraction and every recipient evaluation. Subsequent cross-token attention remains intact.
- **States:** one conditioned extraction per prefix captures raw L7–12 outputs together. Original PP/RC has 1,343 rows (927 train / 192 validation / 224 test). The preserved 1,460-row strict-pair prefix pool retains its original IDs; 1,446 rows are used by PP/RC patch cases. Float32 arrays and ID manifests live in ignored `acts/pythia-160m/recovered_patching_float32/`. The extra original test states support held-out probe diagnostics, beyond the minimum training/validation extraction count in the feasibility estimate.
- **Recovered probes:** train-only StandardScaler + L2 logistic regression; C grid `[0.001, 0.01, 0.1, 1]`, validation accuracy with smaller-C tie breaking. Coefficients are exported into raw activation coordinates using `probing.raw_direction()`. No scaler is applied online. Raw coefficient norms are not treated as signal strength. Default accuracy, validation-threshold accuracy and AUC are separately exported.
- **Condition-matched donors:** unchanged E4/E6 strict cases, both number directions, three same-number donors per recipient. All use held-out nouns and match tokenization/context according to the existing pair construction. Synthetic test recipients/donors never fit probes or erasers.
- **Edits:** for unit direction u and conditioned donor–recipient difference δ, parallel is `h + u(uᵀδ)`; complement is `h + δ − u(uᵀδ)`; full replaces h with the conditioned donor. Random seeds 0–4 use the parallel edit norm and E6 donor-projection sign convention. Each secondary direction uses its own norm targets. Full-state forwards are shared between the two analyses; no reuse of clean full-patch effects occurs.
- **Readout:** target-verb correct-minus-incorrect logit margin. Saved full-distribution collateral statistics are relative to LEACE-only, not clean, distributions. Every row retains recipient/donor IDs, number, structure, method, seed, baseline correctness and edit magnitude.
- **Uncertainty:** 2,000 paired noun-lemma cluster bootstrap draws, seed 0. Controls and seeds average within recipients first. Seven clusters and crossed donor dependence limit inference. No significance correction or claim of a unique circuit is made. Component effects are non-additive; `component_nonadditivity.csv` retains per-recipient contrasts rather than claiming exclusive fractions.

The 224 original PP/RC probe diagnostics are reported separately. Their default fresh-probe accuracy is 50.00% immediately at L7, 94.64% at L8 and 98.21% at L12. On strict recipients the corresponding accuracies are 50.00%, 94.64% and 97.10%. Immediate L7 AUC is 0.571 on original PP/RC and 0.548 on strict recipients; default chance accuracy does not establish complete linear erasure. These new states/readouts are not an exact replay of historical H1's cache-fitted full-template recovery.

## Validation and execution

L8 pilot gates passed before extending the fixed design to L9–11. Initial pilot wall time was **49.39 s** including cache preparation and secondary analysis; the subsequent completion took **132.47 s** including validation, probe fitting, summaries and reuse of L8. Total measured stage wall time was approximately **182 s**. Timed scoring jobs total **138.26 s**; these figures include the secondary class-mean runs and are not the earlier forward-only estimate.

| Check | Measured maximum error / result | Gate |
|---|---|---|
| Identity under L7 LEACE | 3.81e−06 in log probabilities | 0.005 |
| Batched versus unbatched margins | 0.000610 | 0.003 |
| Newly extracted versus existing conditioned L8 cache | 0.0 | 0.005 |
| Cached L12 readout versus online baseline | 0.002930 | 0.005 |
| Online versus float64 reference LEACE algebra | 1.19e−07 | 0.002 |
| Non-target tokens at L7 | 0.0 | Exact |
| All saved full/component/random edit norms | 0.001054 over 64 cells | 0.002 |
| Noun split isolation, IDs, finite values, hooks | Pass | Explicit checks |

`pilot_complete.json` records the successful L8 gate and its execution source hashes. `validation.json` contains the full-stage online checks; L8 was reused after the pilot, and its saved norms are independently rechecked in `saved_validation.csv` along with every other layer. The inference-free audit checks all **60,928 per-item rows**, 64 norm cells, raw-probe predictions, matched baseline joins, summary points and input/source/cache hashes. Full-state rows are represented under both direction labels for comparison but were executed only once per layer. Effective intervention evaluations total 53,760; stored rows are not independent observations.

Saved differences were computed in float32. Subtracting printed decimals in float64 can differ by up to 4.2e−07; validation therefore checks the recorded float32 arithmetic, which agrees exactly. This serialization distinction does not change the model outputs or numerical tolerances.

## Files and reproduction

- `src/run_recovered_patching.py`: pilot-gated runner; original source hashes recorded in stage metadata.
- `recovered_directions.npz`: recovered raw weights/intercepts, class means, scaler statistics, C and training/validation IDs.
- `recovered_probe_metrics.csv`, `recovered_probe_predictions.csv`: separately labeled original/strict held-out metrics and scores.
- `baseline_scores.csv`, `item_scores.csv`, `paired_controls.csv`, `summary.csv`: matched causal evidence and subgroup summaries.
- `random_seed_summary.csv`, `component_nonadditivity.csv`, `timings.csv`: controls, interactions and measured job runtimes.
- `pilot_complete.json`, `complete.json`, `validation.json`, `saved_validation.*`: execution provenance and checks.
- [Figure caption](caption.md), `figures/fig_recovered_patching.png` / `.pdf`, `figure_manifest.json`: report figure and exact source mapping.

From the repository root, use a compatible pinned-model environment and explicit independent result/cache paths:

```bash
.venv/bin/python -m src.recovered_patching_rerun --stage pilot --secondary-classmean --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32
.venv/bin/python -m src.recovered_patching_rerun --stage full --secondary-classmean --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32
.venv/bin/python -m src.validate_recovered_patching --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32 --output /tmp/neuro240_recovered_check
.venv/bin/python -m src.recovered_patching_figures --results results/mechanism/recovered_patching_rerun --output /tmp/neuro240_recovered_figures
```

Use a fresh result directory. Pilot validation precedes the full stage; completed results are protected. A new cache path requests independent extraction, whereas the existing fingerprinted cache can be reused explicitly. See the [reproduction guide](../../../docs/reproducibility.md) for dependencies, input identity and device assumptions.

## Interpretation limits

The recovered logistic component is behaviorally effective under condition-matched donor replacement, so recovered decodability is not wholly behaviorally inert. Its modest effect relative to full/complement patches does not quantify native necessity or prove that the model relies on the classifier's exact coordinate in the unmodified computation. Full replacement may alter correlated features; class-mean effects involve larger edits; same-number controls and matched random directions reduce but do not eliminate these concerns. Residual linear information, nonlinear transformations and attention-mediated transfer remain possible recovery sources. The experiment does not identify a unique recovery circuit, establish complete erasure, or resolve the historical H1 recovery provenance gap.
