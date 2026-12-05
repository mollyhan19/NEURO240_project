# Causal interventions + controls

> **Archived (2026-11-03).** This is the write-up of the first last-token causal sweep (E1), kept for its full tables and method details. For current cross-experiment numbers use [EVIDENCE.md](../results/mechanism/EVIDENCE.md); for how results fit the story see the [story map](../results/README.md#story-map).

Last updated: 2026-11-03.

## TL;DR

-   Completed forward-pass LEACE, logistic probe-direction ablation, and random-direction controls on Pythia-160M, layers 1–12, `last` only.
-   Primary data: the existing 238 template test items, with seven noun lemmas held out from eraser and probe fitting. No BLiMP interventions were run.
-   LEACE reduces the tested same-layer linear probe to 50% at every layer. Behavioral effects are small in early layers and much larger from layer 7 onward.
-   Probe-direction ablation leaves number highly decodable in late layers despite a large behavioral effect. Random directions (seeds 0–4) leave agreement accuracy unchanged.
-   Downstream re-probing after LEACE at layer 7 shows recovery: 50% at layer 7, 94.96% at layer 8, 98.74% at layer 12.

## What's implemented

| What | Where | Notes |
|------------------------|------------------------|------------------------|
| Online edits | `src/interventions.py` | `fit_edit`, `AffineEdit`, `intervene`, `score_templates` |
| Alignment + re-probing | `src/interventions.py` | `align_templates`, `reprobe`; shared scaler, logistic fit, accuracy and C grid in `src/probing.py` |
| Runner | `src/run_interventions.py` | Validation first; only missing template/last caches; train-only fitting; matched item baselines |
| Figures | `src/intervention_plots.py` | Same palette, font sizes, PNG/PDF exports as `src/plots.py` |
| Notebook | `notebooks/06_interventions.ipynb` | Notebook for running the experiment and inspecting results |
| Tests | `tests/test_interventions.py` | Small CPU tests; no model download required |

## Conventions

-   Model: `EleutherAI/pythia-160m`, float32, MPS. Input: `BOS + prefix`, without the target verb.
-   Layer L is raw output of block index L−1, before final LayerNorm. Layer 0 is supported by the hook and covered by tests but is not part of the causal sweep.
-   Only the last real prefix token is edited. The attention mask gives each row's index under right padding. Earlier tokens remain available to later attention layers.
-   Every eraser is fitted on the 985 train items only; C is selected on 204 validation items; behavior and reported probe accuracy use 238 test items. Noun lemmas are disjoint across these splits.
-   LEACE is fitted in CPU float64 with the same library and convention as `erasure.fit_leace`. The stored low-rank map is applied in float32 on MPS, preserving the model's output shape, dtype, device and tuple structure.
-   Probe and random ablations remove one unit direction about the training mean: `x - ((x - mu) @ u) * u`. Saved logistic weights are in raw activation coordinates; no extra scaler is used in an intervention.
-   Post-erasure probes are fresh train-fitted logistic probes, using `probing.fit`, `probing.accuracy` and the validation C grid. Same-layer re-probing uses float16-round-tripped caches, matching the original pipeline. A real online diagnostic checks agreement at layer 7 and re-probes later activations.
-   No new within-train selectivity estimates are reported, since eraser fitting has already used those labels. Selectivity results are provided in `results/probe_results.csv`.

## Validation

10 lightweight tests pass. They cover layer 0/block indexing, last-token-only editing with padded batches, tuple preservation, exception cleanup, finite values, ID alignment, exact cached-erasure math, deterministic seeds, eraser serialization and paired bootstrap behavior.

Real-model checks passed before the main sweep (`validation.json`):

| Check | Maximum absolute difference |
|-------------------------------|----------------------------------------:|
| Identity hook vs. baseline logit margin | 0 |
| Baseline batched vs. unbatched | 0.0006714 |
| Intervention batched vs. unbatched, largest across methods | 0.0013428 |
| Online eraser vs. cached-activation eraser implementations | 0 |
| Online edited activation vs. edit of live unaltered activation, largest across methods | 0.000000477 |
| Earlier layers changed by layer-7 intervention | 0 |
| Baseline after hook removal | 0 |
| Cached final-layer readout vs. saved baseline | 0.0053713 |
| Full test forward baseline vs. saved baseline | 0.0018921 |

A revision-pinned reproducibility check was run at layer 7. All per-item behavioral margins matched the main run exactly. `reproducibility_checks.json` records this check and source hashes. All 22,848 per-item records have unique (item, layer, method, seed) keys, finite measurements, and identical matched baselines for a given item.

`probe_compatibility.csv` checks the exported raw weights **with their saved intercepts** on regenerated activations. Their test accuracies match the original results at all 12 layers. Fresh refitting differs slightly: the largest difference from the saved nonrandom same-layer re-probe results is 0.84 percentage points. Environment differences and numerical sensitivity prevent claiming bitwise reproduction of the original probe fits.

## Behavioral results

No-intervention test accuracy: **99.58% (237/238)**. Mean logit margin: **3.673159**. All conditions use these same test examples and their own matched baseline scores.

| Layer | LEACE acc | LEACE margin | Probe-dir acc | Probe-dir margin | Random margin, mean ± seed SD |
|------------|-----------:|-----------:|-----------:|-----------:|-----------:|
| 1 | 99.58% | 3.6556 | 99.58% | 3.6722 | 3.6750 ± 0.0027 |
| 2 | 99.58% | 3.6655 | 99.58% | 3.6734 | 3.6750 ± 0.0025 |
| 3 | 99.58% | 3.6679 | 99.58% | 3.6714 | 3.6761 ± 0.0053 |
| 4 | 99.58% | 3.6632 | 99.58% | 3.6449 | 3.6753 ± 0.0032 |
| 5 | 99.16% | 3.5890 | 99.16% | 3.6110 | 3.6721 ± 0.0041 |
| 6 | 98.32% | 3.4860 | 98.74% | 3.5507 | 3.6726 ± 0.0056 |
| 7 | 89.08% | 1.7881 | 94.96% | 1.9529 | 3.6686 ± 0.0040 |
| 8 | 85.71% | 1.6044 | 91.60% | 1.7344 | 3.6705 ± 0.0031 |
| 9 | 82.77% | 1.4386 | 92.86% | 1.5324 | 3.6716 ± 0.0039 |
| 10 | 78.15% | 0.9757 | 86.55% | 1.1130 | 3.6695 ± 0.0045 |
| 11 | 78.57% | 0.7733 | 92.86% | 1.1312 | 3.6718 ± 0.0025 |
| 12 | 60.92% | 0.2510 | 72.69% | 0.3927 | 3.6715 ± 0.0036 |

Every random seed at every layer retains 99.58% accuracy. Mean random-control margin effects range from −0.080% to +0.123% removed. Random directions are sampled once per seed and reused across layers, following `erasure.random_direction`.

The effect metric is `1 - mean(LD_erased) / mean(LD_none)` (ratio of means, not mean of itemwise ratios). Each comparison uses the baseline for the same items. Positive values indicate reduced good-minus-bad margin.

| Layer | LEACE effect | LEACE 95% cluster interval | Probe-dir effect | Random effect, mean ± seed SD |
|---------------|--------------:|--------------:|--------------:|--------------:|
| 1 | 0.48% | [0.12%, 0.96%] | 0.03% | -0.049% ± 0.072% |
| 4 | 0.27% | [0.12%, 0.42%] | 0.77% | -0.057% ± 0.086% |
| 7 | 51.32% | [45.41%, 58.47%] | 46.83% | 0.123% ± 0.110% |
| 9 | 60.84% | [55.20%, 67.26%] | 58.28% | 0.043% ± 0.106% |
| 12 | 93.17% | [88.56%, 98.15%] | 89.31% | 0.046% ± 0.099% |

Intervals use 2,000 paired bootstrap resamples of whole test noun lemmas, seed 0. Random-method intervals resample examples after averaging seeds within each item; seed SD is reported separately. These are descriptive intervals from seven held-out lemmas, without a multiple-layer significance correction. The figures use cluster intervals for margin effects and seed SD for random accuracy.

## Linear decodability

| Layer | Original probe | Fresh probe after LEACE | Fresh probe after probe-dir | Fresh probe after random, mean |
|---------------|--------------:|--------------:|--------------:|--------------:|
| 1 | 79.83% | 50.00% | 67.23% | 79.83% |
| 2 | 81.51% | 50.00% | 63.87% | 81.85% |
| 3 | 84.45% | 50.00% | 71.43% | 83.95% |
| 4 | 97.06% | 50.00% | 96.22% | 97.06% |
| 5 | 97.90% | 50.00% | 90.76% | 97.90% |
| 6 | 93.70% | 50.00% | 87.82% | 93.61% |
| 7 | 100.00% | 50.00% | 98.74% | 99.92% |
| 8 | 99.58% | 50.00% | 96.64% | 99.58% |
| 9 | 100.00% | 50.00% | 97.06% | 100.00% |
| 10 | 100.00% | 50.00% | 99.16% | 100.00% |
| 11 | 100.00% | 50.00% | 98.74% | 100.00% |
| 12 | 100.00% | 50.00% | 99.58% | 100.00% |

LEACE reaches chance for the tested linear decoding procedure on this held-out template distribution. This is an empirical check, not proof that every possible classifier on held-out data must be at chance. Probe-direction ablation removes the fitted direction but leaves other linearly predictive directions; fresh decoding can remain near perfect.

Supporting online diagnostic (`downstream_reprobe.csv`), LEACE at layer 7:

| Probe layer | Fresh test accuracy |
|-------------|--------------------:|
| 7           |              50.00% |
| 8           |              94.96% |
| 12          |              98.74% |

Later layers may reconstruct number from unedited earlier tokens or transform surviving representations. This diagnostic does not isolate the recovery mechanism. The nonlinear probe results in `results/reprobe_results.csv` also show residual nonlinear decodability after LEACE; MLP results are from the cached-activation analysis.

## Edit magnitudes and interpretation

Both absolute L2 and relative L2 (`||edit|| / ||original||`) are saved per item. These are measured on live model activations, not inferred from cached projections.

| Layer | LEACE mean L2 | Probe-dir mean L2 | Random mean L2 |
|-------|--------------:|------------------:|---------------:|
| 1     |        0.2050 |            0.0511 |         0.2114 |
| 4     |        0.6210 |            0.5064 |         0.2899 |
| 7     |        1.2044 |            1.1555 |         0.3703 |
| 9     |        1.6791 |            1.6946 |         0.3897 |
| 12    |        4.2978 |            3.7369 |         0.5176 |

The late-layer targeted effects are much larger than these random-direction effects, supporting causal relevance under the tested interventions. However, targeted edits usually have larger magnitudes, and LEACE is an oblique projection whereas direction ablations are orthogonal. The controls do not fully separate concept-specific disruption from perturbation severity or collateral representation damage. No norm-matched random-control experiment is claimed.

The results distinguish three observations: (1) number is linearly decodable before erasure; (2) LEACE makes the tested same-layer linear decoder perform at chance; (3) behavioral impact depends strongly on intervention layer. Near-zero early-layer behavioral effects do not show that number is never used: information can survive nonlinearly, remain in earlier tokens, or recover downstream. Conversely, high remaining decodability after probe-direction ablation does not imply unaffected behavior.

## Outputs

All paths below are under `results/interventions/`.

| File | Contents |
|------------------------------------|------------------------------------|
| `baseline_scores.csv` | 238 baseline item scores and IDs |
| `causal_item_scores.csv` | 22,848 rows: 12 layers × 8 conditions/seeds × 238 items; matched baseline/intervened margins, correctness, live edit norms |
| `causal_summary.csv` | 96 seed-level condition summaries; accuracy/margin changes, probe accuracy and cluster intervals |
| `causal_method_summary.csv` | 48 method-level summaries; random seed means and sample SDs |
| `causal_results.csv` | Guide-compatible condition/congruence summaries; missing congruence retained for simple items |
| `reprobe_results.csv` | Fresh same-layer probe results, seed-level random controls, original saved comparison |
| `probe_compatibility.csv` | Exported raw probe/intercept compatibility and fresh unaltered probe accuracy |
| `downstream_reprobe.csv` | Online layer-7 LEACE recovery diagnostic |
| `erasers/layerLL_METHOD_seedS.npz` | CPU float64 mean and low-rank factors; load with `AffineEdit.load()` |
| `validation.json`, `reproducibility_checks.json` | Real-model numerical checks, result integrity and pinned replay |
| `run_metadata.json` | Base Git commit, snapshot revisions, versions, seeds, hashes, device; nested first-stage run metadata |
| `requirements.txt` | Frozen experiment dependencies |
| `requirements_notebook.txt` | Frozen environment including notebook kernel dependencies |
| `figures/fig_causal.{png,pdf}` | Behavioral effects and accuracy across layers |
| `figures/fig_decodability_causal.{png,pdf}` | Original/post-erasure linear decoding and behavioral effect |

## Reproduce

The experiment used Python 3.12.14 and model/tokenizer snapshot `50f5173d932e8e61f858120bcb800b97af589f46`. The original probing run did not record its snapshot; baseline and saved-direction compatibility checks are the evidence linking the runs. MPS/CPU and package differences may produce small numerical changes.

From the repo root:

``` bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r results/interventions/requirements_notebook.txt
.venv/bin/python -m pytest tests/test_interventions.py -q
.venv/bin/python -m src.run_interventions --layers 7 1 2 3 4 5 6 8 9 10 11 12 --revision 50f5173d932e8e61f858120bcb800b97af589f46 --output results/interventions_rerun
```

This validates layer 7 first, fits only the required erasers and fresh checks, and reuses complete template/last caches. BLiMP and subject-position caches are not required for this experiment. If caches are incomplete or have mismatched IDs, the runner stops instead of silently replacing them. Existing result directories are protected against accidental overwrite.

The layer sweep can also be run incrementally:

``` bash
.venv/bin/python -m src.run_interventions --layers 7 1 4 9 12
.venv/bin/python -m src.run_interventions --layers 2 3 5 6 8 10 11 --extend --no-downstream
```

`--extend` accepts only new layers and requires matching model revision, data/direction hashes, package versions, device, seeds, and baseline. To regenerate figures without model inference:

``` bash
.venv/bin/python -m src.intervention_plots --output results/interventions
```

Open notebook 06 with the repo `.venv` kernel to inspect the results. The run cell is commented to avoid accidental re-execution. Numerical checks for the revision-pinned layer-7 replay are recorded in `reproducibility_checks.json`.

## Findings

Forward-pass LEACE and logistic probe-direction ablation were evaluated for grammatical number in Pythia-160M at layers 1–12 at the last prefix token on 238 noun-held-out agreement examples. Five seeded random-direction ablations served as controls. Fresh post-erasure probes reached 50% test accuracy after LEACE at every layer, while behavioral effects were small in early layers and increased substantially from layer 7 onward. At layer 12, LEACE reduced agreement accuracy from 99.58% to 60.92% and removed 93.17% of the mean correct-minus-incorrect logit margin; random controls preserved baseline accuracy. A layer-7 diagnostic showed that linear decodability recovered downstream. These findings support a distinction between linear decodability and causal effects under the tested interventions, subject to residual-information and perturbation-magnitude limitations.
