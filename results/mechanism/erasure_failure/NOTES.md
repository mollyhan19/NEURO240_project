# Erasure failure analysis by attractor congruence

Code: `src/erasure_failure.py`. Tests: `tests/test_erasure_failure.py`.

## Summary

| Question | Finding |
|---|---|
| Do saved results cover both congruence groups? | Yes: 224 PP/RC test items, 112 congruent and 112 incongruent, at both positions and every layer 0–12. |
| Is coverage balanced within structures and subject number? | Each PP/RC × congruence × subject-number cell contains 28 items from the same seven held-out noun lemmas. |
| Does subject erasure affect incongruent sentences more? | At layer 1: accuracy 68.75% incongruent versus 83.93% congruent; mean margin +0.585 versus +1.731 logits. |
| Does late last-token erasure favor the attractor? | At layer 12: incongruent accuracy 41.07%, mean margin −0.328 logits; congruent accuracy 75.00%, margin +0.680. |
| Are failures uniformly near-indifference? | No. The item distributions include negative, near-zero and positive margins. At layer 12, 58.93% of incongruent last-token margins are negative; 21.43% have absolute margin ≤ 0.25 logits (overlapping categories). |
| Are new model runs needed? | No: all figures and tables use saved per-item scores. |

## Cohort and source verification

The primary source is `results/mechanism/non_simple/joint_item_scores.csv`, filtered to single-position `subj` and `last` LEACE. This file contains the E2a single-position comparators, fitted separately on the same PP/RC training cohort using unquantized float32 activations and float64 fitting statistics. Both positions have identical held-out items and per-item baselines. These results must not be numerically substituted for the older full-template-fit E1 results.

`coverage.csv` verifies eight balanced cells (28 items each). Every position × layer contains all 224 test IDs, with no duplicates. Labels, noun lemmas, structure and subject number are checked against `data/agreement_template.jsonl`; congruence is checked against subject and attractor number. All margins are finite and correctness agrees with margin sign. The 14 simple test sentences have no attractor and are excluded, rather than treated as congruent.

The older `results/mechanism/subject_item_scores.csv` also covers both positions, all 13 layers and both congruence groups. In contrast, LEACE entries in `results/followups/sweep_item_scores.csv` cover only layer 0. The latter file alone is insufficient for this analysis.

## Methods and interpretation

- Signed margin: logit(subject-correct verb) − logit(other-number verb). Positive favors subject agreement. On incongruent items, a negative margin favors the attractor-number verb. Congruent items cannot distinguish subject-following from attractor-following.
- Accuracy: fraction with positive margin. These are comparisons between the two candidate verbs, not a measure of total vocabulary probability or generated text.
- Layer 0 is the embedding representation; layer L is block L−1 output, before final LayerNorm. Both interventions edit their designated token at one layer, during the forward pass.
- Curves show all layers. Distribution panels show layers 1, 7 and 12, chosen to represent early, transition and final layers, not selected for statistical significance. Empirical cumulative distributions retain all individual margins without density-smoothing assumptions.
- Bands and table intervals are paired noun-lemma bootstrap percentile intervals: 5,000 draws, seed 0, resampling all items from each sampled lemma together. Seven clusters make these descriptive uncertainty summaries. They are pointwise, not simultaneous intervals or population-level guarantees.
- Absolute margins ≤ 0.25 and ≤ 0.50 logits are reported as descriptive near-zero bins; neither threshold establishes blind guessing. For two-verb conditional probabilities, the ±0.25 interval corresponds approximately to a 0.438–0.562 preference for the correct verb. Mean zero alone can also arise from opposing confident preferences.

## Results

Primary PP/RC cohort; accuracy in percent, mean signed margin in logits:

| Position | Layer | Congruent accuracy | Incongruent accuracy | Congruent margin | Incongruent margin |
|---|---:|---:|---:|---:|---:|
| Subject | 1 | 83.93 | 68.75 | 1.731 | 0.585 |
| Subject | 7 | 99.11 | 98.21 | 3.441 | 2.425 |
| Subject | 12 | 100.00 | 99.11 | 4.071 | 3.112 |
| Last | 1 | 100.00 | 99.11 | 4.072 | 3.117 |
| Last | 7 | 91.07 | 81.25 | 1.905 | 1.179 |
| Last | 12 | 75.00 | 41.07 | 0.680 | −0.328 |

The matched unedited baseline is 100% / 99.11% accurate for congruent / incongruent items, with margins 4.071 / 3.112 logits. The aggregate negative incongruent margin under layer-12 last-token erasure has a descriptive 95% interval [−0.595, −0.101]. The result is consistent with an attractor-number preference in many edited examples, rather than uniform indifference, but does not identify the mechanism generating that preference.

The direction is similar across structures: at that layer, PP incongruent accuracy is 39.29%, mean margin −0.443 [−0.798, −0.193]; RC accuracy is 42.86%, mean margin −0.213 [−0.537, 0.111]. The RC mean interval includes zero. Congruent means remain positive in both structures. Early subject erasure also produces more errors on incongruent than congruent items, but its pooled layer-1 incongruent mean remains positive; it should not be described as a uniform switch to the attractor.

`e1_sensitivity.csv` compares the identical held-out IDs with the older E1 full-template-fit results. The largest congruence-cell mean-margin difference across positions/layers is 0.122 logits and the largest accuracy difference is 2.68 percentage points. This comparison changes fitting cohort as well as precision and artifacts; it is not an isolated precision test. E1 and E2a are kept separate throughout.

## Figures

![Erasure failure by position and congruence](figures/fig_erasure_failure.png)

*Subject-token (left) and last-token (right) LEACE on the same 224 PP/RC items. Panels a–b show agreement accuracy; c–d show signed verb margins. Blue: congruent; orange: incongruent (112 items each). Dotted horizontal lines in a–d show the corresponding matched unedited baseline; gray dashed lines mark 50% accuracy or zero margin. Shading is the pointwise 95% noun-lemma bootstrap interval. Panels e–f show empirical item-margin distributions at layers 1, 7 and 12; the vertical gray band marks ±0.25 logits. Negative margins favor the incorrect verb, which matches the attractor only in incongruent sentences. Layer 0 is embeddings; layer L is block L−1 output.*

![Structure-specific signed margins](figures/fig_erasure_failure_structures.png)

*The same signed-margin analysis separated into PP and RC sentences; 56 items per structure/congruence cell. Conventions and intervals match the main figure.*

## Reproduction and files

From the repository root:

```bash
.venv/bin/python -m src.erasure_failure
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_erasure_failure.py
```

Only NumPy, pandas and Matplotlib are needed; no model download or activation extraction is performed. Use `--output <directory>` for a separate output location. `metadata.json` records input and runner hashes, source commit, bootstrap settings and fitting provenance.

- `item_scores.csv`: primary single-position PP/RC rows with original identifiers and matched baselines.
- `coverage.csv`: structure × congruence × subject-number coverage.
- `summary.csv`: all-layer pooled and structure-specific metrics with bootstrap intervals, including paired baseline changes and near-zero-bin sensitivity.
- `e1_sensitivity.csv`: same-ID comparison with the older full-template-fit experiment.
- `figures/`: PNG and PDF versions of the main and structure-specific figures.
