# R1: residual information after LEACE

## Summary

Layer-7 last-token LEACE equalizes the **training** class means to numerical precision. Held-out class means remain different, and differences in within-class variance and activation norms also remain. These descriptive moments do not determine which residual signal drives downstream decoding.

| Condition | Layer | Held-out mean gap / within-class RMS | Variance difference (%) | Mean-norm difference (%) |
|---|---|---|---|---|
| clean | 7 | 0.2683 | +0.468 | +0.153 |
| clean | 8 | 0.2438 | -1.818 | +0.656 |
| clean | 12 | 0.3637 | -7.297 | +0.651 |
| attention_only | 8 | 0.2020 | +0.610 | -0.407 |
| attention_only | 12 | 0.3301 | -3.752 | -0.602 |
| leace | 7 | 0.1366 | +0.344 | -0.584 |
| leace | 8 | 0.1452 | -0.401 | +0.537 |
| leace | 12 | 0.1887 | -4.682 | -0.832 |
| leace_attention_block | 8 | 0.1256 | +2.259 | +0.109 |
| leace_attention_block | 12 | 0.1474 | -1.659 | -0.982 |

The layer-7 training mean-gap L2 norm is **9.68e-06**, or **8.49e-07** relative to within-class RMS. For comparison, the clean training mean gap is 2.683. The held-out layer-7 gap decreases from 3.034 clean to 1.545 after erasure (approximately 49.1% reduction), rather than becoming zero. These norms describe raw residual coordinates, not verb logits or classification accuracies.

## Methods

- **Inputs:** existing `source_recovery_float32` caches from the conditioned-head experiment; no new language-model forward passes or probe fits. Model revision: `50f5173d932e8e61f858120bcb800b97af589f46`. All representations are the final real prefix token, with raw block outputs before final LayerNorm.
- **Cohort:** original PP/RC split, 927 training, 192 validation and 224 test items (112 singular, 112 plural); seven held-out test noun lemmas. All four cached conditions have exactly matched item IDs and order. Train, validation and test moments are reported separately; PP and RC are additionally reported separately in `summary.csv`.
- **Conditions:** clean; attention block alone; layer-7 LEACE alone; and LEACE plus subsequent attention block. The block prevents the **last query** in every head in blocks 8–12 from attending to every earlier key, including BOS. Self attention remains available. Other queries are not blocked. Erasure was fitted only on unquantized training activations.
- **Timing:** layer L means output of block L−1. Immediate layer-7 states are exactly identical with and without the later attention intervention, for both clean and erased conditions. Layer 7 is therefore measured once per erasure state; later comparisons use layers 8 and 12.
- **Precision:** float32 source states; means, variances and norms computed in float64. Item-ID uniqueness/coverage, array shape `[1343, 768]`, finiteness, split counts, noun separation and immediate-state identity are checked.

For class c, let μ_c be its sample mean and V_c the trace of its within-class covariance using **ddof=0**. The standardized mean gap is `||μ_1 − μ_0|| / sqrt((V_1 + V_0)/2)`. It measures separation relative to total within-class radial dispersion; it is neither Cohen’s d nor a probe score. Relative variance difference is `(V_1 − V_0)/mean(V_1,V_0)`. Relative norm difference uses the same contrast on the class means of `||x||₂`. Positive signed differences mean larger values for plural. Full class means and diagonal variances are exported. Diagonal-variance L1 difference is also reported; matching covariance traces would not establish matching covariance matrices.

## Interpretation and limitations

The almost-zero training gap is consistent with the fitted LEACE constraint. It does **not** enforce equal means for unseen noun lemmas. The nonzero held-out mean gap leaves weak/generalization-dependent linear signal as a possible explanation; its magnitude alone does not establish that a train-fitted probe can exploit it. Finite-sample high-dimensional mean norms are positively biased, so a nonzero empirical norm is not a statistical test of population separation. No significance threshold or confidence interval is assigned to these descriptive moments.

Variance and norm differences provide possible nonlinear features, but are not evidence that a particular LayerNorm or MLP actually converts them into number information. The two explanations can coexist. Trace variance is a coarse scalar summary and excludes covariance orientation and higher moments. Mean norm depends on the residual-stream origin and common activation components. Layer-12 states have much larger norms than earlier states; scale-normalized results and exported class moments should accompany raw norms.

At layer 7 the relative norm contrast varies across noun lemmas, including both signs; `lemma_norm_contrasts.csv` retains this heterogeneity. The small noun sample and repeated templates constrain generalization. The figure reports descriptive sample quantities without inferential error bars.

Under LEACE alone, the held-out standardized gap changes from 0.1366 at L7 to 0.1452 at L8 and 0.1887 at L12; with later attention blocked it is 0.1256 at L8 and 0.1474 at L12. Persistent downstream moments under blocked reads are compatible with residual local information and transformations, but do not identify a recovery mechanism. Existing [condition-matched recovery probes](../source_recovery/NOTES.md) separately show substantial final-layer decoding; those metrics must not be equated with these moment summaries. This cohort and eraser differ from H1’s original full-template cache-fitted recovery experiment.

## Figure

![Residual moments after layer-7 LEACE](figures/fig_residual_moments.png)

**Figure.** Held-out PP/RC class moments in clean, attention-block-only, LEACE-only and joint conditions. Left: normalized class-mean separation. Middle: plural-minus-singular within-class covariance-trace contrast. Right: corresponding mean activation-norm contrast. Signed contrasts are divided by the average of the two class values. All quantities are descriptive. Blocked conditions begin at layer 8 because their layer-7 state is identical to the corresponding unblocked state. Lines connect sampled layers, not measurements at intervening layers.

## Outputs and reproduction

- `summary.csv`: split- and structure-specific moments.
- `class_moments.npz`: aggregate 768-dimensional class means and diagonal variances; no item-level activation matrix.
- `item_norms.csv`: scalar norms with item IDs, labels, noun lemma and split.
- `lemma_norm_contrasts.csv`: held-out noun-specific norm contrasts.
- `metadata.json`: dataset, cache, manifest and runner hashes, precision, package versions and source revision.
- `figures/fig_residual_moments.png` / `.pdf`: three-panel summary.

From the repository root:

```bash
.venv/bin/python -m src.residual_diagnostics
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_residual_diagnostics.py
```

The runner uses NumPy, pandas and Matplotlib. It requires the four ignored local files `acts/pythia-160m/source_recovery_float32/L7_none_erased{0,1}_prior{0,1}.npz` and their manifest, plus `data/agreement_template.jsonl`. Cache generation is documented in the [source/recovery analysis](../source_recovery/NOTES.md). The saved tables and aggregate moments remain usable without these caches. Cache hashes preserve exact input identity; a source commit alone does not identify uncommitted execution variants.
