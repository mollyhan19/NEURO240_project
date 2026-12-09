# R2: unified evidence summary

## Summary

This synthesis connects linear accessibility, position-specific LEACE sensitivity, full/directional patching and train-selected head interventions. It uses saved results only, with no language-model inference or new probe fitting. The panels retain separate cohorts and units; no cross-panel causal fraction is computed.

| Panel | Question | Saved source | Cohort / metric |
|---|---|---|---|
| A | Where is number linearly readable? | `results/probe_results.csv` | 238 original templates; probe accuracy (%) |
| B | Where does erasure affect behavior? | `results/mechanism/non_simple/joint_item_scores.csv` | 224 original PP/RC; paired margin loss (logits) |
| C | Where can replacement control behavior? | `results/mechanism/directional_patching/directional_summary.csv` | 448 strict-pair recipients; full/probe margin loss (logits) |
| D | Which selected heads have causal effects? | `results/mechanism/head_validation/summary.csv`; training order from `results/mechanism/heads/head_scores.csv` | 448 strict-pair recipients; head patch / mean-ablation margin loss (logits) |

## Methods and interpretation

Panel B selects only `erasure=leace`, `position=subj/last`, checks unique item/layer keys and exactly matched baseline margins across cells, and computes baseline minus edited margins. Its 5,000-draw bootstrap samples seven noun clusters with replacement, retaining all items in each sampled cluster and calculating the item-weighted mean. Panels C/D retain their saved estimates and uncertainty without pooling recipients across experiments. Full-state C estimates are the full-patching results incorporated into E6; directional estimates use raw logistic coefficients. D uses the six candidates fixed from training projection gaps, not test behavioral ranking.

The figure juxtaposes evidence rather than estimating a single common causal parameter. A contains simple sentences; B excludes them; C/D are constructed strict pairs. Confidence intervals are descriptive with only seven noun clusters. No new A intervals are estimated. Source experiment controls and interpretation limits still apply. In particular, a final-layer subject edit cannot affect a distinct last token through downstream attention, and large patch effects do not establish a unique number circuit.

## Files and reproduction

- `figures/fig_unified_summary.png`: 2,600 × 2,400 pixels, 400 dpi.
- `figures/fig_unified_summary.pdf`: vector PDF; intended width 6.5 inches with 9 pt labels.
- [Figure caption](caption.md): standalone manuscript caption.
- `evidence.csv`: every plotted point, panel, cohort, position/head, layer, method, units and interval endpoints.
- `erasure_summary.csv`: B's newly aggregated saved-item results.
- `manifest.json`: source/script/output SHA-256 hashes and bootstrap settings.
- `src/unified_summary.py`: reproducible rendering and aggregation script.

```bash
MPLCONFIGDIR=/tmp/neuro240_mpl .venv/bin/python -m src.unified_summary
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_unified_summary.py
```

Use `--output <directory>` for an independent render. See the existing experiment-specific notes for control conditions and cohort construction. The original experimental outputs are retained at their established paths.
