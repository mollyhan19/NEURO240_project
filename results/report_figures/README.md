# Report figures

The numbered PNG/PDF collection is available in [main_report](main_report/README.md).

The [report](../../docs/report.md) contains ten main figures. Export filenames identify their source analyses rather than manuscript numbering. [Supplementary results](../../docs/supplementary_results.md) retain additional geometry, residual-moment, and control panels.

| Figure | PNG (PDF counterpart at the same path) | Cohort |
|---|---|---|
| 1 | `fig01_setup.png` | Schematic |
| 2 | `../mechanism/unified_summary/figures/fig_unified_summary.png` | Separate 238/224/448 panels |
| 3 | `fig03_directional_patching.png` | 448 strict recipients |
| 4 | `fig04_erasure_failure.png` | 224 PP/RC |
| 5 | `fig05_attention_extension.png` | 224 PP/RC |
| 6 | `fig07_head_validation.png` | 448 strict recipients |
| 7 | `fig08_head_sources.png` | 224 PP/RC |
| 8 | `fig_recovery_geometry.png` | Original 238 items, original cache-fitted eraser |
| 9 | `fig_conditioned_recovery.png` | 224 PP/RC, full-precision eraser |
| 10 | `../mechanism/recovered_patching/figures/fig_recovered_patching.png` | 448 recipients, LEACE-only references |

The 6.5-inch canvases retain 9 pt axis/legend text (8.5 pt in compact recovery legends/annotations). Captions identify cohorts, paired references, and uncertainty. Source-contribution intervals are 95% noun-cluster intervals from 2,000 draws. Recovery geometry and combined-condition accuracy panels are descriptive, without inferential intervals. Geometry excludes near-zero layer-7 and high-norm-sensitive layer-12 class-mean directions; its decoding panel retains layers 7–12.

```bash
MPLCONFIGDIR=/tmp/neuro240_mpl .venv/bin/python -m src.report_figures --output /tmp/neuro240_report_figures
MPLCONFIGDIR=/tmp/neuro240_mpl .venv/bin/python -m src.report_recovery_figures --output /tmp/neuro240_recovery_figures
.venv/bin/python -m src.unified_summary --output /tmp/neuro240_summary
.venv/bin/python -m src.recovered_patching_figures --results results/mechanism/recovered_patching --output /tmp/neuro240_recovered_figures
.venv/bin/python -m src.validate_report
```

All plotting reads saved data without model inference. `manifest.json` and `recovery_panels_manifest.json` record source/output identities. Historical analysis figures and CSVs remain separate from these report renderings.
