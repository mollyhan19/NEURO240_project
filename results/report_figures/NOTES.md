# Final-report figures

These are rendering-only versions of saved experimental results for a 6.5-inch-wide, 11-point manuscript. Each PNG is 2,600 pixels wide (400 dpi); paired PDF exports retain vector text. Labels, ticks and legends are at least 9 pt at the intended display width. Original experiment figures remain in their existing directories.

| Manuscript slot | Report figure | Original repository figure(s) | Cohort |
|---|---|---|---|
| 1 | `fig01_setup` | `results/followups/figures/fig_setup` | Schematic; no numerical result |
| 2 | `fig02_decodability_behavior` | `results/interventions/figures/fig_decodability_causal`, `fig_causal`; `results/figures/fig_main` | 238 original test items |
| 3 | `fig03_directional_patching` | `results/mechanism/directional_patching/figures/fig_directional_patching` | 448 strict-pair recipients |
| 4 | `fig04_erasure_failure` | `results/mechanism/erasure_failure/figures/fig_erasure_failure` | 224 matched PP/RC items |
| 5 | `fig05_attention_extension` | `results/mechanism/attention_extension/figures/fig_attention_extension`, `fig_attention_congruence` | 224 PP/RC subset; 238-item results remain in source tables |
| 6A | `fig06a_direction_geometry` | `results/mechanism/geometry/figures/fig_direction_geometry` | 985 train, 238 test; saved H1 static table |
| 6B | `fig06b_head_identification` | `results/mechanism/heads/figures/fig_heads` | 927 train for selection/gaps; 416 validation+test for attention |
| 7 | `fig07_head_validation` | `results/mechanism/head_validation/figures/fig_head_causality`, `fig_individual_heads` | 448 strict-pair recipients |
| 8 | `fig08_head_sources` | `results/mechanism/source_recovery/figures/fig_head_sources` | 224 original PP/RC test items |
| 9 | `fig09_conditioned_heads` | `results/mechanism/source_recovery/figures/fig_conditioned_heads` | 224 original PP/RC test items |
| 10 | `fig10_residual_moments` | `results/mechanism/residual_diagnostics/figures/fig_residual_moments` | 224 original PP/RC test items |
| 11 | Not available | R2 integrated summary remains pending | — |

`manifest.json` records input paths/hashes and output PNG hashes. Selected panels are simplified to avoid duplicating the full experiment figures. Figure 1 is an equation/example schematic rather than the original synthetic two-dimensional demonstration. No model inference or new scientific estimation is performed.

Uncertainty must be read by figure: noun-cluster percentile intervals use saved endpoints; H4 random dashed curves and hatched bands instead show seed mean ± sample SD. R1 and selected conditioned-head summaries are explicitly descriptive without error bars. Legends and captions identify cohorts, metric directions and intervention scope. Random-head controls match layer/count, not edit norm.

```bash
.venv/bin/python -m src.report_figures
```

The final report separately preserves blank sections for R4, R2 and AI Reflection. Historical H1 reproducibility qualifications remain in `results/mechanism/phase1_audit/h1_provenance/NOTES.md`.

## Manuscript evidence and reference records

`manuscript_evidence.csv` traces 57 key reported numbers to exact saved rows, scaling and rounding bounds. `references.json` retains the 18 verified bibliographic entries and primary-source links. Verification of a bibliographic record does not imply that every interpretation in a manuscript is established by that paper.

The native [final report](https://docs.google.com/document/d/1os14gKYbr9uqCTgmUvo6U_dl34gxByhCVFqYgc4z7MY) is 10 pages in the verified layout, with 11 inline figures (6A/6B are separate), 11 pt body text and blank R4, R2 and AI Reflection sections. Figures and captions remain on the same pages. References retain hyperlinks without visible hyperlink styling. Future additions can change pagination.

```bash
.venv/bin/python -m src.validate_report
```
