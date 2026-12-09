# Results catalogue

Each experiment retains its own cohort, matched baseline and condition definitions. Read the [report](../docs/report.md), [supplementary results](../docs/supplementary_results.md) and [reproduction guide](../docs/reproducibility.md) before combining outputs.

| Files or directory | Contents | Cohort |
|---|---|---|
| `behavior_scores.csv`, `probe_results.csv`, `reprobe_results.csv` | Baseline behavior, original logistic probes and cached erasure checks | Original templates; separately identified BLiMP examples |
| `probe_directions_pythia-160m.npz` | Raw-coordinate logistic weights and intercepts | Training/validation noun splits |
| `interventions/` | Single-position causal sweep, erasers and environment | 238 test templates |
| [followups](followups/NOTES.md) | Magnitude controls, layer windows, standalone attention and collateral metrics | Original templates; labeled subsets |
| [mechanism](mechanism/NOTES.md) | Subject erasure, precision and full-cohort joint comparison | 238 original items |
| `mechanism/non_simple/` | Matched subject/last/joint erasure and factorial contrasts | 224 PP/RC |
| [all_tokens](mechanism/all_tokens/NOTES.md) | Role-frame all-token erasure and position-wise decoding | 223 supported PP/RC |
| [patching](mechanism/patching/NOTES.md) | Strict pairs, donor pool, full replacement and same-number controls | 448 PP/RC recipients |
| [directional_patching](mechanism/directional_patching/NOTES.md) | Original probe/complement/random replacements | 448 PP/RC recipients |
| [erasure_failure](mechanism/erasure_failure/NOTES.md) | Congruence-specific accuracy, margins and distributions | 224 PP/RC |
| [attention_extension](mechanism/attention_extension/NOTES.md) | Crossed query/block-scope masks and per-item behavior | 238 templates; explicit 224 PP/RC subset |
| [geometry](mechanism/geometry/NOTES.md) | Logistic/class-mean geometry and transfer | 985 training; 238 test |
| [heads](mechanism/heads/NOTES.md) | Training/exploratory head projections and attention | 927 train; 416 validation+test |
| [head_validation](mechanism/head_validation/NOTES.md) | Individual/top-k head patching and mean ablation | 448 PP/RC recipients |
| [source_recovery](mechanism/source_recovery/NOTES.md) | Source-specific knockouts and conditioned heads | 224 PP/RC |
| [recovery_attention](mechanism/recovery_attention/NOTES.md) | LEACE and subsequent last-query attention masks | 224 PP/RC |
| [residual_diagnostics](mechanism/residual_diagnostics/NOTES.md) | Class means, within-class variance and norms | Original PP/RC splits |
| [recovered_patching](mechanism/recovered_patching/NOTES.md) | Condition-matched recovered logistic/class-mean replacements | 448 strict recipients; LEACE-only references |
| [unified_summary](mechanism/unified_summary/NOTES.md) | Synthesized figure and point-level source mapping | Separate 238/224/448 panels |
| [tokenization](mechanism/tokenization/NOTES.md) | Token spans and exclusion robustness | All templates; seven affected test items |
| [report_figures](report_figures/README.md) | Main/supplementary report exports and numerical source mapping | Explicit per figure |

## File conventions

CSV rows retain item/case IDs, condition, layer, matched margins, correctness, controls and uncertainty where supported. NPZ files contain raw probe directions, training-fitted affine maps or documented aggregate states. JSON metadata record model/source identities, seeds, dtype and package versions. PNG/PDF pairs are scientific figures; their plotting scripts use saved results. Validation records and provenance support reproducibility and should not be interpreted as new experimental observations.

Primary numerical files retain stable paths used by the runners. Large activation arrays are ignored under `acts/` and must be generated or obtained separately. The [source identity manifest](source_provenance.json) distinguishes executable code from verified documentation/rendering variants.
