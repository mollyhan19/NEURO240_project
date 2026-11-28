# Results catalogue

[Verified evidence](mechanism/EVIDENCE.md) summarizes the measured findings. [Validation](mechanism/VALIDATION.md) explains cohort alignment, precision, metrics, controls and reproducibility. [Experimental design](../docs/plan.md) maps the experiment identifiers to their implementations.

| Directory or file | Contents | Evaluation cohort |
|---|---|---|
| `behavior_scores.csv`, `probe_results.csv`, `reprobe_results.csv` | Baseline behavior, logistic probes and cached erasure diagnostics | Original templates and separately identified BLiMP examples |
| `probe_directions_pythia-160m.npz` | Exported logistic weights/bias in raw coordinates | Original train/validation noun splits |
| [interventions](interventions/) | Original causal sweep, erasers, comparisons, dependencies and provenance | 238 template test items |
| [followups](followups/NOTES.md) | Error direction, magnitude controls, collateral effects, layer windows and standalone attention knockout | 238 items; error-direction contrasts use the 224 PP/RC subset |
| [mechanism](mechanism/NOTES.md) | Subject-only erasure, precision compatibility and full-sample joint comparison | 238 items; simple positions overlap |
| [mechanism/non_simple](mechanism/non_simple/) | Primary joint erasure, matched single-position comparators, recovery and factorial analysis | 224 PP/RC items; 927 train and 192 validation |
| [mechanism/all_tokens](mechanism/all_tokens/NOTES.md) | Training-supported position-specific all-token erasure and linear/nonlinear diagnostics | 223 PP/RC items; 904 train and 191 validation |
| [mechanism/patching](mechanism/patching/NOTES.md) | Strict bidirectional whole-state replacement and same-number lexical controls | 448 PP/RC recipients; 28 simple recipients are separate checks |
| [mechanism/recovery_attention](mechanism/recovery_attention/NOTES.md) | LEACE × downstream last-query attention knockout | 224 PP/RC items, with existing PP/RC train-fitted erasers |
| [mechanism/directional_patching](mechanism/directional_patching/NOTES.md) | Original probe coordinate, complementary coordinate and norm-matched random patches | Same 448 PP/RC recipients as full patching |

## File conventions

- CSVs retain item/case identifiers, matched margins, correctness, controls and uncertainty where supported. Random seeds are summarized within item before noun-cluster uncertainty.
- `NOTES.md` files describe methods, results, limitations and reproduction commands. Figures are paired PNG/PDF exports; figure cohorts and units remain explicit.
- `erasers/` contains reusable training-fitted affine maps. NPZ probe weights are raw-coordinate coefficients, not standardized online activations.
- JSON metadata retain checkpoint/repository identifiers, seeds, dependencies and archived execution hashes. Scientific version provenance is retained independently of current source formatting.
- `source_provenance.json` identifies documented source variants whose executable AST matches archived code after excluding comments/docstrings. It does not replace archived byte hashes or claim exact original fit reconstruction.

Large activation arrays are stored in the ignored `acts/` directory. Paths are relative to the repository or configured in `config.yaml`; environment directories and transient caches are not deliverables. See the experiment-specific notes for input dependencies before running a new agreement analysis.
