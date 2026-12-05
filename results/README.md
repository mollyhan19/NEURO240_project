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
| [mechanism/geometry](mechanism/geometry/NOTES.md) | H1: number-direction geometry across positions and layers; direction after layer-7 erasure | Directions fit on train; transfer scored on held-out (val + test) items |
| [mechanism/heads](mechanism/heads/NOTES.md) | H2/H3: per-head number written into the last token and the tokens each head reads | PP/RC; 927 train, 416 held-out (val + test) |
| [mechanism/tokenization](mechanism/tokenization/NOTES.md) | P1: multi-token noun audit; probe and headline-result robustness | All templates; 69 affected items (7 test) |
| [mechanism/figure_inventory](mechanism/figure_inventory/NOTES.md) | F3: interim-report numbers mapped to figures; two new figures | Reuses the E5 and E6 cohorts |

## Story map

Which results carry the argument, which are controls, and which are kept only for reproducibility. Paths are under `results/`. Figure choices for slides are tracked in [figure_inventory](mechanism/figure_inventory/NOTES.md).

### Core story (slides and main text)

| Question | Answer in one line | Figures | Notes |
|---|---|---|---|
| Is number decodable, and is it used? | Decodable at every layer; erasing it at the last token only hurts agreement from layer 7 on | `figures/fig_main.png` (a–b), `interventions/figures/fig_decodability_causal.png`, `interventions/figures/fig_causal.png` | [archived E1 write-up](../docs/interventions_results.md) |
| Does erased number come back? | Yes, within one layer, in the original direction at reduced strength | `followups/figures/fig_recovery_heatmap.png`, `mechanism/geometry/figures/fig_direction_summary.png`, `fig_direction_geometry.png` | [followups](followups/NOTES.md), [geometry](mechanism/geometry/NOTES.md) |
| Where does the model read number from? | Subject token early (layers 1–6), last token from layer 7; both together matter most | `mechanism/figures/fig_subject.png`, `mechanism/non_simple/figures/fig_joint.png`, `mechanism/all_tokens/figures/fig_all_tokens.png`, `mechanism/patching/figures/fig_patching.png` | [subject](mechanism/NOTES.md), [all_tokens](mechanism/all_tokens/NOTES.md), [patching](mechanism/patching/NOTES.md) |
| How does it reach the verb? | Attention from the last token to the subject, mostly head L7H4; the probe direction carries most of the causal effect | `followups/figures/fig_attention_knockout.png`, `mechanism/recovery_attention/figures/fig_recovery_attention.png`, `mechanism/heads/figures/fig_heads.png`, `mechanism/directional_patching/figures/fig_directional_patching.png` | [recovery_attention](mechanism/recovery_attention/NOTES.md), [heads](mechanism/heads/NOTES.md), [directional_patching](mechanism/directional_patching/NOTES.md) |

### Controls and robustness (appendix)

- Edit size and side effects: `followups/figures/fig_norm_matched.png`, `fig_collateral.png`, `fig_error_direction.png`.
- Erasure windows (E3): `followups/figures/fig_windows.png`.
- Joint erasure detail: `mechanism/non_simple/figures/fig_factorial.png`, `fig_joint_recovery.png`.
- Per-position probes after erasure: `mechanism/all_tokens/figures/fig_position_erasure.png`.
- Patching by structure: `mechanism/patching/figures/fig_patching_conditions.png`.
- New figures for interim numbers: `mechanism/figure_inventory/figures/fig_recovery_decoding.png`, `fig_directional_asymmetry.png`.
- Robustness: [tokenization](mechanism/tokenization/NOTES.md) (multi-token nouns), precision checks in [subject notes](mechanism/NOTES.md#precision-check).
- Setup diagram: `followups/figures/fig_setup.png` (interim Fig. 1).

### Kept for reproducibility, do not cite

- `mechanism/figures/fig_joint.png`, `fig_joint_recovery.png` and the `joint_*` files at the top of `mechanism/`: all 238 items, including simple sentences where the subject is the last token. Use the `non_simple` versions instead.
- `mechanism/precision_*`, `subject_precision.csv`: fitting-precision compatibility checks.
- `followups/figures/fig_attention.png`: panel c repeats `fig_attention_knockout.png`.
- `erasers/` folders: fitted maps reused by later runs.
- `source_provenance.json`, `mechanism/evidence_summary.csv`, `mechanism/evidence_validation.json`: audit records from `src/validate_evidence.py`.

Do not move or rename result files: `src/validate_evidence.py` and later runners read them by path.

## File conventions

- CSVs retain item/case identifiers, matched margins, correctness, controls and uncertainty where supported. Random seeds are summarized within item before noun-cluster uncertainty.
- `NOTES.md` files describe methods, results, limitations and reproduction commands. Figures are paired PNG/PDF exports; figure cohorts and units remain explicit.
- `erasers/` contains reusable training-fitted affine maps. NPZ probe weights are raw-coordinate coefficients, not standardized online activations.
- JSON metadata retain checkpoint/repository identifiers, seeds, dependencies and archived execution hashes. Scientific version provenance is retained independently of current source formatting.
- `source_provenance.json` identifies documented source variants whose executable AST matches archived code after excluding comments/docstrings. It does not replace archived byte hashes or claim exact original fit reconstruction.

Large activation arrays are stored in the ignored `acts/` directory. Paths are relative to the repository or configured in `config.yaml`; environment directories and transient caches are not deliverables. See the experiment-specific notes for input dependencies before running a new agreement analysis.
