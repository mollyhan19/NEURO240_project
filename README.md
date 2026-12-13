# Decodable vs. Used

**Does a linear probe find what a language model actually relies on?**

This project studies grammatical-number agreement in frozen Pythia-160M. It compares linear decoding with position-specific erasure, bidirectional full/directional activation patching, attention knockout, train-selected head interventions and condition-matched recovered-direction patching.

## Read the study

- [Final report (PDF)](docs/final_report.pdf): the submitted NeurIPS-format report.
- [Report (Markdown)](docs/report.md): the same text, with figures linked to their saved sources.
- [Supplementary results](docs/supplementary_results.md): supporting figures and additional controls.
- [Reproduction guide](docs/reproducibility.md): environment, inputs, cache requirements and commands.
- [Results catalogue](results/README.md): saved data, fitted maps, probe weights, metrics and execution metadata.
- [Research scope and future directions](docs/plan.md).

## Repository structure

| Location | Contents |
|---|---|
| `data/` | Controlled templates and retained BLiMP examples, with [schema and sources](data/README.md) |
| `src/` | Dataset generation, extraction, probing, erasure, intervention runners, plotting and validation |
| `notebooks/` | Dataset/probe/intervention workflows |
| `results/` | Per-item scores, summaries, weights, erasers, figures and reproducibility metadata |
| `docs/` | Final report (PDF and Markdown), supplementary evidence, methods and reproduction instructions |
| `tests/` | Lightweight tests for algebra, targeting, alignment and path isolation |
| `config.yaml` | Dataset, model and local cache settings |

## Source files

Run every module from the repository root, e.g. `.venv/bin/python -m src.run_patching`. Each runner's `--help` lists its options. Runners marked *model* need Pythia-160M and the local activation caches; the rest read saved results only. Section numbers refer to the [final report](docs/final_report.pdf).

**Shared library** (imported by the runners, not run directly)

| File | Purpose |
|---|---|
| `config.py` | Loads `config.yaml` and resolves the activation-cache folder |
| `data.py` | Builds the controlled agreement templates and loads the BLiMP agreement subsets |
| `scoring.py` | Model loading, prefix encoding and correct-minus-incorrect verb-margin scoring |
| `activations.py` | Caches and loads residual activations (`acts_path`, `load_acts`) |
| `probing.py` | Logistic probes, Hewitt & Liang control tasks and re-probing after erasure |
| `erasure.py` | Directional ablation and LEACE erasers on cached activations |
| `interventions.py` | Forward-pass erasure hooks at selected prefix tokens |
| `patching.py` | Strict singular/plural minimal pairs and whole-state activation replacement |
| `mechanisms.py` | Attention masks and directional/complementary patch components |
| `head_interventions.py` | Last-token edits to individual attention heads before the output projection |
| `source_heads.py` | Head-specific source masks for L7H4 source knockout |
| `token_roles.py` | Role- and subtoken-aligned positions for all-token erasure |
| `plots.py` | Shared layer-wise plotting style |

**Experiment runners**

| File | What it runs | Report |
|---|---|---|
| `run_interventions.py` | *Model.* Original last-token erasure (LEACE, probe direction, random controls) | §4.1 |
| `run_subject.py` | *Model.* Subject-position LEACE with matched last-token comparison | §4.1 |
| `run_joint.py` | *Model.* Full-precision subject/last/joint erasure and downstream recovery | §4.2, §4.8 |
| `factorial.py` | 2 × 2 joint-erasure interaction from saved scores | §4.2 |
| `run_all_tokens.py` | *Model.* All-token LEACE, conditional probes and recovery | §4.2, §4.10 |
| `run_patching.py` | *Model.* Bidirectional full-state patching with same-number donors | §4.3 |
| `run_directional_patching.py` | *Model.* Probe-coordinate and complementary patching with norm-matched controls | §4.3 |
| `erasure_failure.py` | Erasure effects split by attractor congruence | §4.4 |
| `run_attention_extension.py` | *Model.* Query-scope × layer-scope subject-key knockout | §4.5 |
| `run_geometry.py` | *Model.* Subject vs. last-token number directions across layers | §4.6 |
| `run_heads.py` | *Model.* Per-head projections onto the number direction and attention targets | §4.6 |
| `run_head_validation.py` | *Model.* Train-selected head patching and mean ablation | §4.6 |
| `run_source_recovery.py` | *Model.* L7H4 source knockout and LEACE-conditioned head ablation | §4.7, §4.9 |
| `run_recovery_attention.py` | *Model.* LEACE × downstream attention knockout with fresh recovery probes | §4.9 |
| `residual_diagnostics.py` | Residual class moments after erasure | §4.10 |
| `run_recovered_patching.py` | *Model.* Condition-matched recovered-direction patching | §4.11 |
| `recovered_patching_rerun.py` | Explicit result/cache paths for rerunning the recovered-patching experiment | §4.11 |
| `run_tokenization.py` | Tokenization audit and multi-token-noun robustness | §5.5 |
| `run_followups.py` | *Model.* Additional last-token follow-ups (`python -m src.run_followups <task>`) | Supplementary |
| `benchmark_recovery.py` | Environment and LEACE throughput check | — |

**Figures**

| File | Output |
|---|---|
| `setup_figure.py` | Earlier version of the setup schematic |
| `unified_summary.py` | Figure 2 (integrated summary) |
| `report_figures.py` | Figures 1 and 3–6, Appendix Figure A1 |
| `report_recovery_figures.py` | Appendix Figures A2–A3 (recovery geometry, conditioned recovery) |
| `recovered_patching_figures.py` | Figure 7 (recovered-direction patching) |
| `intervention_plots.py` | Intervention figures from the earlier report stages |
| `fig_inventory.py` | Figures for interim-report numbers |

**Validation and audits** (no model inference)

| File | Checks |
|---|---|
| `validate_report.py` | Every numeric claim, figure input and reference in the report against saved results |
| `validate_evidence.py` | Consistency of saved agreement experiments |
| `validate_phase1.py` | Saved scores, directions and figures from the head/erasure analyses |
| `validate_recovered_patching.py` | Completed recovered-patching outputs and caches |
| `audit_h1_cache.py` | Provenance and sensitivity audit of the direction-geometry analysis |
| `h1_original_cache_check.py` | Replays the direction-geometry checks on the original activation cache |

Notebooks `01`–`06` walk through dataset/behavior, activation extraction, probing, re-probing after erasure, figures and interventions. `tests/` holds one test file per runner family.

## Quick start

Use Python 3.12 and run from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q -p no:cacheprovider tests
.venv/bin/python -m src.validate_report
```

Tests do not download or execute Pythia. Some deeper saved-evidence checks require the ignored activation caches; see the reproduction guide rather than assuming that a clone supplies them.

## Experimental conventions

Model and tokenizer revision: `50f5173d932e8e61f858120bcb800b97af589f46` of `EleutherAI/pythia-160m`. Inputs are BOS plus the prefix without its target verb. Layer 0 is embeddings; layer L is output of block index L−1 before final LayerNorm. Subject is the final subject subtoken; last is the final real prefix token, located with the attention mask.

The original noun-held-out split has 985/204/238 train/validation/test items (29/6/7 subject lemmas). Matched PP/RC tests use 224 items, supported all-token tests 223, and strict patching 448 generated recipients. These cohorts are not interchangeable. Margin is correct-minus-incorrect verb logit; intervention losses use matched clean references except recovered patching, which uses LEACE-only references.

## Findings and boundaries

Number is broadly decodable, while causal sensitivity shifts from subject to last-prefix states around layers 6–7. Original and recovered probe coordinates have behavioral effects under donor replacement. Head/source interventions identify important contributors, including L7H4, without a unique circuit. Fresh decoding can recover while agreement remains impaired.

These results distinguish accessibility and intervention efficacy from native necessity. LEACE's fitted constraint is not proof of complete held-out information removal; controls and uncertainty remain specific to each experiment. Large model files, `.venv/` and activation arrays in `acts/` are ignored rather than distributed.
