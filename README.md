# NEURO240_project

Neuro 240 Project #10: *Decodable vs. used: does a linear probe find what the model actually relies on?*

This project compares linear decodability of grammatical number with the behavioral effects of activation erasure in a causal language model. The primary experiment uses `EleutherAI/pythia-160m`, controlled subject–verb agreement templates, and noun-lemma-held-out evaluation. BLiMP provides an additional out-of-distribution probing evaluation.

## Results and experiment index

Start with the [story map](results/README.md#story-map), which says which results carry the argument and which are controls or archive. Then see the [verified evidence summary](results/mechanism/EVIDENCE.md), [validation checklist](results/mechanism/VALIDATION.md) and [experiment catalogue](results/README.md). The [experimental design](docs/plan.md) maps E1–E6 to implementations and outputs. Detailed methods, limitations and commands accompany each result directory.

The [progress and future-work plan](docs/plan.md#phase-2--12-07-to-12-14) separates completed presentation evidence from remaining report work. [R1 residual diagnostics](results/mechanism/residual_diagnostics/NOTES.md) compare post-erasure moments with and without later cross-token attention.

Current final-phase readiness, strict replay qualifications and presentation figures are summarized in the [Phase 1 consolidation audit](results/mechanism/phase1_audit/NOTES.md).

## Layout

```text
Shared code
src/config.py               paths and settings from config.yaml
src/data.py                 agreement datasets, splits and control labels
src/scoring.py              model loading, token positions and behavioral scoring
src/activations.py          residual-stream extraction and cache loaders
src/probing.py              logistic probes, selectivity and cached re-probing
src/erasure.py              cached LEACE and direction ablation
src/interventions.py        forward-pass erasure and fresh linear re-probing
src/token_roles.py          role- and subtoken-aligned prefix slots (all-token erasure)
src/patching.py             strict number minimal pairs and whole-activation replacement
src/mechanisms.py           recovery-pathway masks and patch components
src/plots.py                shared plot style; probing and layer-wise figures
src/intervention_plots.py   behavioral and decodability figures

Experiment runners (outputs in results/, see results/README.md)
src/run_interventions.py    original last-token causal sweep
src/run_followups.py        last-token controls, layer windows and attention knockout
src/run_subject.py          subject-token erasure and precision checks
src/run_joint.py            E2a: simultaneous subject + last erasure and recovery
src/factorial.py            E2a: 2 x 2 interaction from saved scores (no model runs)
src/run_all_tokens.py       E2b: role-aligned all-token erasure and probes
src/run_patching.py         E4: bidirectional whole-state activation patching
src/run_recovery_attention.py  E5: LEACE x downstream attention knockout
src/run_directional_patching.py  E6: probe-coordinate patching and controls
src/run_geometry.py         H1: number-direction geometry across positions and layers
src/run_heads.py            H2/H3: attention heads that write number into the last token
src/run_tokenization.py     P1: multi-token noun audit and robustness
src/fig_inventory.py        F3: figures for interim numbers that had none
src/setup_figure.py         experimental setup figure (interim Fig. 1)
src/erasure_failure.py      F1: congruence-specific failure analysis (saved scores only)
src/run_attention_extension.py  F2: matched query/layer scope knockouts
src/head_interventions.py   isolated last-token head-output edits
src/run_head_validation.py  H4: train-selected patching and mean ablation
src/source_heads.py         head-specific source attention masks
src/run_source_recovery.py  source interventions and conditioned head ablation
src/validate_evidence.py    inference-free saved-evidence audit
src/validate_phase1.py      final Phase 1 numerical/figure/provenance consolidation
src/h1_original_cache_check.py  H1 strict replay on the local (original) template cache
src/residual_diagnostics.py R1: cache-only class means, variance and norm diagnostics

notebooks/                  01-02 build the dataset and activation cache; 03-06 probes, figures, interventions
data/                       agreement template and BLiMP JSONL datasets
results/                    all saved results; start at results/README.md
docs/plan.md                experiment design, final-phase plan and status
docs/                       also references and the archived E1 write-up
config.yaml                 model, paths and behavior-gate thresholds
tests/                      lightweight CPU tests (no model download)
```

## Data and evaluation

- **Templates:** 1,427 examples across simple, prepositional-phrase and relative-clause conditions. Subject number is binary (0 singular, 1 plural); attractor number varies independently.
- **Splits:** 985 train, 204 validation and 238 test examples. Entire subject noun lemmas are held out: 29 train, 6 validation and 7 test lemmas.
- **BLiMP:** 3,970 agreement examples across four subsets; used for baseline behavior and out-of-distribution probing. The forward-pass causal experiment evaluates templates.
- **Probes:** standardized logistic regression; inverse regularization strength selected on validation nouns. Hewitt–Liang selectivity uses a separate item split within training vocabulary because random word-type control labels cannot generalize to unseen nouns.
- **Behavior gate:** candidate models are evaluated on simple and incongruent templates before causal analysis; thresholds are in `config.yaml`.

## Model and activation conventions

- **Loading:** `scoring.load_model()` uses float32 and evaluation mode. The intervention runner supports `--revision` to pin model and tokenizer weights.
- **Input:** `BOS + prefix`, without the target verb, via `scoring.encode_prefix()`.
- **Positions:** `last` is the final real prefix token; `subj` is the last subject-noun token (templates only). Experiments edit `last`, `subj`, both positions or all supported prefix positions; attention and patching experiments use the same alignment conventions.
- **Layers:** layer 0 is embeddings; layer L is raw output of block index L−1, before final LayerNorm. Block outputs are captured with forward hooks because the final HF `hidden_states` entry includes LayerNorm.
- **Readout:** correct-minus-incorrect verb logits at `last` for single-token targets. `scoring.continuation_logprob()` sums token log probabilities for multi-token continuations.
- **Splits:** probes and erasers are fitted on train items, probe hyperparameters use validation items, and behavior is evaluated on test items.
- **Padding:** right padding; read logits and edit activations at each row's true last prefix index.

Activation caches use `{acts_dir}/{model}/{dataset}/layer{LL}_{pos}.npy`, float16 `[N, d_model]`, aligned with `item_ids.npy`. The model directory uses the short name, e.g. `pythia-160m`. Use `activations.load_acts()` and `item_ids()` to load aligned rows. Caches are stored in `acts/` locally or Google Drive on Colab, as selected by `src/config.py`.

The subject-token representation is a lexical reference: in a causal LM it depends only on the prefix through the subject noun. High accuracy there does not establish a behavioral role in later agreement decisions.

## Reproduce the causal experiment

Use Python 3.12 and run from the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests/test_interventions.py -q
.venv/bin/python -m src.run_interventions --layers 7 1 2 3 4 5 6 8 9 10 11 12 --revision 50f5173d932e8e61f858120bcb800b97af589f46 --output results/interventions_rerun
```

The runner generates missing template/last caches, validates layer 7, evaluates all 12 blocks and saves per-item results, seeded controls, fresh post-erasure probes and figures. Use a new output directory for an independent run. Notebook `06_interventions.ipynb` displays the saved results; use a `.venv` kernel with `ipykernel` installed. The recorded notebook environment is available in `results/interventions/requirements_notebook.txt`.

Notebooks 01–04 cover dataset generation, behavior gates, activation caching and probing. Notebook 05 generates the four-panel probing figure; notebook 06 presents the completed causal experiment. Colab setup cells use the repository URL and, when authentication is required, a `GITHUB_TOKEN` Colab secret. Activation-cache paths are configured in `config.yaml`.

## Results and interpretation

In the original 238-item held-out template experiment, baseline agreement accuracy is 99.58%. The tested cached same-layer logistic probes reach 50% after LEACE; this is specific to the tested readout and fitting precision. Behavioral effects are small in early layers and substantially larger from layer 7 onward; at layer 12, LEACE reduces agreement accuracy to 60.92%. Random directions preserve baseline accuracy. Downstream re-probing shows recovery of linear decodability after a layer-7 intervention.

Linear erasure does not remove all nonlinear information or information at unedited tokens. Norm-matched follow-ups address edit magnitude, while calibrated probes and nonlinear diagnostics reveal remaining information in some conditions. These results characterize causal effects under the tested interventions, rather than establishing that a concept is globally unused when an effect is small.

- [Intervention methods and output formats](docs/interventions_guide.md)
- [Archived E1 write-up: numerical results, uncertainty and limitations](docs/interventions_results.md) (superseded by `results/mechanism/EVIDENCE.md` for cross-experiment numbers)
- [References](docs/references.md)

## Mechanism analyses and verification

The mechanism experiments compare subject and last-token erasure, simultaneous and all-token edits, repeated erasure windows, bidirectional activation replacement, attention knockout after LEACE and probe-coordinate replacement. Their cohorts are distinct: 238 original templates, 224 PP/RC examples, 223 supported-frame examples, and 448 recipients from strict PP/RC pairs. Use each experiment's own matched baseline and fitting cohort.

```bash
.venv/bin/python -m pytest tests -q -p no:cacheprovider
.venv/bin/python -m src.validate_evidence --output results/mechanism/phase1_audit/legacy
.venv/bin/python -m src.validate_phase1
```

Saved evidence can be checked without new language-model forward passes once the documented activation-cache dependencies are available. Experimental caches are ignored by Git and must be generated on a fresh machine. Verified documentation/rendering-only source variants are described in `results/source_provenance.json`; archived run hashes remain the execution provenance. Initial probing exports do not record their original checkpoint revision, so compatibility is verified rather than assumed to be bitwise reproducible.

The Phase 1 consolidation retains strict H1 cache-replay discrepancies as PARTIAL. Those discrepancies came from a separately extracted cache: on the original machine's cache, static H1 replays exactly (`python -m src.h1_original_cache_check`). H1's recovery numbers have not been independently replayed; see the audit report.
