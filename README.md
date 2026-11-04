# NEURO240_project

Neuro 240 Project #10: *Decodable vs. used: does a linear probe find what the model actually relies on?*

Molly Han, Xiaoman Xu

This project compares linear decodability of grammatical number with the behavioral effects of activation erasure in a causal language model. The primary experiment uses `EleutherAI/pythia-160m`, controlled subject–verb agreement templates, and noun-lemma-held-out evaluation. BLiMP provides an additional out-of-distribution probing evaluation.

## Layout

```text
src/data.py                 agreement datasets, splits and control labels
src/scoring.py              model loading, token positions and behavioral scoring
src/activations.py          residual-stream extraction and cache loaders
src/probing.py              logistic probes, selectivity and cached re-probing
src/erasure.py              cached LEACE and direction ablation
src/interventions.py        forward-pass erasure and fresh linear re-probing
src/run_interventions.py    validation, causal evaluation and controls
src/plots.py                probing and layer-wise result figures
src/intervention_plots.py   behavioral and decodability figures
notebooks/                  numbered notebooks importing from src/
data/                       agreement template and BLiMP JSONL datasets
results/                    baseline and probing results
results/interventions/      causal results, erasers, checks and figures
docs/                       methods, results and references
config.yaml                 model, paths and behavior-gate thresholds
tests/                      lightweight intervention tests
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
- **Positions:** `last` is the final real prefix token; `subj` is the last subject-noun token (templates only). `last` is the causal intervention position.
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
.venv/bin/python -m pip install -r results/interventions/requirements_notebook.txt
.venv/bin/python -m pytest tests/test_interventions.py -q
.venv/bin/python -m src.run_interventions --layers 7 1 2 3 4 5 6 8 9 10 11 12 --revision 50f5173d932e8e61f858120bcb800b97af589f46 --output results/interventions_rerun
```

The runner generates missing template/last caches, validates layer 7, evaluates all 12 blocks and saves per-item results, seeded controls, fresh post-erasure probes and figures. Use a new output directory for an independent run. Notebook `06_interventions.ipynb` displays the saved results; select the `.venv` kernel.

Notebooks 01–04 cover dataset generation, behavior gates, activation caching and probing. Notebook 05 generates the four-panel probing figure; notebook 06 presents the completed causal experiment. Colab setup cells use the repository URL and, when authentication is required, a `GITHUB_TOKEN` Colab secret. Activation-cache paths are configured in `config.yaml`.

## Results and interpretation

On 238 held-out template examples, baseline agreement accuracy is 99.58%. LEACE reduces fresh same-layer linear decoding to 50% at all tested layers. Behavioral effects are small in early layers and substantially larger from layer 7 onward; at layer 12, LEACE reduces agreement accuracy to 60.92%. Random directions preserve baseline accuracy. Downstream re-probing shows recovery of linear decodability after a layer-7 intervention.

Linear erasure does not remove all nonlinear information or information at unedited tokens. Targeted edits also tend to be larger than random-direction edits. These results characterize causal effects under the tested interventions, rather than establishing that a concept is globally unused when an effect is small.

- [Intervention methods and output formats](docs/interventions_guide.md)
- [Full numerical results, uncertainty and limitations](docs/interventions_results.md)
- [References](docs/references.md)
