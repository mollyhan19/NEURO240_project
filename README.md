# Decodable vs. Used

**Does a linear probe find what a language model actually relies on?**

This project studies grammatical-number agreement in frozen Pythia-160M. It compares linear decoding with position-specific erasure, bidirectional full/directional activation patching, attention knockout, train-selected head interventions and condition-matched recovered-direction patching.

## Read the study

- [Report](docs/report.md): research questions, related work, methods, results and limitations.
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
| `docs/` | Report, supplementary evidence, methods and reproduction instructions |
| `tests/` | Lightweight tests for algebra, targeting, alignment and path isolation |
| `config.yaml` | Dataset, model and local cache settings |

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
