# P1: tokenization audit (multi-token nouns)

Code: `src/run_tokenization.py`. Tests: `tests/test_tokenization.py`. No model runs: it uses cached activations and saved item-level scores.

## Summary

| Question | Answer | Key numbers |
|---|---|---|
| Which template words split into more than one token? | 4 of 161 distinct prefix words: *geese* (subject), *benches*, *desks*, *fences* (attractors). All verbs and all test subjects are single tokens. | 69 affected items: 56 train, 6 val, 7 test |
| Do the probes change if affected items are excluded? | **No.** | Probe-direction cosine ≥ 0.95 (≥ 0.98 at the subject token, ≥ 0.995 at the last token from layer 7); accuracy on clean test items within 3.5 points |
| Do headline results change if affected test items are dropped? | **No.** | Largest change 0.8 percentage points (layer-12 margin removed); L7H4 gap 1.82 → 1.81 |
| Is a full rerun with replacement nouns needed (R3)? | **No.** | — |

Contents: [Method](#method) · [Results](#results) · [Files](#files)

## Method

- **Audit.** Every distinct word in the template prefixes, tokenized with a leading space by the Pythia (GPT-NeoX) tokenizer. `subj` reads the subject's **final** subtoken (`scoring.token_positions`). For *geese* that is "ese".
- **Probes.** Logistic probes at both positions and all layers, refit with the same procedure as `probing.py` (C grid, val selection, train fit). Two versions: (a) all items; (b) affected items removed from every split. Both are scored on the 231 clean test items. Refit (a) reproduces `results/probe_results.csv` test accuracy exactly (max difference 0.0).
- **Results.** Headline numbers recomputed from saved item-level scores (`results/interventions/causal_item_scores.csv`, `results/mechanism/subject_item_scores.csv`, `results/mechanism/heads/head_items.npz`), with and without the 7 affected test items (13 val + test items for H2).

## Results

Multi-token words:

| word | tokens | role | items (train / val / test) |
|---|---|---|---|
| geese | Ġge · ese | subject | 17 / 0 / 0 |
| benches | Ġb · enches | attractor | 16 / 0 / 5 |
| desks | Ġdes · ks | attractor | 13 / 5 / 0 |
| fences | Ġf · ences | attractor | 13 / 1 / 2 |

Probe robustness (excluded vs all items):
- **Subject token:** test accuracy 1.00 in both, all layers; direction cosine 0.98–0.997.
- **Last token:** direction cosine 0.946–0.998. Clean-test accuracy changes by at most 3.5 points (layers 3 and 6, where the selected C also changes). From layer 7 on, accuracy is identical and cosine ≥ 0.995.

Headline results (all test items → excluding affected; n 238 → 231):

| result | all | excluding |
|---|---|---|
| baseline agreement accuracy | 99.58% | 99.57% |
| last-token LEACE L7: margin removed | 51.3% | 51.6% |
| last-token LEACE L7: accuracy | 89.1% | 89.2% |
| last-token LEACE L12: margin removed | 93.2% | 93.8% |
| subject LEACE L1: accuracy | 76.5% | 76.2% |
| subject LEACE L7: accuracy | 97.5% | 97.4% |
| H2: L7H4 gap (val + test, n 416 → 403) | 1.82 | 1.81 |

Full table: `result_robustness.csv`.

**Conclusion.** Multi-token nouns do not affect any reported result. For the report, state this in Methods in one sentence, and keep the items.

## Files

- `multi_token_words.csv`: audit table.
- `probe_robustness.csv`: per position × layer: C, accuracy (all / clean test), direction cosine.
- `result_robustness.csv`: headline numbers with and without affected items.
- `tokenization_metadata.json`: counts and summary checks.
