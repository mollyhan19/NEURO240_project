# Agreement datasets

| File | Items | Purpose |
|---|---:|---|
| `agreement_template.jsonl` | 1,427 | Controlled number agreement: 985 train / 204 validation / 238 test |
| `agreement_blimp.jsonl` | 3,970 | Out-of-distribution baseline behavior and probing |

Each JSONL line includes a stable `item_id`, prefix, correct/incorrect continuations and binary `subject_number` (0 singular, 1 plural). Template rows also retain subject lemma/spans, attractor number, congruence, structure, split and word-type control labels. Missing structural fields in BLiMP are expected.

`src/data.py` defines template generation and seed-0 noun-held-out splits (29/6/7 subject lemmas). Attractor vocabulary and templates are shared. Original PP/RC contains 927/192/224 train/validation/test items. Strict patching cases under `results/mechanism/patching/` are derived counterfactual inputs, not additional independent original test examples.

BLiMP comes from [Warstadt et al. (2020)](https://aclanthology.org/2020.tacl-1.25/) and the [original dataset repository](https://github.com/alexwarstadt/blimp). Four agreement subsets are filtered by inflection-based number inference; 30 unclear pairs are excluded. Labels are unbalanced (2,161 singular; 1,809 plural). These examples support behavior/probe evaluation, not BLiMP causal intervention claims.

Reuse the saved IDs/splits for comparisons. See the [reproduction guide](../docs/reproducibility.md) before regeneration; a new upstream download need not match the saved bytes. No human participant data are included.
