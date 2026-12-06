# Attention knockout extension

Code: `src/run_attention_extension.py`. Tests: `tests/test_attention_extension.py`.

## Summary

| Question | Finding |
|---|---|
| Does agreement survive cumulative last → subject knockout? | Yes, for most items: blocking all 12 layers retains 98.32% accuracy on 238 templates, but removes 26.35% of the mean verb margin. On 224 PP/RC items: 98.21%, 28.63%. |
| Is the effect identical to blocking every later query? | No. All-later-query knockout across all layers leaves PP/RC accuracy 51.79% and mean margin +0.037 logits. |
| Does near-zero pooled margin imply blind guessing? | No: the latter condition has congruent margin +1.043 versus incongruent −0.970; 62.50% of incongruent items favor the attractor-number verb. |
| Does cumulative last-only knockout switch preference to the attractor overall? | No. At start layer 1, incongruent mean margin remains +1.851; only 2.68% favor the attractor-number verb. |
| Does this identify an indirect pathway? | No. Preserved agreement is compatible with indirect access through other positions or other retained information. Which route or heads contribute requires causal head experiments. |

## Experimental design

The same Pythia-160M snapshot, `50f5173d932e8e61f858120bcb800b97af589f46`, is evaluated in float32 on MPS with eager attention. No erasure, fitting or activation replacement is performed here. The 238 noun-held-out test templates include 224 PP/RC sentences (112 congruent, 112 incongruent) and 14 simple sentences. PP and RC each contain 56 items per congruence group; all subgroups share seven held-out subject lemmas. Full-cohort and PP/RC results are reported separately.

The query-scope × layer-scope design is complete:

| Condition | Queries cut from subject keys | Blocks affected |
|---|---|---|
| `last_single` | Final real prefix token only | L |
| `last_from` | Final real prefix token only | L–12, inclusive |
| `after_single` | Every real token strictly after the subject span | L |
| `after_from` | Every real token strictly after the subject span | L–12, inclusive |
| `determiner_from` (control) | Every real token strictly after “The” | L–12, inclusive; keys are “The” instead of subject |

All heads are cut. Layer L denotes attention in block L−1, writing residual layer L; it does not mean attention after that residual has already been written. Subject keys include every subtoken in the noun span. Causal and padding masks remain in effect, and remaining attention is renormalized by softmax. Padded queries are not targeted. A subject token's self-attention is not cut: consequently simple sentences, where subject = last, are unchanged by subject-key conditions. The determiner control has a different key location and query count and can disrupt general processing; it is not an equal-severity or concept-free control.

The missing condition is `last_from`. `after_single` is also included to make the two factors fully crossed. These conditions disentangle query scope from duration; they are not the LEACE × subsequent attention experiment (E5), which remains separately documented.

## Metrics and uncertainty

Each condition × layer retains the same item IDs and its own matched fresh baseline. Signed margin is logit(subject-correct verb) − logit(other-number verb); accuracy is the fraction with positive margin. Margin loss is baseline minus edited margin, paired within item. Fraction removed is 1 − mean(edited margin) / mean(baseline margin). These are comparisons of two verb candidates, not total vocabulary certainty or generated behavior.

On incongruent items, negative margin means preference for the attractor-number verb. Congruent items cannot distinguish following subject from following attractor. `congruence_summary.csv` includes accuracy, signed margin, paired changes, negative fractions and descriptive near-zero fractions (absolute margin ≤ 0.25 or 0.50 logits), separately for pooled PP/RC, PP and RC. Near-zero bins are not a classification of blind guessing.

Pointwise 95% percentile intervals resample the seven noun lemmas, retaining all their items together (5,000 paired draws, seed 0). These intervals are descriptive with only seven clusters, not simultaneous bands or evidence of generalization to arbitrary nouns. Seed variability is not estimated; model evaluation is deterministic apart from device numerical variation.

## Results

Matched baseline: all templates 99.58% accuracy, mean margin 3.673 logits; PP/RC 99.55%, mean margin 3.591 logits.

At start layer L = 1:

| Query/layer condition | All accuracy | All margin removed | PP/RC accuracy | PP/RC margin removed |
|---|---:|---:|---:|---:|
| Last, single layer | 99.58% | 0.15% | 99.55% | 0.16% |
| Last, layers 1–12 | 98.32% | 26.35% | 98.21% | 28.63% |
| All later, single layer | 99.58% | 1.91% | 99.55% | 2.07% |
| All later, layers 1–12 | 54.62% | 91.09% | 51.79% | 98.98% |
| All later → The, layers 1–12 | 92.86% | 65.06% | 92.41% | 65.09% |

For cumulative last-only knockout starting at layers 1–7, PP/RC accuracy remains 97.32–98.66%, while the mean margin loss is approximately one logit. Starting all-later-query knockout at layer 7 leaves 96.88% PP/RC accuracy and removes 29.23% of its margin. At L = 12 all four subject-key conditions coincide: only one attention block remains, and earlier queries in that final block cannot transmit their edited states into the last query through a later block.

### Attractor preference

PP/RC, cumulative knockout at L = 1:

| Condition | Congruent accuracy | Incongruent accuracy | Congruent margin | Incongruent margin |
|---|---:|---:|---:|---:|
| Last → subject | 99.11% | 97.32% | +3.276 | +1.851 |
| All later → subject | 66.07% | 37.50% | +1.043 | −0.970 |

Under all-later knockout, the incongruent mean's descriptive interval is [−1.222, −0.717]. A total of 62.50% of these items favor the attractor-number verb; only 9.82% have absolute margins ≤ 0.25 (categories overlap). Thus the pooled margin of +0.037 is not evidence that every item is indifferent. Under cumulative last-only knockout the incongruent interval is [+1.580, +2.085], with only 2.68% negative margins. Starting all-later knockout at layer 4 raises the incongruent mean to +0.266 [−0.022, +0.531]; at layer 7 it is +1.818. Full structure-specific results are retained in the CSV.

The contrast supports the possibility that other positions provide useful access when the final token cannot directly attend to the subject. It does not identify a particular path, establish that all number information traverses that path, or show that direct subject attention is unimportant: its removal still reduces the continuous behavioral margin. Lexical/template correlations and retained local or distributed information also remain possible contributors. Head-level interventions are needed to test the candidates from the projection analysis.

## Validation

- Fresh matched baseline agrees with historical per-item margins within 0.001771 logits; correctness is identical.
- Batched versus singleton baseline scoring differs by at most 0.000977 logits.
- Recorded targeted attention weights are exactly zero for every condition in the layer-7 mask smoke check.
- All simple-item margins are exactly unchanged by subject-key knockouts.
- Tests verify inclusive layer endpoints, single versus cumulative scope, multi-subtoken subject keys, no padding cuts and no subject self-attention cuts. Hooks are used through the existing exception-safe context manager.
- The L = 1 cumulative endpoints reproduce historical all-layer accuracies exactly. Margin-removal fractions differ by less than 0.000009 (less than 0.0009 percentage points).
- Each of the 60 condition/layer cells contains the same 238 unique items: 14,280 saved intervention rows. The model/tokenizer, device, packages and source/input hashes are recorded in `metadata.json`.

## Figures

![Matched attention knockout scopes](figures/fig_attention_extension.png)

*Query scope (last only versus every later query) crossed with layer scope (one block versus blocks L–12). Top: all 238 templates; bottom: 224 PP/RC sentences. Left: agreement accuracy, with gray lines at baseline (dotted) and 50% (dashed). Right: mean paired baseline-minus-edited margin in logits; zero means no mean change. Gray dotted curves show the separate determiner-key control. Bands are pointwise 95% noun-lemma bootstrap intervals. L denotes the attention block writing residual layer L.*

![Congruence-specific attention effects](figures/fig_attention_congruence.png)

*Signed verb margins split by congruence on 224 PP/RC sentences, 112 per group. Blue: congruent; orange: incongruent. Panels separate query scope and layer scope. Dotted horizontal lines are matched baseline group means; gray dashed line is zero margin. Negative incongruent margins favor the attractor-number verb. Pointwise noun-cluster bootstrap bands retain all items of each sampled lemma.*

## Reproduction

```bash
.venv/bin/python -m src.run_attention_extension --output results/mechanism/attention_extension_rerun
.venv/bin/python -m src.run_attention_extension --plot-only
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_attention_extension.py
```

The runner uses the existing locally cached model snapshot and refuses to overwrite a completed item-score file. A machine without the snapshot must first cache the pinned model/tokenizer. Plot-only mode uses saved CSVs without loading a model.

- `baseline_scores.csv`: fresh unedited scores in evaluation order.
- `item_scores.csv`: identifiers, structure, congruence, subject number, condition, layer, margins/correctness and matched baselines.
- `summary.csv`: full and PP/RC cohorts, accuracy, mean margins, paired margin loss, bootstrap intervals and fractional margin removed.
- `congruence_summary.csv`: pooled and structure-specific congruence analyses using the F1 metric definitions.
- `metadata.json`: experiment settings, numerical checks, historical endpoint comparisons and provenance.
