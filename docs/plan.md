# Experimental design

The project tests whether grammatical number that is linearly decodable from Pythia-160M is causally relevant to subject–verb agreement. The experimental sequence separates representation readout, erasure, recovery, attention access and donor-based activation replacement.

## Common setup

- Model/checkpoint: `EleutherAI/pythia-160m`, revision `50f5173d932e8e61f858120bcb800b97af589f46` for intervention experiments.
- Concept: subject grammatical number, singular (0) versus plural (1).
- Inputs: BOS plus a controlled agreement prefix, without the target verb.
- Representations: raw residual-stream outputs; layer 0 is embeddings and layer L is block L−1 output, before final LayerNorm. `subj` denotes the final subject subtoken and `last` the final real prefix token.
- Evaluation: noun-lemma-held-out splits, matched per-item baselines, agreement accuracy and correct-minus-incorrect verb logit margins. Cohort sizes differ by experiment and must remain explicit.
- Statistical summaries: paired noun-lemma bootstrap intervals, with seed variability reported separately. Seven held-out lemmas limit generalization.

## Experiments and outputs

| Experiment | Intervention or diagnostic | Implementation | Results |
|---|---|---|---|
| Original probing | Logistic regression, selectivity, BLiMP generalization | `src/probing.py` | `results/probe_results.csv` |
| Original causal sweep | Last-token LEACE, probe-direction and random-direction ablation | `src/run_interventions.py` | [Original intervention report](interventions_results.md) |
| Last-token controls | Error direction, magnitude matching, downstream probes and collateral effects | `src/run_followups.py` | [Follow-up methods and results](../results/followups/NOTES.md) |
| E1 | Subject-only LEACE and same-cohort last-token comparisons | `src/run_subject.py` | [Position-specific erasure](../results/mechanism/NOTES.md) |
| E2a | Simultaneous subject + last LEACE; matched single edits; factorial interaction | `src/run_joint.py`, `src/factorial.py` | [Overlap-free PP/RC results](../results/mechanism/non_simple/) |
| E2b | Separate role-frame/position erasers for all prefix tokens; slot, concatenated and nonlinear probes | `src/run_all_tokens.py`, `src/token_roles.py` | [All-token analysis](../results/mechanism/all_tokens/NOTES.md) |
| E3 | Last-token erasure across layer windows, with sequential train-only refitting | `src/run_followups.py windows` | [Window results](../results/followups/NOTES.md#e3-erasure-over-a-window-of-layers) |
| E4 | Strict minimal pairs; bidirectional full-state patching and same-number controls | `src/run_patching.py` | [Full activation patching](../results/mechanism/patching/NOTES.md) |
| E5 | Last/joint LEACE crossed with downstream last-query attention knockout | `src/run_recovery_attention.py` | [Recovery and attention](../results/mechanism/recovery_attention/NOTES.md) |
| E6 | Probe-component, complementary and probe-norm-matched random patches | `src/run_directional_patching.py` | [Directional patching](../results/mechanism/directional_patching/NOTES.md) |

## Interpretation

Directly measured effects establish causal sensitivity under the specified interventions. Recovered probe accuracy does not imply restoration of the native verb margin. Chance accuracy for one logistic threshold does not establish complete removal of linear or nonlinear information. Attention weights, architectural endpoint checks and effect ratios do not identify a unique information-transfer circuit.

The [evidence summary](../results/mechanism/EVIDENCE.md) gives verified findings; the [validation checklist](../results/mechanism/VALIDATION.md) records cohort definitions, precision checks, control limitations and reproducibility qualifications.

## Open scientific questions

- Which heads or local transformations contribute to recovery after erasure?
- How much recovery reflects weak residual linear readout versus nonlinear information?
- How do recovered number directions differ geometrically and causally from the original probe directions?

Additional models, concepts and training dynamics are outside the completed experiment scope. BLiMP is used for probing and baseline behavior; forward-pass BLiMP intervention evaluation has not been performed.
