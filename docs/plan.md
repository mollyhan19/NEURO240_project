# Plan: midterm → interim report

Last updated: 2026-11-28. Interim report due **Monday 2026-11-30 (night)**.

**Status:** Track A (Person A) is complete — results and notes in `results/followups/` ([NOTES.md](../results/followups/NOTES.md)). Track B has not started; see [Notes for Person B](#notes-for-person-b). Report draft with Track B placeholders: [interim_report.txt](interim_report.txt).

## Scope

- **Concept:** grammatical number only (subject–verb agreement), Pythia-160M. Truth, sentiment, training dynamics, additional models and sparse/noisy probes move to *future work*, following the TA's midterm feedback.
- **Focus:** the main phenomenon. LEACE makes number linearly undecodable at the last token at every layer, yet behavior is almost unaffected at layers 1–6, and number becomes decodable again downstream after a layer-7 erasure. Why?

### Working hypothesis

Subject number is present at the subject token from layer 0. Attention moves it to the last token around layers 5–7. Before that, the last-token signal is not on the pathway the model uses; after it, later layers can recover number by re-reading the subject token, which was not edited. Each experiment below tests part of this.

**Refined by Track A (2026-11-28):** number is copied out of the subject in layers 4–7 (blocking all later tokens from attending to the subject from layer ≤ 3 → chance; from layer 7 → 97%; from layer 8 → no effect). It reaches the last token mostly via the intermediate words, not direct last→subject attention. After last-token erasure at any layer, number re-appears at the last token (99% at layer 7 even with every earlier layer erased). Open: is the re-appearing number re-imported from other tokens (E2 test) or rebuilt from nonlinear residue?

## Status of the original plan

| Step | Status |
|---|---|
| 1. Model and dataset | Done (number only) |
| 2. Activation extraction | Done (`last`, `subj`, all 13 layers) |
| 3. Probing + control tasks | Done |
| 4. Causal interventions | Done at `last`, layers 1–12; gaps in Phase 1 |
| 5. Behavioral evaluation | Mostly done; gaps in Phase 1 |
| 6. Extensions | Replaced by the mechanism experiments (Phase 3) |

## Phase 1: Close gaps in steps 4–5

Already done: accuracy and logit margin per layer/method, matched baselines, lemma-clustered bootstrap intervals, breakdown by condition and congruence (`results/interventions/causal_results.csv`), random-direction controls.

| # | Task | Why | Needs a model run? |
|---|---|---|---|
| B1 | **Error direction:** split intervention errors by subject number and by attractor number | Tells whether erasure pushes the model toward the attractor's number or toward a default verb (e.g. always singular) | No — from `causal_item_scores.csv` |
| B2 | **Collateral damage:** KL divergence of the full next-token distribution, and the log-probabilities of both verb forms, under each intervention | Separates "number removed" from "representation broken"; addresses the magnitude caveat | Yes, cheap |
| B3 | **Norm-matched random control:** rescale each random edit to the LEACE edit norm for that item and layer | Main open caveat from the midterm | Yes, cheap |
| B4 | **Downstream re-probing after every erasure layer** (not only layer 7): erase at L, probe at every L′ > L | Recovery heatmap; baseline for E2/E3 | Yes |
| B5 | Add layer 0 (embeddings) to the sweep | Completeness; hook already supports it | Yes, trivial |
| B6 *(optional)* | Interventions on BLiMP | Generalization beyond templates | Yes |

## Phase 2: Infrastructure

| # | Task | Unblocks |
|---|---|---|
| I1 | `intervene` accepts a set of positions (`last`, `subj`, `subj+last`, `subj→last`, `all`) instead of the hard-coded last token (`src/interventions.py`) | E1, E2 |
| I2 | Activation cache at every prefix token (13 layers × all positions) | E2 (`subj→last`, `all`) |
| I3 | Singular/plural minimal pairs differing only in subject number, same token length where possible (currently only 75 frames have both) | E4 |

## Phase 3: Mechanism experiments (TA questions)

| # | Experiment | TA question | Hypothesis predicts |
|---|---|---|---|
| E1 | LEACE at the **subject token only**, layers 0–12 (eraser from existing `subj` caches) | Was the erased signal on the pathway at all? | Large effect from early subject erasure, where last-token erasure did nothing |
| E2 | LEACE at **multiple tokens at once**: (a) `subj+last` with existing erasers; (b) `subj→last` / `all` with per-position erasers | What happens when you modify multiple tokens? | Early-layer effects appear; downstream recovery (B4) disappears |
| E3 | LEACE at the last token **at every layer of a window [L, M]**, erasers refitted in sequence (windows ending at 12 are dominated by the layer-12 readout, so all windows are measured) | Do later layers recover number? | Erasing all of layers 1–6 still leaves behavior intact; number re-appears at the last token despite every earlier layer being erased, i.e. it is re-read from earlier tokens |
| E4 | **Activation patching** plural → singular at `subj` / `last`, per layer; heatmap of verb-preference flip | Which pathway does the model use? | Effect moves from subject to last token around layers 5–7 |
| E5 | **Attention:** last→subject attention knockout per layer; attention weights to subject vs. attractor | Do later layers attend to other tokens? | Mid-layer knockout hurts agreement; attention to the attractor explains attractor-agreeing errors (with B1) |

## Dependencies

```text
Start now (independent):   B1  B2  B3  B4  B5   E3   E5
I1 ──► E1, E2a
I2 ──► E2b
I3 ──► E4
B4 ──► baseline for interpreting E2 / E3 (not blocking)
```

E3 needs no new infrastructure: nest one `intervene` context per layer with the saved erasers. I1 is the only change to shared intervention code; everything else goes in new modules, so the experiments can run in parallel.

## Phase 4: Figures for the write-up (TA presentation feedback)

- F1. Example sentences: how subject number sets the verb, including an attractor case (*The dog next to the cabinets → was*).
- F2. Schematic: LEACE removes all linear number information (oblique projection); probe-direction ablation removes one fitted direction.
- F3. Token diagram on one sentence: where we probe (`subj`, `last`) and where each experiment edits.
- F4. Updated main figure: decodability vs. causal effect, plus the E4 patching heatmap.

## Division of work

Two independent tracks, split by **which token is edited**. Neither track uses the other's code or results; both finish by **Sunday night**, and the report is written together on **Monday**.

- **Person A — last-token track.** Everything that uses the existing last-token intervention code unchanged, plus attention analysis and the explanatory figures.
- **Person B — other-token track.** Everything that needs new intervention code (other positions, patching).

### Person A: last-token track — ✅ done 2026-11-28

| Order | Task | Notes |
|---|---|---|
| 1 | B1 error direction | No model run; start here |
| 2 | B5 layer 0, B3 norm-matched random control | Reuse `src/run_interventions.py` |
| 3 | B4 downstream re-probing after every erasure layer | Recovery heatmap |
| 4 | E3 erase over a window of layers | Nest one `intervene` per layer, erasers refitted in sequence |
| 5 | E5 attention: weights to subject vs. attractor; last→subject knockout | Own hooks on attention; does not touch `intervene` |
| 6 | B2 collateral damage (KL, both verb log-probs) | Can drop to next steps if short on time |
| 7 | F1–F3 figures | Example sentences, method schematic, token diagram |

### Person B: other-token track

| Order | Task | Notes |
|---|---|---|
| 1 | I1 position-flexible `intervene` | Only person editing `src/interventions.py` |
| 2 | E1 subject-token erasure; E2a `subj+last` | Use existing `subj`/`last` caches and erasers |
| 3 | I3 minimal pairs → E4 activation patching | Patching code in a new module |
| 4 | I2 all-token cache → E2b `subj→last` / `all` | Can drop to next steps if short on time |

### Rules that keep the tracks independent

- **Code:** only Person B edits `src/interventions.py`. Person A puts new code in a separate module (e.g. `src/run_followups.py`) and implements the norm-matched control as a wrapper around `AffineEdit`. Neither person edits README or shared notebooks until Monday.
- **Outputs:** A → `results/followups/`, B → `results/mechanism/`, each with its own figures. Both commit directly to `main`, working at the same time; since the tracks touch no common files, run `git pull --rebase origin main` before each `git push` and there will be no conflicts.
- **Done means:** by Sunday night, each person's folder has result CSVs, figures, and a short `NOTES.md` (what was run, 3–5 bullet findings, one-sentence caption per figure). This makes Monday assembly, not analysis.

### Monday: report together

1. Read each other's `NOTES.md`; agree on the story (does the evidence support the working hypothesis?).
2. F4 main figure combining both tracks (decodability vs. causal effect, B4 recovery, E4 patching).
3. Fill the three `[TRACK B: ...]` placeholders in `docs/interim_report.txt` (E1, E2, E4; 2–3 sentences each), revise the "Working picture" paragraph, submit.

## Notes for Person B

Everything below is optional reference; Track B's design is still Person B's call.

### Track A results that set predictions for Track B

Details and numbers: `results/followups/NOTES.md`.

| Track B experiment | What Track A suggests |
|---|---|
| E1 subject erasure | Number leaves the subject in layers 4–7 (E5), so subject erasure should break agreement at early layers and stop mattering from about layer 8. |
| E2 multi-token erasure | After layer ~4 number is also in the intermediate words, so `subj+last` may still be recovered at layers 4–6; `all` tokens may be needed. Compare recovery with `downstream_reprobe_all.csv` (B4) and `window_recovery.csv` (E3). |
| E4 patching | Subject patch should flip the verb at early layers and fade over layers 4–7; last-token patch should take over around layer 7. |

### Reusable code (`src/run_followups.py`, `src/setup_figure.py`)

| What | Where | Useful for |
|---|---|---|
| `token_spans(tok, df)` | per item: subject, attractor, determiner and last-token indices into BOS + prefix | I1 position sets, E4 |
| `AttentionKnockout` / `score_knockout` | hooks with per-batch, per-item positions (state set before each forward) | pattern for I1 position-set editing |
| `NormMatched`, `data_direction` | LEACE-size-matched random controls, any position | controls for E1/E2 |
| `windows()` | nesting several `intervene` contexts with `ExitStack`; refitting erasers on already-edited activations | E2 multi-layer variants |
| `last_logprobs`, `collateral_stats` | full next-token distribution and KL | collateral checks |
| `bootstrap` (from `src/run_interventions.py`) | lemma-clustered intervals | all effects |
| `ROWS` in `src/setup_figure.py` | Track B rows of the token diagram (Fig. 1b) | update if E1/E2/E4 design changes, then `python -m src.setup_figure` |

Plot conventions: `STYLE`, `LINE`, `_layers` from `src/plots.py`.

### Pitfalls found in Track A

- **Simple items:** the subject *is* the last token ("The dog"), so `subj` and `subj+last` edits are identical there, and "attention to the subject from later tokens" is empty. Report pp/rc separately or note it.
- **pp items:** the last token is the attractor noun ("…next to the *rivers*"); rc items end in the embedded verb.
- **Multi-token subjects:** 17/1,427 subjects are 2 tokens; the `subj` cache holds the last subject token only.
- **Baseline check:** with the pinned revision `50f5173…`, re-scored baselines differ from `results/interventions/baseline_scores.csv` by up to ~0.002 logits on MPS; a 0.001 tolerance fails, 0.005 is safe.
- **Effect vs. accuracy:** disruptive controls can shrink margins on every item while keeping agreement (E5's "The" knockout). Report accuracy alongside the margin effect.
- **Minimal pairs (I3):** one subject pair differs in token length (*goose/geese*); align positions by role (`token_spans`), not by index.

**Must have for the interim report:** B1, B4, E1, E2a, E3, E4, F1–F3. Anything else unfinished goes under next steps.

## Interim report outline (~2 pages)

1. Title and all group members' names.
2. Background (½ page): question, setup, midterm findings, with F1–F3.
3. Progress since the midterm: Phase 1 results; one short paragraph per TA question (E1–E5).
4. Next steps: unfinished experiments; final-report figure plan; future work (second concept, training dynamics).
5. Questions for the TA, e.g.: is patching + knockout enough of a pathway story, or do they expect circuit-level analysis? Pooled vs. per-position LEACE for multi-token erasure? OK to drop the second concept?
