# Reproducing the saved evidence

See the [report](report.md) for scientific definitions and the [experiment catalogue](../results/README.md) for experiment-specific methods. Run commands from the repository root. Use fresh output directories; historical records are evidence, not scratch space.

## Dependency and data identity

The model is `EleutherAI/pythia-160m`, pinned to `50f5173d932e8e61f858120bcb800b97af589f46`. A model run requires the config, checkpoint weights (including any index/shards), tokenizer JSON/config and special-token files resolved from that exact snapshot. Do not substitute a newer tokenizer or checkpoint. Model files and activations are not supplied by cloning Git alone.

The accepted recovered-patching execution records torch 2.15.0, transformers 5.22.1, numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1 and concept-erasure 0.2.4, with MPS, eager attention, float32, seed 0 and batch 64. These metadata are in `results/mechanism/recovered_patching/complete.json`; `requirements.txt` includes `results/interventions/requirements.txt`. Verify the actual installed environment before a new model run. Historical H1's complete package/device environment is not established.

`data/agreement_template.jsonl` is the canonical 1,427-row dataset. `src.data.make_templated(seed=0)`, `split_by_lemma(seed=0)` and `add_control_labels` define generation, noun-held-out splits and controls. Reuse the saved rows/IDs and verify counts 985/204/238 rather than regenerating in place. BLiMP's retained saved dataset is preferable to an unpinned fresh upstream download; a new retrieval is not proof of byte-identical historical inputs. Strict cases and donor pools are preserved in `results/mechanism/patching/patch_cases.csv` and `prefix_pool.csv` and are fingerprinted by recovered-patching metadata.

## A. Saved artifacts only: no model inference

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider tests
.venv/bin/python -m src.validate_evidence --output /tmp/neuro240_evidence_check
.venv/bin/python -m src.validate_report
MPLCONFIGDIR=/tmp/neuro240_mpl .venv/bin/python -m src.unified_summary --output /tmp/neuro240_unified_render
MPLCONFIGDIR=/tmp/neuro240_mpl .venv/bin/python -m src.recovered_patching_figures --results results/mechanism/recovered_patching --output /tmp/neuro240_recovered_render
```

Choose unused temporary paths when repeating commands. The unified renderer aggregates saved per-item margins, then exports PNG/PDF, caption/mapping and hashes. Recovered plotting reads only the requested result directory and writes its PNG/PDF and manifest to the requested figure directory; existing figure files require explicit `--overwrite`. Historical figures remain usable without activation caches. `validate_report` checks saved hashes, 57 mapped numerical claims, eleven image pairs and eighteen reference links; it checks the report text in `docs/report.md` (rendered as `docs/final_report.pdf`), not original-paper claims. Some tests/validators also inspect locally available caches; absent caches are a different environment condition from a fresh model result.

## B. Ignored states required, but no model inference

Original activation arrays are in `acts/pythia-160m/template/`, with `item_ids.npy` and `layerLL_{subj,last}.npy`. H1's original cache and the alternative local cache must be identified by hashes, not assumed equivalent. The strict checker never overwrites an existing directory and exits nonzero on strict numerical failure:

```bash
.venv/bin/python -m src.h1_original_cache_check --cache acts/pythia-160m/template --output /tmp/neuro240_h1_replay
.venv/bin/python -m src.validate_phase1 --output /tmp/neuro240_phase1_check
.venv/bin/python -m src.validate_recovered_patching --results results/mechanism/recovered_patching --cache-dir acts/pythia-160m/recovered_patching_float32 --output /tmp/neuro240_r4_check
```

H1 tolerances remain `atol=1e-5, rtol=1e-6` for vectors and `atol=2e-6, rtol=1e-6` for transfer AUC. The original-cache saved replay passes all static checks. Alternative-cache failures remain scientifically qualified and must not be suppressed by widening tolerances. Historical recovery states/weights were not exported.

R1 uses `acts/pythia-160m/source_recovery_float32/L7_none_erased{0,1}_prior{0,1}.npz` and their manifest. `src.residual_diagnostics` recomputes moments without inference but has a canonical output location; inspect its existing outputs rather than invoking it to overwrite historical results. Its aggregate `class_moments.npz` and tables remain accessible without item-level caches.

R4 requires its condition-matched float32 cache with IDs and fingerprinted manifest, not clean original arrays. Its validator is read-only unless `--output` is supplied, and every result read uses `--results`. An explicit cache directory or the rerun's `reproduction_paths.json` selects cache identity; missing or inconsistent inputs fail rather than falling back to canonical results. The validator checks hashes, raw-probe predictions, paired baselines, summaries and all saved norm cells. CSV arithmetic is checked in the original float32 arithmetic, not by imposing a different float64 serialization convention.

## C. Exact model execution required

These commands are for later reproduction, not part of the inference-free audit. Use a compatible MPS process and the pinned checkpoint. The wrapper preserves the original scientific runner while making result/cache paths explicit. Use explicit directories for independent validation and plotting:

```bash
.venv/bin/python -m src.recovered_patching_rerun --stage pilot --secondary-classmean --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32 --dry-run
.venv/bin/python -m src.recovered_patching_rerun --stage pilot --secondary-classmean --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32
.venv/bin/python -m src.recovered_patching_rerun --stage full --secondary-classmean --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32
.venv/bin/python -m src.validate_recovered_patching --results results/mechanism/recovered_patching_rerun --cache-dir acts/pythia-160m/recovered_patching_rerun_float32 --output /tmp/neuro240_rerun_check
MPLCONFIGDIR=/tmp/neuro240_mpl .venv/bin/python -m src.recovered_patching_figures --results results/mechanism/recovered_patching_rerun --output /tmp/neuro240_rerun_figures
```

A new cache path forces extraction when absent. Reusing `acts/pythia-160m/recovered_patching_float32` reuses existing states only after fingerprint checks; it is not an independent extraction. Keep the same chosen cache and configuration for pilot/full. Completed result directories are refused. Required L7 LEACE is `results/mechanism/non_simple/erasers/layer07_last_float32fit_leace.npz` with recorded SHA-256; the runner captures L7–12 together and does not use partial forwards. Expected outputs include recovered states in the ignored cache, exported directions, per-item scores, subgroup summaries, validation gates, execution metadata and timings. Existing source/recovery cache regeneration is documented in [its methods](../results/mechanism/source_recovery/NOTES.md); original extraction uses `src.activations.cache_activations` with the saved dataset and loaded pinned model. These older runners can use canonical paths; do not rerun them indiscriminately.

Measured accepted execution: 49.39 s L8 pilot including preparation and secondary analysis; 132.47 s completion with L8 reused, about 182 s total. This is observed MPS wall time, not a CPU estimate or guarantee. The 60,928 saved rows include duplicated full-state comparison labels; effective intervention evaluations are 53,760, not independent observations.

## Provenance qualifications

A Git commit alone does not identify uncommitted execution bytes; retain source hashes and archived sources. The original R4 scientific runner and canonical numerical/figure artifacts are preserved. The rendering source identified by the saved figure hash is retained under `results/reproducibility_audit/archived_sources/`; use `src.recovered_patching_figures` for current parameterized rendering. Docstring-only changes to erasure code are recorded separately in source provenance. Exact device/build floating-point equality across environments is not guaranteed. Condition-matched recovery states and original clean states are distinct inputs and must not be interchanged.
