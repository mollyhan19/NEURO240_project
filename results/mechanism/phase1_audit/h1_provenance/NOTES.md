# H1 provenance and current-cache sensitivity

## Findings

H1's principal static geometry conclusions are stable under recomputation from the current caches. Historical recovery reproduction remains **PARTIAL** because recovered states/weights and a fully established execution environment are missing. The original static cache was subsequently recovered, hashed and successfully replayed; the earlier audit tables below describe the alternative local cache. No historical measurement is replaced by this sensitivity analysis.

**Update 2026-12-06: static H1 reproduces exactly on the original execution cache.** H1 used the original execution cache (archived runner commit `25fc4a0`); the earlier audit used an alternative local template cache. 24 of the 27 template cache files differ in bytes between the two cache sets; only `layer00_*` and `item_ids.npy` match. Replaying the same strict checks against the original execution cache gives **0/26 mean-direction failures (max difference 0) and 0/1,352 transfer-AUC failures (max difference 0)**; the maximum cosine difference is 1.6×10⁻¹⁵. The 17 strict failures therefore come from the cache used by the audit, not from H1's code or saved outputs. The [original-cache replay](#original-cache-replay) section gives details. Recovery remains unverified, because its erased states and fitted weights were not exported.

| Scientific summary | Saved H1 | Current-cache recomputation |
|---|---:|---:|
| Mean class-mean-direction cosine: subject L1–6 versus last L7–11 | 0.195487 | 0.195486 |
| Mean cosine above the corresponding permutation-null 95th percentile | 0.019454 | 0.019451 |
| Mean transfer AUC over those cells | 0.695596 | 0.695594 |

The original conclusion remains: early subject and late last-token class-mean directions are mostly distinct; transfer remains partly effective despite weak alignment. These quantities concern class-mean geometry, not logistic-weight geometry or behavioral causal shares.

## Historical runner and execution records

- The first and only committed H1 runner version in the locally available Git history is `25fc4a090288bc3215476b2e62069e87add5b53b`, dated 2026-12-04 20:58:23 −05:00. The current runner differs only in `plot`; every non-plot AST statement matches the archived version.
- The historical activation loader and current `src/activations.py` are byte-identical. The documented cache writer stores float16, the loader converts to float32, and H1's mean-difference/AUC helpers explicitly convert to float64. A float32 loader return does not restore precision lost in float16 storage.
- The dataset, exported original logistic directions, saved H1 mean directions, direction-pair table, recovery table and both metadata files are byte-identical to their versions in that commit. SHA-256 comparisons are in `historical_files.csv`.
- `static_metadata.json` records 985 train, 238 test, 200 permutations and the random-direction scale. It has **no execution timestamp, source hash, cache hash, cache dtype or package versions**.
- `recovery_layer07_metadata.json` records model revision `50f5173d932e8e61f858120bcb800b97af589f46`, MPS, the original layer-7 eraser, completion `2026-12-04 20:43` (timezone unspecified), and a clean-versus-cache maximum absolute difference of **0.0078086853**. That is an execution-recorded discrepancy, not an exact cache-match assertion. The erased states and fitted recovered weights were not exported.

The committed runner is evidence of the archived implementation, not proof of the exact bytes executed before the commit. The original static-cache model revision is not independently recorded in H1 metadata.

## Available caches

`cache_inventory.csv` inventories **99 current cache/manifest files**, including shape, on-disk dtype, SHA-256, modification time and filesystem birth time. The times below are UTC. These filesystem timestamps are not authenticated model-extraction times and can reflect copying or restoration.

| Current cache | Dtype and shape | Observed filesystem modification date | Relevance |
|---|---|---|---|
| `template/layer00_last.npy` through `layer12_last.npy` | float16, each 1427 × 768 | 2026-11-04 | Complete H1 clean last-token input |
| `template/layer00_subj.npy` through `layer12_subj.npy` | float16, each 1427 × 768 | 2026-11-28 | Complete H1 clean subject input |
| `template/item_ids.npy` | int64, 1427 | 2026-11-04 | Original row alignment |
| `patching_float32/{subj,last}.npy` | float32, each 13 × 1460 × 768 | See inventory | Strict-pair pool; not H1's original cohort |
| `source_recovery_float32/L7_none_erased0_prior0.npz` | float32 states at L7/L8/L12, each 1343 × 768 | See inventory | Clean PP/RC subset; incomplete H1 layer/cohort coverage |
| Other source-recovery, all-token and head-validation caches | float32, condition-specific shapes | See inventory | Different conditions or representations; not historical H1 states |

The local `neuro240` tree contains no second complete template cache or archived H1 erased-state cache. Ignored activation files are absent from Git history. This search does not establish that an external drive, another computer or cloud storage lacks a copy.

On matched PP/RC rows, later clean float32 states differ from the float16 template cache by maximum absolute values **0.003981 at L7, 0.007877 at L8 and 0.003920 at L12**. Requantizing those float32 states reproduces approximately **95.38%, 93.49% and 98.81%** of template coordinates respectively. Thus they are not exact unquantized counterparts of every current template value. Different extraction numerics or batch/device history may contribute; these comparisons cannot reconstruct the missing original H1 cache.

## The 17 strict failures

The existing consolidation has **16 mean-vector checks and one aggregate transfer-AUC check** failing. It does not report 17 failed scientific hypotheses.

| Check group | Failing cells |
|---|---|
| Training class-mean direction, subject | L2–12: 11 checks |
| Training class-mean direction, last | L8–12: 5 checks |
| Transfer AUC over the full table | One aggregate check over 1,352 entries |

These coordinate failures concern **class-mean directions**, not exported logistic weights. Subject L0–1 and last L0–7 pass their original coordinate tolerance. Maximum coordinate difference is **0.000269944**, at subject L10/L12. All 26 saved/recomputed mean directions have cosine at least **0.99999999618**.

The existing AUC check uses **saved directions on current test states**: 90/1,352 entries exceed the original `atol=2e−6, rtol=1e−6` bound. All 90 have a **last-token destination**; none have a subject destination. There are 31 logistic and 59 class-mean entries. Destination L0 has 26 mismatches and the largest difference, **0.001200480** (0.120048 AUC percentage points); other destination layers have maximum discrepancies no larger than 0.000211849. `saved_direction_failure_distribution.csv` gives the full distribution.

A separate sensitivity analysis **recomputes the mean directions as well as test readouts**: 102 entries exceed the same bound, with maximum AUC difference **0.001129864**. Its different mismatch count is expected because both source mean directions and destination states enter that comparison. It must not be substituted for the original 90-entry fixed-direction replay. The grouped results are in `auc_failure_distribution.csv`.

## Scientific sensitivity and remaining uncertainty

The complete current-cache static analysis recomputes all 1,352 cosine/AUC cells and the original 200 shared training-label permutations (seed 0). Maximum pairwise cosine change is **1.25322×10⁻⁵**. The headline block averages above remain unchanged at their reported precision. Logistic-direction geometry is unchanged because its exported weights are unchanged. Last-token L6→L7 cosine is 0.576638 saved versus 0.576637 current; L7→L8 is 0.901488 in both. Greater late subject/last alignment is also preserved. One documentation overstatement is corrected: transfer AUC over subject L9–11 × last L9–11 is **0.818–0.955**, not uniformly ≥0.9. This range is already present in the original saved table and is not a new cache-related change.

For recovery, a complete rerun is not possible without the original erased states and fitted recovered weights. A limited reference-sensitivity calculation holds the unexported recovered vector fixed and changes only its clean reference. At L8–11, the saved recovered/clean class-mean norm ratios **0.337262, 0.286772, 0.407742, 0.337713** remain effectively unchanged (new L11 ratio rounds to 0.337712). The largest possible cosine change from this reference replacement is below **3.7×10⁻⁵**. These are reference-sensitivity bounds, **not** fresh recovery measurements. Recovered probe accuracies, recovered logistic directions and the erasure trajectory have not been independently reconstructed. Layer 12 retains its existing high-norm qualification.

Changing mean accumulation on the current caches between float16, float32 and float64 does not recover the saved nonmatching vectors. Float16 accumulation introduces substantially larger errors; float32 and float64 both retain discrepancies. The difference therefore cannot be established as merely the loader's dtype conversion or fixed by changing accumulation precision. Missing historical input hashes prevent deciding among different cache bytes, extraction history or an unrecorded execution variant. AUC can additionally be sensitive to near-tied score rankings and numerical backends; this is a possible explanation, not a verified cause here.

**Conclusion:** current-cache recomputation supports the original static scientific interpretation, but does not resolve exact execution provenance. Keep the strict failures and the PARTIAL status. Do not present float16 quantization as a proven sole cause or treat the recovery-reference bound as a full recovery rerun.

## Original-cache replay

`src/h1_original_cache_check.py` repeats the strict static checks (same tolerances: mean directions `atol=1e-5, rtol=1e-6`; AUC `atol=2e-6, rtol=1e-6`) against the local `acts/pythia-160m/template/` cache, without modifying any file above. Outputs are in `original_cache/`:

- `cache_hashes.csv`: SHA-256 of all 27 template cache files on the original machine, beside the hashes from `cache_inventory.csv`.
- `mean_direction_replay.csv`: all 26 training class-mean directions; every check passes with zero difference.
- `pair_replay.csv`: all 1,352 cosine/transfer-AUC pairs; every AUC check passes with zero difference.
- `summary.json`: totals and scope.

Both caches are float16 activations of the same 1,427 template items; they were extracted separately on the two machines. That separate extraction explains why the earlier replay did not match exactly. The exact source of the byte differences (device, batching, library versions) is not recorded. Static H1 conclusions hold on both caches. The recovery analysis (recovered class-mean cosines 0.55–0.89 and norm ratios 29–41% at layers 8–11) remains a single unreplicated run until its states and weights are regenerated and saved.

```bash
.venv/bin/python -m src.h1_original_cache_check
```

## Outputs and reproduction

- `historical_files.csv`, `source_history.txt`: historical/current source and artifact identities.
- `cache_inventory.csv`: current cache identities, dtypes, shapes and filesystem timestamps.
- `strict_failures.json`: the original 17 strict failures.
- `saved_direction_failure_distribution.csv`: original fixed-direction replay breakdown.
- `current_cache_direction_pairs.csv`, `auc_failure_distribution.csv`: complete current-cache static sensitivity.
- `scientific_conclusions.csv`: headline comparisons.
- `recovery_reference_sensitivity.csv`: fixed-recovered-vector reference sensitivity only.
- `mean_accumulation_sensitivity.csv`, `float32_subset_comparison.csv`: precision and matched-row diagnostics.
- `audit.json`: methods, hashes, seed and summary values.

From the repository root, with existing ignored caches available:

```bash
.venv/bin/python -m src.audit_h1_cache
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_geometry.py tests/test_evidence.py
```

The audit reads saved activations and Git history. It performs no model inference, activation extraction or new probe fitting, and leaves original H1 outputs intact.
