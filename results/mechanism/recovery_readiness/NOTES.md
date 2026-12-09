# Model identity and throughput benchmarks

These records document checkpoint/tokenizer identity, environment compatibility and bounded inference throughput. The scientific intervention results are in [recovered patching](../recovered_patching/NOTES.md); execution and cache requirements are in the [reproduction guide](../../../docs/reproducibility.md).

`model_verification.json` records the exact pinned revision and resolved file hashes. `benchmark_eager.json` records float32 eager-attention timing and compatibility with the PP/RC conditioned cache. `benchmark_default.json` uses a different sampled batch/backend; the two records are not an isolated attention-backend comparison. Clean/LEACE timings use synchronized repetitions after warmup, while extraction has a single observation per device. These are environment benchmarks, not independent causal experiments or guarantees of full-run CPU time.
