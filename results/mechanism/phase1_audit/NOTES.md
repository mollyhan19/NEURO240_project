# Saved-result consistency checks

This directory retains numerical validation, artifact identities and cache-dependent consistency records. Use the [results catalogue](../../README.md) for scientific findings and the [reproduction guide](../../../docs/reproducibility.md) for current commands and input requirements.

`audit.json` records individual checks and their scope. `evidence.csv` maps values to source outputs. Cache inventories identify required activation inputs; large arrays are ignored rather than distributed. Strict cache-dependent differences remain qualified in the records and are not converted into passing checks by changing tolerances. Saved-output consistency is distinct from exact model execution or a biological/mechanistic conclusion.
