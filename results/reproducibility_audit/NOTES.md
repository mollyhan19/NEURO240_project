# Validation records

These saved records support numerical, bibliographic and artifact verification. They are not additional experiments. Scientific conclusions and methods are described in the [report](../../docs/report.md), [results catalogue](../README.md) and [reproduction guide](../../docs/reproducibility.md).

- `omitted_results.csv`: BLiMP and selectivity summaries, with source selectors.
- `preservation.csv`: source/output identities used for consistency checks.
- `validation.json`: saved test and data-validation outcomes, qualified by their recorded scope.
- `archived_sources/`: rendering source required to identify the saved figure version.

Large activation files are ignored and are not supplied by a repository clone. Current validation commands distinguish committed saved-artifact checks from checks requiring those caches.
