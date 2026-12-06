"""Source provenance checks distinguish documentation changes from changed computation."""
from src.validate_evidence import executable_digest


def test_executable_digest_ignores_docstrings_but_retains_computation(tmp_path):
    original=tmp_path/'original.py'
    documented=tmp_path/'documented.py'
    changed=tmp_path/'changed.py'
    original.write_text('"""Original documentation."""\ndef value():\n    """Original function description."""\n    return 7\n')
    documented.write_text('"""Public documentation."""\n# Explanatory comment\ndef value():\n    """Revised description."""\n    return 7\n')
    changed.write_text('"""Public documentation."""\ndef value():\n    return 8\n')
    assert executable_digest(original)==executable_digest(documented)
    assert executable_digest(original)!=executable_digest(changed)


def test_rendering_variant_preserves_all_non_rendering_code():
    from src.validate_evidence import rendering_digest
    old='def score():\n return 7\ndef plot():\n return "old label"\n'
    cosmetic='def score():\n return 7\ndef plot():\n return "new label"\n'
    scoring_change='def score():\n return 8\ndef plot():\n return "new label"\n'
    assert rendering_digest(old,['plot'])==rendering_digest(cosmetic,['plot'])
    assert rendering_digest(old,['plot'])!=rendering_digest(scoring_change,['plot'])
