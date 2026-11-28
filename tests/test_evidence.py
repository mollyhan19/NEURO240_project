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
