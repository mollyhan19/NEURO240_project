"""Audit helpers for the P1 tokenization check (src/run_tokenization.py)."""
import pandas as pd

from src.run_tokenization import affected_mask, audit


class SplitTokenizer:
    """Splits only the words listed in `split`."""
    split = {'geese': ['Ġge', 'ese'], 'benches': ['Ġb', 'enches']}
    def tokenize(self, text):
        w = text.strip()
        return self.split.get(w, ['Ġ' + w])


def frame():
    return pd.DataFrame(dict(prefix=['The geese near the benches', 'The dog near the cats', 'The dogs near the benches'],
                             subject=['geese', 'dog', 'dogs'], attractor=['benches', 'cats', 'benches'],
                             split=['train', 'test', 'test']))


def test_audit_lists_multi_token_words_by_role_and_split():
    table = audit(SplitTokenizer(), frame())
    assert set(table.word) == {'geese', 'benches'}
    assert table[(table.word == 'benches') & (table.split == 'test')].n_items.item() == 1
    assert table[table.word == 'geese'].role.tolist() == ['subject']


def test_affected_mask_flags_subject_or_attractor():
    assert affected_mask(frame(), ['geese', 'benches']).tolist() == [True, False, True]
