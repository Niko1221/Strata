import importlib
from pathlib import Path
import sys

import pytest

_saved = sys.path[:]
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    compare = importlib.import_module("muse_julietta_vocab").compare
finally:
    sys.path[:] = _saved


BASE = [
    ("tokenizer.ggml.model", b"gpt2"),
    ("tokenizer.ggml.tokens", b"a b c"),
    ("tokenizer.ggml.merges", b"a b"),
]


def test_exact_token_and_template_checks():
    assert compare(BASE, [("general.name", b"x"), *reversed(BASE)])["exact"]
    for i, (key, _) in enumerate(BASE):
        changed = BASE.copy()
        changed[i] = (key, b"different")
        result = compare(BASE, changed)
        assert not result["exact"] and result["mismatch"] == [key]
    assert not compare(BASE, [*BASE, ("tokenizer.chat_template", b"custom")])["exact"]


def test_ambiguous_tables_are_errors():
    with pytest.raises(ValueError, match="duplicate"):
        compare(BASE, BASE + BASE)
    with pytest.raises(ValueError, match="missing"):
        compare(BASE, BASE[:-1])
