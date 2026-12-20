"""Tiny interprocess checks. No model or network access."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from muse_weight_io import model_io


def test_reentrant_and_exception_safe():
    with pytest.raises(ValueError):
        with model_io(), model_io():
            raise ValueError
    with model_io():
        pass


@pytest.mark.skipif(os.name != "nt", reason="Windows named mutex")
def test_conflict_and_release():
    probe = """
from muse_weight_io import MuseBusyError, model_io
try:
    with model_io():
        pass
except MuseBusyError:
    raise SystemExit(75)
"""
    def child():
        return subprocess.run([sys.executable, "-B", "-c", probe],
                              cwd=Path(__file__).parent, timeout=15).returncode

    assert child() == 0
    from muse_weight_io import _mutex
    for name in (r"Global\Strata.Muse.Launch.v1", r"Global\Strata.Muse.GgufIO.v1"):
        with _mutex(name):
            assert child() == 75
        assert child() == 0
    with model_io():
        assert child() == 75
        with model_io():
            assert child() == 75
        assert child() == 75
    assert child() == 0
