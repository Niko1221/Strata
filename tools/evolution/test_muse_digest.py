"""Exercise the same exclusive reader on disposable bytes only."""
import hashlib
import mmap
import os

import pytest

from muse_digest import MIB, MuseBusyError, digest


@pytest.mark.parametrize("length", [0, 1, 65535, 65536, MIB - 1, MIB, MIB + 1, 2*MIB + 37])
def test_exact_and_tail(tmp_path, length):
    path = tmp_path / "検査.gguf"
    data = bytes(range(251)) * (length // 251) + bytes(range(length % 251))
    path.write_bytes(data)
    seen = []
    assert digest(path, progress=lambda n, size, _: seen.append((n, size))) == hashlib.sha256(data).hexdigest()
    assert seen == ([(length, length)] if length else [])


@pytest.mark.skipif(os.name != "nt", reason="Windows exclusive open")
def test_handles_and_views(tmp_path):
    p = tmp_path / "weights.gguf"
    data = b"tiny" * 1000
    p.write_bytes(data)
    with p.open("rb") as handle:
        with pytest.raises(MuseBusyError):
            digest(p)
        view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        assert view[0] == ord("t")
        with pytest.raises(MuseBusyError):
            digest(p)
    finally:
        view.close()

    def check(*_):
        with pytest.raises(PermissionError):
            p.read_bytes()
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        digest(p, progress=check)
    assert digest(p) == hashlib.sha256(data).hexdigest()


def test_reject_rate(tmp_path):
    with pytest.raises(ValueError):
        digest(tmp_path / "missing", mib_per_s=0)


@pytest.mark.skipif(os.name != "nt", reason="Windows model handles")
@pytest.mark.parametrize("suffix", [".GGUF", ".qsa", ".mgjt"])
def test_comparison_uses_exclusive_reader(tmp_path, suffix):
    from muse_compare import digest as comparison_digest

    path = tmp_path / ("probe" + suffix)
    data = bytes(range(100))
    path.write_bytes(data)
    with path.open("rb"), pytest.raises(MuseBusyError):
        comparison_digest(path)
    assert comparison_digest(path) == hashlib.sha256(data).hexdigest()
