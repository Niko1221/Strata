"""Offline checks for matched inputs, bounded Q4_K reversal and publication."""
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from muse_compare import parse, speeds
from muse_q4_experts import convert, write_stack
import publish_muse_moe4 as upload
from verify_muse_q4 import unpack_down, unpack_rows


def test_multi_stripe():
    n = 129
    rng = np.random.default_rng(42)
    data = rng.integers(0, 256, (n, 78, 144), dtype=np.uint8)
    data[:, :, :4].view("<f2")[:] = [0.125, 0.625]
    source = BytesIO(b"test" + data.tobytes())
    packed = BytesIO()
    packed.write(b"prefix")
    t = SimpleNamespace(dense=SimpleNamespace(offset=4), role="down", n_embd=n)
    write_stack(source, packed, 0, t, 1 << 20)
    assert packed.tell() == 6 + 4*n*20*144
    assert b"".join(unpack_down(packed, 6, n)) == data.tobytes()
    packed.seek(-1, 2)
    packed.write(b"x")
    with pytest.raises(ValueError, match="padding"):
        list(unpack_down(packed, 6, n))


def test_short_or_changed_input(tmp_path):
    with pytest.raises(EOFError):
        list(unpack_rows(BytesIO(b"short"), 0, 256))
    source = tmp_path / "input"
    source.write_bytes(b"invalid")
    target = tmp_path / "output"
    with pytest.raises(ValueError, match="pinned"):
        convert(source, target)
    assert not target.exists()


def test_measurement_protocol():
    requests = [((1, 2), 2)] * 4
    trace = "READY 4096 stop\n" + "T 1\nT 2\nDONE 2 2 5 10 length\n" * 4
    rows = parse(trace, requests, 8)
    rows[0]["tg_ms"] = 9999
    assert speeds(rows, 2, 2) == {"prefill": 400, "decode": 100}
    for broken in ("", trace[:-30], trace.replace("T 2", "T 999"), trace.replace("5 10", "nan 10"),
                   trace.replace("length", "cancel"), trace.replace("DONE 2 2", "DONE 2 1")):
        with pytest.raises(ValueError):
            parse(broken, requests, 8)


def test_publish_refuses_mismatched_remote(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"sample")
    api = Mock()
    item = SimpleNamespace(rfilename=upload.COMPACT_NAME, size=6, lfs=SimpleNamespace(sha256="wrong"))
    api.model_info.return_value = SimpleNamespace(siblings=[item])
    with pytest.raises(ValueError, match="differs"):
        upload.publish(api, path, upload.COMPACT_NAME, "expected")
    api.upload_file.assert_not_called()


def test_publish_uses_reviewed_parent(tmp_path):
    path = tmp_path / "model"
    path.write_bytes(b"sample")
    api = Mock()
    item = SimpleNamespace(rfilename=upload.COMPACT_NAME, size=6, lfs=SimpleNamespace(sha256="ok"))
    api.model_info.side_effect = [SimpleNamespace(sha="before", siblings=[]), SimpleNamespace(siblings=[item])]
    upload.publish(api, path, upload.COMPACT_NAME, "ok")
    assert api.upload_file.call_args.kwargs["parent_commit"] == "before"
    assert api.upload_file.call_args.kwargs["path_in_repo"] == upload.COMPACT_NAME


@pytest.mark.parametrize("exact,fast", [(False, True), (True, False)])
def test_publication_stops_before_network(tmp_path, monkeypatch, exact, fast):
    path = tmp_path / "mock"
    path.write_bytes(b"mock")
    monkeypatch.setattr(upload, "validate", lambda p: ("Q4_K", upload.COMPACT_NAME))
    check = Mock()
    monkeypatch.setattr(upload, "verify", check)
    monkeypatch.setattr(upload, "measure", lambda *a: {"exact": exact, "speed_target": fast})
    args = SimpleNamespace(dense=path, engine=path, evidence=tmp_path / "test", publish_sha256=upload.digest(path),
                           device=0, gpus=None, qsa_index="off", vram_only=True)
    with pytest.raises(ValueError, match="target missed"):
        upload.qualify(path, args)
    check.assert_called_once_with(path, path, upload.DENSE_SHA)


def test_interrupted_run_keeps_partial_trace(tmp_path, monkeypatch):
    import subprocess
    from muse_compare import execute

    def interrupted(cmd, *, stdout, **kwargs):
        stdout.write(b"READY 4096 stop\nPP 1 2 0 0\n")
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(subprocess, "run", interrupted)
    base = tmp_path / "interrupted"
    with pytest.raises(subprocess.TimeoutExpired):
        execute(tmp_path, tmp_path, [], [((1, 2), 2)], base, 8)
    assert base.with_suffix(".protocol").read_bytes().endswith(b"PP 1 2 0 0\n")
    assert not (tmp_path / "result.json").exists()
