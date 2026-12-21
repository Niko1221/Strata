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


def test_current_moe_throughput_floors():
    from muse_compare import meets_target

    def check(pp, tg, dense_pp=170, dense_tg=26):
        return meets_target({"dense": dict(prefill=dense_pp, decode=dense_tg),
                             "candidate": dict(prefill=pp, decode=tg)})

    assert check(2000, 150)
    assert not check(1999.99, 151)
    assert not check(2001, 149.99)
    assert not check(2100, 151, dense_pp=2101)
    assert not check(2000, 151, dense_tg=152)
    assert not check(float("inf"), 151)
    assert not check(2001, 151, dense_pp=float("nan"))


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


def test_compact_publication_offline(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    api = Mock()
    api.whoami.return_value = {"name": "zapabobouj"}
    model = tmp_path / "model"
    model.write_bytes(b"fixture")
    receipt = dict(candidate=upload.digest(model))
    result = dict(exact=True, speed_target=True, julietta_sha256=None, rates={},
                  kl=dict(rows=2, exact_rows=2, max_kl=0), flags=["private-path"])
    license_file = tmp_path / "LICENSE"
    license_file.write_bytes(b"license fixture")
    monkeypatch.setattr(upload, "LICENSE_SHA", upload.digest(license_file))
    api.model_info.return_value = SimpleNamespace(sha="changed", siblings=[])
    with pytest.raises(ValueError, match="remote changed"):
        upload.publish_compact(api, model, receipt, result)
    api.create_commit.assert_not_called()
    with pytest.raises(ValueError, match="license"):
        upload.release_files(receipt, result, b"bad")
    with pytest.raises(ValueError, match="unqualified"):
        upload.release_files(receipt, dict(result, exact=False), license_file.read_bytes())
    from muse_peer_bench import PEERS, RATIO
    with pytest.raises(ValueError, match="whole-engine"):
        upload.release_files(receipt, result, license_file.read_bytes())
    receipt["comparison"] = dict(minimum_ratio=RATIO, manifest_sha256="c" * 64,
                                 ratios={n: dict(prefill=RATIO, decode=RATIO) for n in PEERS})
    files = upload.release_files(receipt, result, license_file.read_bytes())
    assert b"private-path" not in files["verification.json"]
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    monkeypatch.setattr(hub, "hf_hub_download", lambda repo, name, revision: str(tmp_path / name))
    item = SimpleNamespace(rfilename=upload.COMPACT_NAME, size=7, lfs=SimpleNamespace(sha256=receipt["candidate"]))
    api.model_info.side_effect = [SimpleNamespace(sha=upload.REVIEWED_HEAD, siblings=[]),
                                  SimpleNamespace(siblings=[item])]
    api.create_commit.return_value.oid = "new"
    upload.publish_compact(api, model, receipt, result)
    call = api.create_commit.call_args.kwargs
    assert call["parent_commit"] == upload.REVIEWED_HEAD
    assert {op.path_in_repo for op in call["operations"]} == {*files, upload.COMPACT_NAME}


def test_dual_gpu_evidence(tmp_path):
    text = ("CUDA 0 PCI 0000:04:00.0, CUDA 1 PCI 0000:01:00.0\n"
            "CUDA 0 NVIDIA GeForce RTX 3080 layers [0,20), CUDA 1 NVIDIA GeForce RTX 5060 Ti layers [20,52)\n"
            "CUDA 0 Muse QSA loaded 5 layers\nCUDA 1 Muse QSA loaded 8 layers\n")
    for name in ("dense", "dense-forced", "candidate", "candidate-forced"):
        path = tmp_path / (name + ".log")
        path.write_text(text)
    assert upload.placement_evidence(tmp_path, True)[1]["start"] == 20
    with pytest.raises(ValueError, match="unexpected QSA"):
        upload.placement_evidence(tmp_path, False)
    for bad in (text.replace("01:00", "04:00"), text.replace("01:00", "02:00"),
                text.replace("8 layers", "7 layers"), text.replace("[20,", "[22,")):
        path.write_text(bad)
        with pytest.raises(ValueError):
            upload.placement_evidence(tmp_path, True)
