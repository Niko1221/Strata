"""Model-free checks of the experimental release reader and proof inputs."""

import hashlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from muse_digest import MIB
from muse_release_check import Checked, unstack
from muse_release_gate import unfence
from publish_muse_experimental import SerialUpload


class Blocks:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.length = len(data)

    def read_block(self):
        a = self.pos
        self.pos = min(self.pos + MIB, self.length)
        return self.data[a : self.pos]

    def rewind(self):
        self.pos = 0

    def skip_to(self, n):
        assert n % MIB == 0 and self.pos <= n <= self.length
        self.pos = n


def test_upload_seek_and_replay():
    data = bytes(range(251)) * 13001
    fp = SerialUpload(Blocks(data), rate=256)
    assert fp.read(512) == data[:512]
    fp.seek(0)
    assert hashlib.file_digest(fp, "sha256").digest() == hashlib.sha256(data).digest()
    for i in (0, 1, 2 * MIB + 4, MIB - 12, 62, len(data) - 1):
        fp.seek(i)
        assert fp.read(83) == data[i : i + 83]
    fp.seek(-5, io.SEEK_END)
    assert fp.read() == data[-5:]
    assert fp.seek(-33, io.SEEK_CUR) == len(data) - 33
    with pytest.raises(OSError):
        fp.seek(len(data) + 1)


def test_upload_refuses_whole_model_read():
    stream = Blocks(b"")
    stream.length = 30 << 30
    with pytest.raises(OSError, match="unbounded"):
        SerialUpload(stream).read()


def test_upload_checks_every_block_against_sdk_pass_including_retries():
    raw = bytearray(b"A" * MIB + b"B" * MIB + b"end")
    stream = Blocks(raw)
    with SerialUpload(stream, rate=256) as fp:
        fp.read(512)
        fp.seek(0)
        with pytest.raises(ValueError, match="incomplete SDK digest"):
            fp.begin_transfer()
        assert hashlib.file_digest(fp, "sha256").digest() == hashlib.sha256(raw).digest()
        fp.seek(0)
        assert fp.progress()["read_bytes"] == len(raw)
        fp.begin_transfer()
        assert fp.progress()["read_bytes"] == 0
        assert fp.read(MIB + 4) == raw[:MIB + 4]
        raw[0] ^= 1
        fp.seek(0)
        with pytest.raises(ValueError, match="model block changed"):
            fp.read(1)
        fp.seek(MIB)
        assert fp.read(1) == b"B"
        raw[-1] ^= 1
        fp.seek(-1, io.SEEK_END)
        with pytest.raises(ValueError, match="model block changed"):
            fp.read(1)


def test_upload_counts_backpressure_without_bursting_after_a_delay(monkeypatch):
    import publish_muse_experimental as pub

    clock = [0.0]

    def advance(delay):
        clock[0] += delay

    monkeypatch.setattr(pub, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=advance))
    with SerialUpload(Blocks(bytes(4 * MIB)), rate=64) as fp:
        fp.read(MIB)
        fp.read(MIB)
        assert clock[0] == 1 / 64
        advance(1.0)
        fp.read(MIB)
        assert clock[0] == 1 + 1 / 64
        fp.read(MIB)
        assert clock[0] == 1 + 2 / 64


def test_release_disk_reserve_checked_during_both_passes(monkeypatch):
    import muse_release_check as audit
    import publish_muse_experimental as pub

    def stop():
        raise OSError("disk reserve")

    monkeypatch.setattr(audit, "check_disk_reserve", stop)
    monkeypatch.setattr(pub, "check_disk_reserve", stop)
    reader = Checked(SimpleNamespace(read=io.BytesIO(b"abc").read, pos=32 * MIB), "test")
    with pytest.raises(OSError, match="disk reserve"):
        reader.read(3)
    with SerialUpload(Blocks(b"abc"), rate=256) as stream:
        stream.traffic = 32 * MIB - 1
        with pytest.raises(OSError, match="disk reserve"):
            stream.read(3)


def test_down_buffer_is_reused_without_carrying_over_earlier_layers():
    rows = 2
    size = 4 * rows * 20 * 144
    raw = bytearray(2 * size)
    raw[6] = 7
    raw[size + 6] = 13
    reader = Checked(SimpleNamespace(read=io.BytesIO(raw).read, pos=0), "test")
    buf = reader.down_buffer
    for expected in (7, 13):
        data = b"".join(unstack(reader, "down", size, rows))
        assert reader.down_buffer is buf and len(buf.getbuffer()) == size
        assert len(data) == rows * 78 * 144
        assert data[6] == expected and sum(data) == expected
    assert reader.digest.hexdigest() == hashlib.sha256(raw).hexdigest()


def test_unpack_checks_padding_and_preserves_dense_order():
    rows = 3
    dense = np.zeros((rows, 78, 144), dtype=np.uint8)
    dense[:, :, 6] = np.arange(78)
    dense[:, :, :4].view("<f2")[:] = 0.0625
    source = np.zeros((4, rows, 20, 144), dtype=np.uint8)
    for i, (start, count) in enumerate(((0, 20), (20, 20), (40, 19), (59, 19))):
        source[i, :, :count] = dense[:, start : start + count]
    source[:, :, :, :4].view("<f2")[:] *= 4

    def recover():
        raw = source.tobytes()
        reader = Checked(SimpleNamespace(read=io.BytesIO(raw).read, pos=0), "down")
        out = b"".join(unstack(reader, "down", len(raw), rows))
        assert reader.digest.hexdigest() == hashlib.sha256(raw).hexdigest()
        return out

    assert recover() == dense.tobytes()
    source[2, 0, 19, 8] = 1
    with pytest.raises(ValueError, match="padding"):
        recover()


def test_raw_wrapper_only():
    assert unfence("\x60\x60\x60html\n<div>a</div>\n\x60\x60\x60") == b"<div>a</div>"
    assert unfence("  <svg></svg>\n") == b"  <svg></svg>\n"
    assert unfence("incomplete <html>") == b"incomplete <html>"


def test_pi_does_not_get_a_solution_hint():
    from muse_release_bench import PI_PROMPT, pi_checks

    assert "3.05" in PI_PROMPT and "3.1415" in PI_PROMPT and "前提にしてはいけません" in PI_PROMPT
    assert all(s not in PI_PROMPT for s in ("正十二角形", "正12角形", "正方形", "アルキメデス"))
    assert pi_checks("3.1415だから3.05より大きい")["mathematical_review"] == "pending"


def test_gate_rejects_edited_text_or_partial_generation(tmp_path):
    from muse_release_gate import inspect_run, QSA_SHA
    from muse_release_bench import pi_checks
    import json

    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf8")

    problem = {"pi": [[3, 4], 32]}
    text = "模擬出力"
    info = {"arm": "moe", "model_sha256": "mock", "qsa_sha256": QSA_SHA, "pci": "a,b"}
    report = {"exit": 0, "gpu_layers": ["left", "right"], "setup": info, "score": {"pi": {"checks": pi_checks(text)}}}
    write("setup.json", info)
    write("result.json", report)
    write("requests.json", problem)
    write("pi.json", [7, 8])
    prompt = "READY 256 stop\nT 7\nT 8\nDONE 2 2 3.2 4.5 stop\n"
    (tmp_path / "output.protocol").write_text(prompt, encoding="ascii")
    (tmp_path / "native.log").write_text("Muse QSA loaded 4 layers\nMuse QSA loaded 9 layers\nPCI a\nPCI b\nMuse direct GGUF read: 1024\n", encoding="utf8")
    (tmp_path / "pi.txt").write_bytes(text.encode())
    tk = SimpleNamespace(special_ids={"tokenizer.ggml.eos_token_id": 8, "tokenizer.ggml.eot_token_id": 9}, decode=lambda *args, **kwargs: text)
    assert inspect_run(tmp_path, tk, problem, "moe", "mock")[2]["pi"]["stopped"]
    (tmp_path / "output.protocol").write_text(prompt.replace("3.2 4.5 stop", "3.2 4.5 length"), encoding="ascii")
    with pytest.raises(ValueError, match="invalid completion|finish reason"):
        inspect_run(tmp_path, tk, problem, "moe", "mock")
    (tmp_path / "output.protocol").write_text(prompt, encoding="ascii")
    (tmp_path / "pi.txt").write_bytes(b"edited")
    with pytest.raises(ValueError, match="response mismatch"):
        inspect_run(tmp_path, tk, problem, "moe", "mock")
    (tmp_path / "output.protocol").write_text(prompt.replace("T 8", "T 10"), encoding="ascii")
    with pytest.raises(ValueError, match="clean stop"):
        inspect_run(tmp_path, tk, problem, "moe", "mock")


def test_hub_upload_stream_and_multipart_retries():
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.lfs import SliceFileObj

    data = bytes(range(251)) * 17001
    with SerialUpload(Blocks(data), rate=256) as fp:
        op = hub.CommitOperationAdd(path_in_repo="sample.gguf", path_or_fileobj=fp)
        assert op.upload_info.size == len(data)
        assert op.upload_info.sha256 == hashlib.sha256(data).digest()
        assert op.upload_info.sample == data[:512] and fp.tell() == 0
        fp.begin_transfer()
        with op.as_file() as handle:
            for start in (0, MIB + 13, 0, 2 * MIB + 26, 3 * MIB + 39, 4 * MIB + 52):
                with SliceFileObj(handle, start, MIB + 13) as part:
                    want = data[start : start + MIB + 13]
                    assert b"".join(iter(lambda: part.read(16384), b"")) == want
                    part.seek(0)
                    assert part.read(97) == want[:97]
        assert fp.tell() == 0


def test_public_readback_checks_bytes_and_ignores_local_auth(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    import publish_muse_experimental as pub

    commit = "b" * 40
    target = tmp_path / "README.md"
    target.write_bytes(b"data")
    weight = SimpleNamespace(rfilename=pub.COMPACT_NAME, size=15990857600, lfs=SimpleNamespace(sha256=pub.COMPACT_SHA))

    def info(repo_id, **kwargs):
        assert repo_id == pub.REPO
        assert kwargs == {"revision": commit, "files_metadata": True, "token": False}
        return SimpleNamespace(sha=commit, private=False, siblings=[weight])

    def download(repo_id, name, **kwargs):
        assert repo_id == pub.REPO and name == target.name
        assert kwargs == {"revision": commit, "token": False, "force_download": True}
        return str(target)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    api = SimpleNamespace(model_info=info)
    pub.readback(api, commit, {target.name: b"data"})
    with pytest.raises(ValueError, match="remote asset differs"):
        pub.readback(api, commit, {target.name: b"other"})
    weight.lfs.sha256 = "0" * 64
    with pytest.raises(ValueError, match="remote weight mismatch"):
        pub.readback(api, commit, {target.name: b"data"})


def test_checkpoint_receipt_requires_all_tensors_and_routers(tmp_path, monkeypatch):
    import json
    from muse_release_gate import validate_checkpoints, identity, COMPACT_SHA, DENSE_SHA, WEIGHT_SIZES

    dense = tmp_path / "dense.gguf"
    moe = tmp_path / "moe.gguf"
    dense.write_bytes(b"source")
    moe.write_bytes(b"model")
    monkeypatch.setitem(WEIGHT_SIZES, "dense", dense.stat().st_size)
    monkeypatch.setitem(WEIGHT_SIZES, "moe", moe.stat().st_size)
    meta = dict(source_sha256=DENSE_SHA, moe_metadata_sha256="x", tensors={str(i): "t" for i in range(731)})
    src = dict(meta, kind="dense", identity=identity(dense), sha256=DENSE_SHA, routers=0, matched=False)
    out = dict(meta, kind="moe", identity=identity(moe), sha256=COMPACT_SHA, routers=52, matched=True)
    (tmp_path / "dense-integrity.json").write_text(json.dumps(src), encoding="utf8")
    for change in ({"routers": 51}, {"tensors": {"0": "t"}}, {"matched": False}, {"moe_metadata_sha256": "y"}):
        (tmp_path / "moe-integrity.json").write_text(json.dumps({**out, **change}), encoding="utf8")
        with pytest.raises(ValueError, match="incomplete reversible conversion"):
            validate_checkpoints(dense, moe, tmp_path)
    (tmp_path / "moe-integrity.json").write_text(json.dumps(out), encoding="utf8")
    assert validate_checkpoints(dense, moe, tmp_path)["restored_tensors"] == 731
    from muse_release_bench import checked_identity

    assert checked_identity(dense, tmp_path / "dense-integrity.json", "dense") == (identity(dense), DENSE_SHA)
    assert checked_identity(moe, tmp_path / "moe-integrity.json", "moe") == (identity(moe), COMPACT_SHA)
    with pytest.raises(ValueError, match="stale model audit"):
        checked_identity(moe, tmp_path / "dense-integrity.json", "moe")
    log = tmp_path / "model-sha.jsonl"
    first = dict(expected=COMPACT_SHA, file=str(moe), file_id=str(moe.stat().st_ino), mtime_ns=moe.stat().st_mtime_ns, size=moe.stat().st_size)
    log.write_text(json.dumps(first) + "\n" + json.dumps(dict(sha256=COMPACT_SHA, matches=True)), encoding="utf8")
    assert checked_identity(moe, log, "moe") == (identity(moe), COMPACT_SHA)
    moe.write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale model audit"):
        checked_identity(moe, tmp_path / "moe-integrity.json", "moe")
    with pytest.raises(ValueError, match="source identity changed"):
        checked_identity(moe, log, "moe")
    with pytest.raises(ValueError, match="wrong or changed model"):
        validate_checkpoints(dense, moe, tmp_path)
