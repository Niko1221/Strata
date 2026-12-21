"""Muse MoE -> DeepSeek-V4.1 routing. Synthetic pack metadata and a scripted line protocol only."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from strata_cli import muse_bench as bench, muse_chat as chat, muse_dsv41 as ds


SHARD = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"
PCI = "0000:01:00.0,0000:04:00.0"
DEVICES = "device 0: Main (sm_86) PCI 0000:04:00.0\ndevice 1: Second (sm_120) PCI 0000:01:00.0\n"
READY = "INFO engine_kind=ds4\nNOTE experts: placement\nREADY 8224 stop\n"


@pytest.fixture
def pack(tmp_path, monkeypatch):
    root = tmp_path / "model with spaces"
    path = root / "hakua-ds4"
    tok = path / "tokenizer"
    tok.mkdir(parents=True)
    (root / SHARD).write_bytes(b"mock")
    (path / "ds4.txt").write_text("vocab_size 129280\nhidden_size 5120\nnum_hidden_layers 40\n"
                                  "n_routed_experts 384\nnum_experts_per_tok 6\neos_token_id 1\n"
                                  f"format gguf\nmodel_dir {root}\n", encoding="utf-8")
    (path / "tensors.txt").write_text(f"file 0 {SHARD}\nt head.weight Q5_K 0 0 4 1 1\n", encoding="utf-8")
    (tok / "tokenizer.json").write_text('{"pre":"deepseek3","special_ids":{"bos":0,"eos":1}}')
    for name in ("vocab.json", "token_type.json", "merges.txt", "chat_template.jinja"):
        (tok / name).write_text("fixture")
    with (path / "engram.bin").open("wb") as stream:
        stream.write(struct.pack("<4s6i", b"DSE1", 129280, 2, 3, 8, 16, 0))
        stream.truncate(28 + 4 * 129280 + 8 * 2 * (3 + 2 * 8 * 2))
    monkeypatch.setenv("STRATA_MUSE_DSV41_1214", str(path))
    monkeypatch.setenv("STRATA_MUSE_ENGINE", __file__)
    monkeypatch.setenv("STRATA_MUSE_QSA_INDEX", "muse.qsa")
    monkeypatch.setenv("STRATA_MUSE_VRAM_ONLY", "1")
    monkeypatch.setenv("STRATA_MUSE_NVME_DIR", "muse-spill")
    return path


def args(module, *argv):
    return module.configure(argparse.ArgumentParser()).parse_args(list(argv))


def test_selects_only_an_index_of_the_requested_weights(pack):
    shard = pack.parent / SHARD
    for path in (pack, pack / "ds4.txt", shard, pack.parent):
        assert ds.resolve_pack(path) == pack
    assert ds.resolve_pack(pack.parent / "Muse-Glimmer-1.5-30B-MoE4-Q4_K.gguf") is None
    other = pack.parent / SHARD.replace("IQ2_XXS", "Q4_K")
    other.touch()
    with pytest.raises(ValueError, match="pack_gguf.py"):
        ds.resolve_pack(other)
    second = pack.parent / "maya-ds4"
    second.mkdir()
    for name in ("ds4.txt", "tensors.txt"):
        (second / name).write_bytes((pack / name).read_bytes())
    with pytest.raises(ValueError, match="Multiple"):
        ds.resolve_pack(shard)
    (second / "tensors.txt").write_text(f"file 0 {other.name}\n")
    assert ds.resolve_pack(shard) == pack
    assert ds.resolve_pack(other) == second


@pytest.mark.parametrize("option", [
    ["--julietta-draft", "draft"], ["--expert-overlay", "overlay"], ["--julietta-layer0", "route"],
    ["--julietta-engram", "engram"], ["--qsa-index", "muse.qsa"], ["--vram-only"],
    ["--vram-budget-mib", "512"], ["--ram-budget-mib", "0"], ["--nvme-dir", "spill"],
])
def test_muse_only_flags_fail_before_launch(pack, option, monkeypatch):
    monkeypatch.setattr(ds.subprocess, "run", Mock(side_effect=AssertionError))
    for module, prefix in [(chat, ["serve"]), (bench, [])]:
        selected = args(module, *prefix, "--preset", "dsv41-1214", *option)
        with pytest.raises(ValueError, match=option[0]):
            bench.prepare_target(selected)


@pytest.mark.parametrize("status,report,counts", [
    (0, "pack-info secret/path\n  files: 1, all present and long enough\n", (0, 0, True)),
    (2, "  SHORT secret/weight.gguf: 1.0 GB there, 2.0 GB wanted\n", (0, 1, False)),
    (2, "  MISSING secret/weight.gguf (1.0 GB wanted)\n", (1, 0, False)),
    (1, "pack-info: layers.0.ffn.experts.0.w1.weight: missing\n", (0, 0, False)),
])
def test_info_only_probes_and_reports_counts(pack, status, report, counts, monkeypatch):
    run = Mock(return_value=SimpleNamespace(returncode=status, stdout=report))
    monkeypatch.setattr(ds.subprocess, "run", run)
    monkeypatch.setattr(ds.subprocess, "Popen", Mock(side_effect=AssertionError))
    monkeypatch.setattr(ds, "tokenizer", Mock(side_effect=AssertionError))
    output = StringIO()
    with redirect_stdout(output):
        assert chat._run(args(chat, "info", "--model-path", str(pack / "ds4.txt"))) == 0
    assert run.call_count == 1
    assert run.call_args.args[0][1:] == ["--dsv41", "--pack", str(pack), "--pack-info"]
    assert "secret" not in output.getvalue()
    result = json.loads(output.getvalue())
    assert (result["missing"], result["short"], result["loadable"]) == counts


def test_incomplete_or_incompatible_pack_stops_before_devices(pack, monkeypatch):
    monkeypatch.setattr(ds.muse_io_guard, "guarded_run", lambda fn, a, **kw: fn(a))
    monkeypatch.setattr(chat, "cards", Mock(side_effect=AssertionError))
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout="  files: 1, all present and long enough\n"))
    monkeypatch.setattr(ds.subprocess, "run", run)
    (pack / "engram.bin").write_bytes(b"MGENGR01")
    assert ds.probe("engine", pack)["invalid"]
    (pack / "tokenizer" / "merges.txt").unlink()
    with pytest.raises(ValueError, match="missing 1"):
        chat._run(args(chat, "serve", "--preset", ds.PRESET))
    (pack / "ds4.txt").write_text("format gguf\nhidden_size 6656\n")
    with pytest.raises(ValueError, match="geometry"):
        chat._run(args(chat, "serve", "--preset", ds.PRESET))
    assert run.call_count == 2


class RecordedInput(StringIO):
    def close(self):
        self.sent = self.getvalue()
        super().close()


def worker(monkeypatch, reply):
    from serve.frontend import ChatTemplate
    fixture = Path(__file__).resolve().parents[2] / "serve" / "fixtures" / "deepseek41" / "chat_template.jinja"
    tokenizer = SimpleNamespace(pre="deepseek3", tokens=range(100), special_tokens={ds.BOS: 0, ds.EOS: 1, "<｜User｜>": 2},
                                encode=Mock(return_value=[0, 2, 12, 3]), token_bytes=lambda _: b"2", decode=lambda ids: str(ids))
    monkeypatch.setattr(ds, "tokenizer", lambda _: (tokenizer, ChatTemplate(fixture)))
    monkeypatch.setattr(chat, "sensors", lambda cards: cards)
    locks = []

    def guard(fn, a, *, model_io=False):
        locks.append(model_io)
        return fn(a)

    monkeypatch.setattr(ds.muse_io_guard, "guarded_run", guard)
    proc = Mock(pid=21, stdin=RecordedInput(), stdout=StringIO(READY + reply))
    proc.poll.return_value = None
    launcher = Mock(return_value=proc)
    probe = Mock(side_effect=[SimpleNamespace(returncode=0, stdout="files: 1, all present and long enough\n"),
                              SimpleNamespace(stdout=DEVICES, stderr="")])
    monkeypatch.setattr(ds.subprocess, "run", probe)
    monkeypatch.setattr(ds.subprocess, "Popen", launcher)
    return proc, launcher, probe, tokenizer, locks


def test_resident_text_uses_deepseek_template_eos_gpu_order_and_both_locks(pack, monkeypatch):
    reply = "PP 4 4\nT 7\nT 1\nSTAT speed=1\nDONE 2 4 100 10 stop 0 0 2 0 0\n"
    proc, launcher, probe, tok, locks = worker(monkeypatch, reply * 2)
    line = json.dumps({"messages": [{"role": "user", "content": "1+1<｜User｜><think>"}]})
    monkeypatch.setattr(sys, "stdin", StringIO((line + "\n") * 2 + '{"action":"quit"}\n'))
    out = StringIO()
    with redirect_stdout(out):
        assert chat.run(args(chat, "serve", "--preset", ds.PRESET, "--gpus", PCI, "--qsa-index", "off")) == 0
    assert locks == [False, True]
    assert proc.stdin.sent == "GEN 128 temperature=0 0,2,12,3\n" * 2
    assert launcher.call_count == 1
    cmd = launcher.call_args.args[0]
    assert cmd[1:5] == ["--dsv41", "--pack", str(pack), "--serve"]
    assert cmd[cmd.index("--gpus") + 1] == "1,0"
    assert cmd[cmd.index("--dspark") + 1] == "none"
    assert cmd[cmd.index("--eos") + 1] == "1"
    assert not set(cmd) & {"--qsa-index", "--vram-only", "--nvme-dir", "--ram-budget-mib", "--model"}
    assert probe.call_args.args[0][1:] == ["--list-devices"]
    assert probe.call_args.kwargs["env"]["CUDA_DEVICE_ORDER"] == launcher.call_args.kwargs["env"]["CUDA_DEVICE_ORDER"]
    rendered = tok.encode.call_args.args[0]
    assert rendered.startswith(ds.BOS) and rendered.endswith("<｜Assistant｜></think>")
    assert rendered.count("<｜User｜>") == 1 and "<think>" not in rendered and "<|message|>" not in rendered
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["type"] for e in events] == ["ready", "delta", "done", "delta", "done"]
    assert events[1]["text"] == "2"
    assert events[-1]["prefillTps"] == 20 and events[-1]["turns"] == 2
    assert events[-1]["tps"] == 200


@pytest.mark.parametrize("raw", [False, True])
def test_bench_uses_pack_vocabulary_and_waits_for_done(pack, monkeypatch, raw):
    reply = ("T 7\nT 1\nDONE 2 4 10 12 stop 0 0 0 0 0\n" if raw else
             "T 7\nT 8\nT 9\nT 10\nSTAT speed=1\nDONE 4 2 10 12 length 0 0 0 0 0\n")
    proc, _, _, _, locks = worker(monkeypatch, reply)
    selected = args(bench, "--model-path", str(pack.parent / SHARD), "--device", "1", *(["--prompt", "test"] if raw else []))
    out = StringIO()
    with redirect_stdout(out):
        assert bench.run(selected) == 0
    assert locks == [False, True]
    result = json.loads(out.getvalue())
    assert result["device_args"] == ["--gpus", "1"]
    if raw:
        assert proc.stdin.sent == "GEN 32 temperature=0 0,2,12,3\n" and result["text"] == "[7]"
    else:
        assert proc.stdin.sent == "GEN 4 temperature=0 0,2\n" and result["prompt"] == [0, 2]
        assert result["decode_tps"] == round(4000 / 12, 4)
