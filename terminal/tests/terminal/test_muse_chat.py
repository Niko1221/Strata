"""Resident engine protocol checks, without a model or CUDA."""
import argparse
from io import StringIO
from types import SimpleNamespace

import pytest

from strata_cli import muse_chat as chat


def test_explicit_qsa_off_reaches_native_runner():
    parser = chat.configure(argparse.ArgumentParser())
    args = parser.parse_args(["serve", "--qsa-index", "off"])
    cards = [{"bus": "0000:04:00.0"}, {"bus": "0000:01:00.0"}]
    cmd = chat.engine_command(args, "runner", "model", cards)
    assert cmd[cmd.index("--qsa-index") + 1] == "off"
    assert cmd[cmd.index("--gpus") + 1] == "0000:04:00.0,0000:01:00.0"
    args.qsa_index = None
    assert "--qsa-index" not in chat.engine_command(args, "runner", "model", cards)


@pytest.mark.parametrize("mode", ["chat", "serve"])
def test_q4_julietta_chat_is_opt_in_and_mutually_exclusive(mode, monkeypatch):
    parser = chat.configure(argparse.ArgumentParser())
    monkeypatch.setenv("STRATA_MUSE_JULIETTA_DRAFT", "configured-only")
    cards = [{"bus": "0000:04:00.0"}]
    command = chat.engine_command(parser.parse_args([mode]), "runner", "model", cards)
    assert "--julietta-draft" not in command and "--julietta-layer0" not in command
    args = parser.parse_args([mode, "--julietta-draft", "proposal file.bin"])
    command = chat.engine_command(args, "runner", "model", cards)
    assert "--serve" in command and "--julietta-layer0" not in command
    assert command[command.index("--julietta-draft") + 1] == "proposal file.bin"
    both = parser.parse_args([mode, "--model-path", "ordinary-q4.gguf",
                              "--julietta-layer0", "top3", "--julietta-draft", "draft"])
    with pytest.raises(ValueError, match="only be combined on Q8_0"):
        chat.muse.prepare_target(both, chat=True)


@pytest.mark.parametrize("isolated", [False, True])
def test_chat_rejects_wrong_sidecar_before_device_or_model_access(isolated, tmp_path, monkeypatch):
    path = tmp_path / "layer0.mgjt"
    path.write_bytes(b"MGJT0001" + bytes(134276))
    parser = chat.configure(argparse.ArgumentParser())
    args = parser.parse_args(["serve", "--model-path", "absent", "--engine", "absent", "--julietta-draft", str(path)])
    monkeypatch.delenv("STRATA_MUSE_FULL_LOGITS", raising=False)
    if isolated:
        monkeypatch.setattr(chat, "__package__", None)
    with pytest.raises(ValueError, match="MGDRAFT1"):
        chat._run(args)


def reply(text):
    proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(text))
    pieces = [b"\xe3", b"\x81\x82", b"unused"]
    tokenizer = SimpleNamespace(tokens=pieces, token_bytes=pieces.__getitem__,
                                special_tokens={"<|end|>": 2})
    output = []
    done = chat.generate(proc, tokenizer, [4, 5], 4, {2}, output.append)
    assert proc.stdin.getvalue() == "GEN 4 temperature=0 4,5\n"
    return done, output


def test_utf8_and_stop():
    done, output = reply("PP 1 2 0 0\nT 0\nT 1\nT 2\nDONE 3 2 100 200 stop\n")
    assert output == [{"type": "delta", "text": "\u3042"}]
    assert done["prefillTps"] == 20 and done["tps"] == 10


@pytest.mark.parametrize("text", [
    "T 0\n", "T 3\n", "T -1\n", "ERR failed\n", "T 1\nDONE 1 2 nan 0 stop\n",
    "T 1\nDONE 1 2 100 12 length\n", "DONE 0 2 100 0 stop\n", "unexpected\n",
])
def test_invalid_frames(text):
    with pytest.raises(RuntimeError):
        reply(text)
