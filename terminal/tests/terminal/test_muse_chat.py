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
