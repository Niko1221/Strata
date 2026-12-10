"""The GGUF build of Qwen4-35B-A3B keeps the person's own `--mtp-draft-vocab FILE` when the draft layer (MTP) is on.

The run config of a Qwen4 GGUF build has `"drafting": "off"` (no DFlash2) and the draft layer in its `qwen4_mtp` key.  The generic start took every MTP flag out
for "off", `--mtp-draft-vocab` with them, and serve/qwen4_kind.extra_args put back only `--mtp <rt> --spec K --spec-min-p 0.5`: the engine then always read
<rt>/draft_vocab.bin.  The flag set by hand (user_args, or added to "args") now reaches the engine; a start without it is as it was.

    python -m pytest tests/terminal/test_qwen4_mtp_draft_vocab.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import qwen4_kind as K  # noqa: E402
from serve import server  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

FLAG = "--mtp-draft-vocab"


class PersonsDraftVocab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.rt = root / "mtp-rt"
        self.rt.mkdir()
        (self.rt / "dense.bin").write_bytes(b"\0")             # the runtime folder is whole (qwen4_family.mtp_files_missing)
        self.vocab = str(root / "my_vocab.bin")
        self.args = ["--pack", str(root / "pack"), "--native", str(root / "trunk40.gguf"), "--native-dense-gguf", str(root / "trunk40.gguf"),
                     "--expert-cache", "auto", "--prefill", "4096", "--kv", "int8", "--spec", "2", "--max-context", "65536"]

    def cfg(self, **more) -> dict:
        c = {"exe": "component:strata-q4-lite", "arch": F.ARCH, "model_name": F.model_key("UD-Q4_K_XL"), "drafting": "off",
             "args": list(self.args), "args_written": list(self.args), "qwen4_mtp": str(self.rt), "qwen4_mtp_mode": "auto"}
        c.update(more)
        return c

    def start(self, cfg) -> list[str]:
        return [str(a) for a in server.engine_args(cfg, None, announce=False)]

    def test_user_args_reach_the_engine_with_the_draft_layer(self):
        out = self.start(self.cfg(user_args=[FLAG, self.vocab]))
        self.assertEqual(out.count(FLAG), 1)
        self.assertEqual(out[out.index(FLAG) + 1], self.vocab)
        self.assertEqual(out[out.index("--mtp") + 1], str(self.rt))

    def test_a_flag_added_to_args_by_hand_reaches_the_engine(self):
        out = self.start(self.cfg(args=self.args + [FLAG, self.vocab]))
        self.assertEqual(out[out.index(FLAG) + 1], self.vocab)

    def test_a_flag_setup_wrote_is_not_carried_to_the_mtp(self):
        written = self.args + [FLAG, self.vocab]                   # in both "args" and "args_written": setup's own (a DFlash2 vocabulary), not the person's
        self.assertNotIn(FLAG, self.start(self.cfg(args=list(written), args_written=list(written))))

    def test_a_start_without_the_flag_is_unchanged(self):
        out = self.start(self.cfg())
        self.assertNotIn(FLAG, out)
        self.assertEqual(out[out.index("--mtp"):], ["--mtp", str(self.rt), *F.gguf_spec_args(None)])

    def test_no_flag_when_the_draft_layer_is_off(self):
        for more in ({"qwen4_mtp_mode": "off"}, {"qwen4_mtp": None}):
            with self.subTest(**{k: str(v) for k, v in more.items()}):
                out = self.start(self.cfg(user_args=[FLAG, self.vocab], **more))
                self.assertNotIn("--mtp", out)
                self.assertNotIn(FLAG, out)

    def test_intel_arc_keeps_the_file_beside_the_intel_pair(self):
        # Intel Arc (SYCL) GGUF with the draft layer On: the Intel pair (--mtp-q4 / --mtp-hnorm) and the person's own file, each once
        with mock.patch.object(K, "_sycl_card_mib", return_value=None):
            out = self.start(self.cfg(backend="sycl", qwen4_mtp_mode="on", user_args=[FLAG, self.vocab]))
        self.assertEqual(out[out.index("--mtp") + 1], str(self.rt))
        self.assertEqual(out.count(FLAG), 1)
        self.assertEqual(out[out.index(FLAG) + 1], self.vocab)
        for flag in F.SYCL_GGUF_MTP_ARGS[::2]:
            self.assertEqual(out.count(flag), 1, flag)

    def test_the_start_says_which_file_once(self):
        with mock.patch("builtins.print") as printed:
            K.extra_args(self.cfg(user_args=[FLAG, self.vocab]), list(self.args), announce=True)
        lines = [str(c.args[0]) for c in printed.call_args_list if c.args and self.vocab in str(c.args[0])]
        self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
