"""Review finding (1): the context of an installed NemoChonk start is read from the `--ctx` every NemoChonk run config writes (a pack: ncx, a GGUF: the PR engine), so `context_tokens` is not null and Load
does not run setup again."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import catalog as C
from strata_control import models
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N


class ContextRead(unittest.TestCase):
    def cfg(self, **kw):
        return {"arch": "nemochonk", "model_name": "nemochonk-ultra", **kw}

    def test_flags(self):
        self.assertEqual(models.context_flags("nemochonk")[0], "--ctx")
        self.assertIn("--max-context", models.context_flags("nemochonk"))                 # a config an earlier build wrote still reads

    def test_a_written_pack_config_reads_its_context(self):
        pack = N.launch_plan("Ultra", [{"index": 0, "vram_gb": 24.0}], 64.0, ctx=65536)
        cfg = self.cfg(args=["--model", "C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata", *pack["args"]])
        self.assertEqual(models.context_word(cfg), "65536")
        row = models._summary("nemochonk-ultra", Path("strata-nemochonk-ultra.json"), b"{}", cfg, {"ok": True, "components": [], "issues": []})
        self.assertEqual(row["context_tokens"], 65536)

    def test_a_written_gguf_config_reads_its_context(self):
        gg = F.build_run_config("C:/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", "component:strata-nemochonk", [{"index": 0, "vram_gb": 24.0, "compute_cap": "8.6"}], 64.0, ctx=32768)
        cfg = self.cfg(args=gg["args"])
        self.assertEqual(models.context_word(cfg), "32768")

    def test_the_mcp_reader_agrees_and_an_old_config_still_reads(self):
        from tools import strata_mcp
        val = lambda flag, a=["--model", "m.strata", "--ctx", "8192"]: a[a.index(flag) + 1] if flag in a else None      # noqa: E731
        self.assertEqual(strata_mcp.Strata.context_arg(self.cfg(), val), "8192")
        old = lambda flag, a=["--model", "m.strata", "--max-context", "4096"]: a[a.index(flag) + 1] if flag in a else None      # noqa: E731
        self.assertEqual(strata_mcp.Strata.context_arg(self.cfg(), old), "4096")


if __name__ == "__main__":
    unittest.main()
