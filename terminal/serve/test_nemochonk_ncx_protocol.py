"""ncx (nc-cuda's runtime for our .strata packs: engine/src/nemochonk/ncx/ncx_serve.inc) speaks serve's line protocol with an INFO line that has no `tier=` / `kv=` / expert tier counts and a DONE line of 11 fields
(`DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>`).  serve's reader and NemoChonk's stats view take both as they are."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import nemochonk_kind
from serve import server

NCX_INFO = ("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=512 vram_experts=9120/14336 expert_slots=9120 experts=14336 "
            "expert_cache_mib=26000 mtp=0 images=0 prefix_cache=1")
NCX_DONE = "DONE 37 812 143.50 512.25 stop 0 0 700 8123 9456"


class Done(unittest.TestCase):
    def test_eleven_field_done(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, NCX_DONE)
        self.assertEqual((eng.last["generated"], eng.last["prompt_tokens"], eng.last["finish"]), (37, 812, "stop"))
        self.assertEqual((eng.last["drafts_accepted"], eng.last["drafts_offered"], eng.last["reused"]), (0, 0, 700))
        self.assertEqual((eng.last["hits"], eng.last["lookups"]), (8123, 9456))

    def test_eight_field_done_of_the_pr_engine_still_parses(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 5 100 12.0 40.0 stopped 0 0 64")
        self.assertEqual((eng.last["finish"], eng.last["reused"]), ("cancel", 64))
        self.assertNotIn("hits", eng.last)

    def test_stopped_and_length(self):
        eng = object.__new__(server.StrataEngine)
        eng.last = {}
        server.StrataEngine._parse_done(eng, "DONE 0 12 3.00 0.00 length 0 0 0 0 0")
        self.assertEqual(eng.last["finish"], "length")


class Info(unittest.TestCase):
    def info(self, line):
        return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)

    def test_the_stats_view_takes_ncx_info_with_no_tier_keys(self):
        info = self.info(NCX_INFO)
        self.assertNotIn("tier", info)
        last = {"hits": 8123, "lookups": 9456, "generated": 37}
        view = nemochonk_kind.stats_view(info, last, None)
        self.assertEqual((view["experts"]["vram"], view["experts"]["total"]), (9120, 14336))
        self.assertEqual(view["images"], False)                                    # images=0: the pack's picture reader is not loaded
        self.assertFalse(view["drafting"]["on"])
        self.assertEqual(view["last_request"]["expert_hit_rate"], round(8123 / 9456, 3))

    def test_images_one_is_read_as_pictures_on(self):
        self.assertTrue(nemochonk_kind.stats_view(self.info(NCX_INFO.replace("images=0", "images=1")), None, None)["images"])

    def test_empty_info_never_raises(self):
        view = nemochonk_kind.stats_view({}, {}, {})
        self.assertIsNone(view["images"])


class ContextMemoryError(unittest.TestCase):
    """P08: ERR context_memory returns a clear ValueError without marking the engine dead."""

    def test_context_memory_err_message_and_engine_stays_alive(self):
        msg = server.StrataEngine._err_message("context_memory")
        self.assertIn("context cache", msg)
        self.assertIn("--ctx", msg)
        self.assertIn("extra", server.StrataEngine._err_message("context_memory extra"))
        self.assertEqual(server.StrataEngine._err_message("prompt too long"), "prompt too long")
        # _raise_if_fatal_gpu must NOT mark ended on ERR context_memory
        eng = object.__new__(server.StrataEngine)
        eng.ended = False
        eng.last_err = None
        server.StrataEngine._raise_if_fatal_gpu(eng, "ERR context_memory")
        self.assertFalse(eng.ended)
        self.assertIsNone(eng.last_err)


class HeadLoRATest(unittest.TestCase):
    def test_adapter_refusal_does_not_roll_back_the_engine(self):
        import subprocess
        from unittest.mock import patch

        # No log file: a bad adapter must be distinguishable from a crash even without stderr.
        def launch(_, cmd, **kwargs):
            return subprocess.Popen([sys.executable, "-c", script], **kwargs)

        with patch.object(server, "popen", launch), patch.object(server, "end_leftover_engines"):
            for reason, code in (("invalid adapter", 1), ("invalid flags", 2), ("", 2)):
                script = (f"print('ERR head_lora {reason}'); " if reason else "") + f"raise SystemExit({code})"
                with self.subTest(reason=reason), self.assertRaises(server.EngineDied) as raised:
                    server.StrataEngine("strata-nemochonk", ["--head-lora", "bad.gguf"])
                self.assertEqual(server._should_rollback_unproven_start(raised.exception), not reason)
                if reason:
                    self.assertIn(reason, str(raised.exception))

    def test_legacy_and_future_engines(self):
        engine = object.__new__(server.StrataEngine)
        req = {"lora": [{"id": 0, "scale": 1}]}
        engine.head_loras = server.head_lora.capacity(["stop"])
        self.assertEqual(engine._gen_keys(req), engine._gen_keys({}))
        engine.head_loras = server.head_lora.capacity(["stop", "head_loras=8"])
        self.assertIn("head_lora=1.0,", engine._gen_keys(req))
        for caps in (["head_loras=9"], ["head_loras=bad"], ["head_loras=1"] * 2):
            engine.head_loras = server.head_lora.capacity(caps)
            self.assertEqual(engine.head_loras, 0)
            with self.assertRaises(ValueError):
                engine._gen_keys(req)

    def test_empty_selection_matches_omitting_lora(self):
        engine = object.__new__(server.StrataEngine)
        engine.nemochonk_engine = True
        req = {"temperature": 0.5, "seed": 42, "top_k": 20}
        for count in (0, 2):
            engine.head_loras = count
            expected = engine._gen_keys(req)
            for value in (None, []):
                with self.subTest(count=count, value=value):
                    empty = dict(req, lora=value)
                    server.refuse_for_split(engine, empty)
                    self.assertEqual(engine._gen_keys(empty), expected)

    def test_scales_apply_to_just_one_request(self):
        engine = object.__new__(server.StrataEngine)
        engine.nemochonk_engine = True
        engine.head_loras = 2
        keys = engine._gen_keys
        first = {"lora": [{"id": 1, "scale": 0.5}, {"id": 0, "scale": 1}]}
        self.assertIn(" head_lora=1.0,0.5", keys(first))
        self.assertIn(" head_lora=0.0,0.5", keys({"lora": first["lora"][:1]}))
        self.assertNotIn("head_lora", keys({"lora": []}))
        self.assertNotIn("head_lora", keys({}))

    def test_refuse_bad_selections_before_generation(self):
        engine = object.__new__(server.StrataEngine)
        engine.nemochonk_engine = True
        engine.head_loras = 0
        item = {"id": 0, "scale": 1}
        with self.assertRaises(ValueError):  # no adapters were loaded
            server.refuse_for_split(engine, {"lora": [item]})
        engine.head_loras = 2
        server.refuse_for_split(engine, {"lora": [item]})
        for bad in (False, 0, "", {}, "path", [item, item], [dict(item, id=True)], [dict(item, id=2)],
                    [dict(item, id=-1)], [dict(item, path="file")], [{}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                server.refuse_for_split(engine, {"lora": bad})
        for value in (-1, 3, False, "1", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                server.refuse_for_split(engine, {"lora": [dict(item, scale=value)]})


if __name__ == "__main__":
    unittest.main()
