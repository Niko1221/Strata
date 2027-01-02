"""The NemoChonk engine kind (serve/nemochonk_kind.py): detection, the arguments of a start, the refusals, the stats view, the mock engine's protocol, and the server's routing of the family.
No real engine: tools/nemochonk_mock_engine.py is the stand-in (it follows PR #10138's nc_main.cpp --serve)."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

from serve import nemochonk_kind as K

MOCK = TERMINAL / "tools" / "nemochonk_mock_engine.py"


class FakeEngine:
    nemochonk_engine = True


class KindTest(unittest.TestCase):
    def setUp(self):                               # the memory flags (--ram-gib) are made from the live RAM at a start: not in these argument tests
        self._ram_now = K._ram_now
        K._ram_now = lambda: (0.0, 0.0)
        self.addCleanup(lambda: setattr(K, "_ram_now", self._ram_now))

    def test_detection(self):
        self.assertTrue(K.is_nemochonk({"arch": "nemochonk"}) and K.is_nemochonk({"exe": "component:strata-nemochonk"}) and K.is_nemochonk({"exe": "C:\\x\\strata-nemochonk.exe"}))
        self.assertFalse(K.is_nemochonk({"arch": "ling32", "exe": "strata-ling32"}) or K.is_nemochonk(None) or K.is_nemochonk({}))
        self.assertTrue(K.is_nemochonk_exe("/opt/strata-nemochonk") and not K.is_nemochonk_exe("/opt/strata"))

    def test_model_paths(self):
        for yes in ("D:/m/NemoChonk-Nano-95B-A7B-Ultra.strata", "nemochonk-nano-95b-a7b-compact.strata", "/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", "/m/NemoChonk-Nano-95B-A7B-Preview"):
            self.assertTrue(K.is_nemochonk_model_path(yes), yes)
        for no in ("D:/m/NemoChonk-Nano-95B-A7B-DMTP5.strata", "NemoChonk-Nano-95B-A7B-Vision.strata", "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
                   "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "Ling-3.2-Air-SQ-96.strata", "Qwen4-35B-A3B-Compact.strata"):
            self.assertFalse(K.is_nemochonk_model_path(no), no)

    def test_engine_args_keep_the_configs_and_translate_pool_workers(self):
        cfg = {"args": ["--serve", "--model", "M.strata", "--ctx", "32768", "--promote", "3", "--mtp", "1", "--pool-workers", "8"]}
        self.assertEqual(K.engine_args(cfg), ["--model", "M.strata", "--ctx", "32768", "--promote", "3", "--mtp", "1", "--cpu-threads", "8"])
        cfg = {"args": ["--model", "M", "--cpu-threads", "4"], "user_args": ["--cpu-threads", "12", "--elastic", "1"], "args_written": ["--model", "M", "--cpu-threads", "4"]}
        got = K.engine_args(cfg)
        self.assertEqual(got[got.index("--cpu-threads") + 1], "12")
        self.assertIn("--elastic", got)
        for banned in ("--draft", "--spec", "--batch", "--vram-reserve-mib", "--resident-budget-gib"):
            self.assertNotIn(banned, K.engine_args({"args": ["--model", "M"]}))

    def test_a_packs_drafter_and_pictures_follow_the_run_configs_keys(self):
        from unittest import mock
        with mock.patch.object(K, "_card_gib", return_value=None), mock.patch.object(K, "_lead_card", return_value=None):      # (the card cannot be read: no --vram-gib, the key is taken as it is)
            self._keys_case()

    def _keys_case(self):
        pack = "C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata"
        base = ["--model", pack, "--ctx", "32768"]
        # keys set: the flags are made from them (the app's switches edit the keys)
        cfg = {"args": list(base), "nemochonk_dmtp5": "C:/m/NemoChonk-Nano-95B-A7B-DMTP5.strata", "nemochonk_vision": "C:/m/NemoChonk-Nano-95B-A7B-Vision.strata", "nemochonk_vision_device": "cpu"}
        self.assertEqual(K.engine_args(cfg), base + ["--dmtp5", "C:/m/NemoChonk-Nano-95B-A7B-DMTP5.strata", "--vision", "C:/m/NemoChonk-Nano-95B-A7B-Vision.strata", "--vision-mode", "cpu"])
        cfg["nemochonk_vision_device"] = "gpu"
        self.assertEqual(K.engine_args(cfg)[-2:], ["--vision-mode", "gpu"])
        cfg.pop("nemochonk_vision_device")
        self.assertNotIn("--vision-mode", K.engine_args(cfg))                      # no device word: the engine chooses
        # the flags the launcher wrote beside the keys are replaced, not doubled, and a key that is gone means off
        written = base + ["--dmtp5", "OLD-DMTP5", "--vision", "OLD-VISION", "--vision-mode", "gpu"]
        on = {"args": list(written), "nemochonk_dmtp5": "NEW-DMTP5", "nemochonk_vision": "NEW-VISION", "nemochonk_vision_device": "cpu"}
        self.assertEqual(K.engine_args(on), base + ["--dmtp5", "NEW-DMTP5", "--vision", "NEW-VISION", "--vision-mode", "cpu"])
        self.assertEqual(K.engine_args({"args": list(written)}), base)             # drafting switched off and pictures off in the app: no key, no flag
        self.assertEqual(K.engine_args({"args": list(written), "nemochonk_dmtp5": "", "nemochonk_vision": None}), base)
        # a flag the person wrote by hand (user_args) is theirs
        hand = {"args": list(base), "user_args": ["--dmtp5", "MY-DMTP5"]}
        got = K.engine_args(hand)
        self.assertEqual(got[got.index("--dmtp5") + 1], "MY-DMTP5")
        self.assertEqual(got.count("--dmtp5"), 1)
        # a community GGUF (the PR engine) is untouched, keys or not
        gguf = {"args": ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", "--mtp", "1", "--mmproj", "X.gguf"], "nemochonk_dmtp5": "Z", "nemochonk_vision": "Y"}
        self.assertEqual(K.engine_args(gguf), gguf["args"])
        # nemochonk_tier is never a flag
        self.assertEqual(K.engine_args({"args": list(base), "nemochonk_tier": "hybrid"}), base)

    def test_server_routes_the_family(self):
        from serve import server
        got = server.engine_args({"arch": "nemochonk", "args": ["--model", "M.strata", "--ctx", "8192"], "drafting": "auto"}, None)
        self.assertEqual(got, ["--model", "M.strata", "--ctx", "8192"])
        self.assertIsNone(server.mtp_retry_args({"arch": "nemochonk", "args": ["--model", "M"], "drafting": "auto"}, None))
        self.assertIsNone(server.nodraft_retry_args({"arch": "nemochonk", "args": ["--model", "M"], "drafting": "auto"}, None))
        cfg = {"args": ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Compact.strata"], "exe": "component:strata-engine"}
        server._autocorrect_shape_config(cfg)
        self.assertEqual((cfg["arch"], cfg["exe"]), ("nemochonk", "component:strata-nemochonk"))

    def test_ready_window(self):
        self.assertEqual(K.ready_window({}), K.READY_WINDOW_S)
        self.assertIsNone(K.ready_window({"engine_ready_s": 60}))

    def test_refusals_and_what_is_allowed(self):
        e = FakeEngine()
        for req, word in (({"logit_bias": {"1": 2}}, "logit_bias"), ({"repetition_penalty": 1.05}, "repetition_penalty"), ({"frequency_penalty": 0.1}, "frequency_penalty"),
                          ({"presence_penalty": -0.1}, "presence_penalty"), ({"logprobs": True, "top_logprobs": 3}, "logprobs")):
            with self.assertRaises(ValueError) as cm:
                K.refuse(e, req)
            self.assertIn(word, str(cm.exception))
        for ok in ({}, {"min_p": 0.1}, {"min_p": 0.005, "temperature": 1.0}, {"repetition_penalty": 1.0, "frequency_penalty": 0, "presence_penalty": 0}, {"logit_bias": {}}):
            K.refuse(e, ok)
        class Other:
            pass
        K.refuse(Other(), {"repetition_penalty": 2.0})            # another engine: not this module's business

    def test_effort_defaults(self):
        self.assertEqual(K.default_effort({}), "high")
        self.assertEqual(K.default_effort({"reasoning_effort": "xhigh"}), "max")
        self.assertEqual(K.default_effort({"reasoning_effort": "off"}), "none")
        self.assertIsNone(K.config_effort({"reasoning_effort": "low"}))
        self.assertEqual(K.config_effort({}), "high")

    def test_stat_and_stats_view(self):
        self.assertEqual(K.parse_stat("STAT decode_tps=61.5 prefill_tps=480 unknown=3 bad=x spec_accept=oops"), {"decode_tps": 61.5, "prefill_tps": 480.0})
        info = {"gpus": 1, "vram_experts": "6468/14336", "mtp": 1}
        v = K.stats_view(info, {"hits": 3, "lookups": 4}, {"decode_tps": 60.0}, {"drafts_offered": 10, "drafts_accepted": 6})
        self.assertEqual(v["experts"], {"vram": 6468, "total": 14336, "vram_share": 0.451})
        self.assertEqual((v["drafting"]["on"], v["drafting"]["acceptance_total"]), (True, 0.6))
        self.assertEqual((v["last_request"]["expert_hit_rate"], v["last_request"]["decode_tok_s"]), (0.75, 60.0))
        self.assertEqual(K.stats_view(None, None, None)["experts"], {"vram": None, "total": None, "vram_share": None})

    def test_prediction_text_and_the_predict_key(self):
        self.assertIsNone(K.prediction_text({}))
        self.assertIsNone(K.prediction_text({"prediction": None}))
        self.assertEqual(K.prediction_text({"prediction": {"type": "content", "content": "abc"}}), "abc")
        self.assertEqual(K.prediction_text({"prediction": {"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}}), "ab")
        self.assertIsNone(K.prediction_text({"prediction": {"type": "content", "content": ""}}))
        for bad in ("text", {"type": "other", "content": "x"}, {"type": "content"}, {"type": "content", "content": 5}, {"type": "content", "content": [{"type": "image_url"}]}):
            with self.assertRaises(ValueError) as cm:
                K.prediction_text({"prediction": bad})
            self.assertTrue(str(cm.exception).startswith("prediction:"), bad)        # the Responses route names the field by this prefix

        class Tok:
            def encode(self, text, parse_special=True):
                self.parse_special = parse_special
                return [ord(c) for c in text]
        tok = Tok()
        self.assertEqual(K.predict_ids(tok, {"prediction": {"type": "content", "content": "ab"}}), [97, 98])
        self.assertFalse(tok.parse_special)                                              # plain text: a control token's spelling in it stays text
        self.assertIsNone(K.predict_ids(tok, {"prediction": {"type": "content", "content": "x" * (K.MAX_DRAFT + 1)}}))
        self.assertIsNone(K.predict_ids(tok, {}))
        from serve.server import StrataEngine
        # a greedy request (no temperature key) carries it, a sampled one does not; no other engine is ever sent it
        self.assertEqual(StrataEngine.sampling_keys({"min_p": 0.005, "strata_predict": [5, 6, 7]}, nemochonk=True), " min_p=0.005 predict=5,6,7")
        self.assertEqual(StrataEngine.sampling_keys({"temperature": 1.0, "min_p": 0.005, "seed": 77, "strata_predict": [5, 6, 7]}, nemochonk=True), " temperature=1.0 min_p=0.005 seed=77")
        sampled_keys = StrataEngine.sampling_keys({"temperature": 1.0, "min_p": 0.005, "strata_predict": [5, 6, 7]}, nemochonk=True)
        self.assertNotIn("predict=", sampled_keys)
        self.assertIn(" seed=", sampled_keys)
        self.assertNotIn("predict", StrataEngine.sampling_keys({"strata_predict": [5, "x"]}, nemochonk=True))
        self.assertNotIn("predict", StrataEngine.sampling_keys({"strata_predict": [5]}, ling32=True))

    def test_strata_prefix_reaches_the_engine_as_pin(self):
        from serve.server import StrataEngine
        self.assertIn(" pin=25855", StrataEngine.sampling_keys({"strata_prefix": {"tokens": 25855}}, nemochonk=True))
        for unresolved in ({}, {"tokens": 0}, {"tokens": True}, None):
            self.assertNotIn("pin=", StrataEngine.sampling_keys({"strata_prefix": unresolved}, nemochonk=True))

    def test_sampled_nemochonk_gets_fresh_random_seed_when_omitted(self):
        from serve.server import StrataEngine
        # Greedy requests (temperature omitted or 0) stay untouched (no random seed added).
        self.assertNotIn("seed=", StrataEngine.sampling_keys({}, nemochonk=True))
        self.assertNotIn("seed=", StrataEngine.sampling_keys({"temperature": 0}, nemochonk=True))
        self.assertNotIn("seed=", StrataEngine.sampling_keys({"temperature": 0.0}, nemochonk=True))
        # Explicit positive seed is preserved verbatim (both greedy and sampled).
        self.assertEqual(StrataEngine.sampling_keys({"temperature": 0.8, "seed": 12345}, nemochonk=True), " temperature=0.8 seed=12345")
        self.assertEqual(StrataEngine.sampling_keys({"temperature": 0, "seed": 12345}, nemochonk=True), " seed=12345")
        # Sampled requests with omitted, 0, or -1 seed receive a fresh positive 31-bit random seed.
        seen = set()
        for req in ({"temperature": 1.0}, {"temperature": 0.7, "seed": None}, {"temperature": 1.0, "seed": 0}, {"temperature": 1.0, "seed": -1}):
            toks = dict(tok.split("=", 1) for tok in StrataEngine.sampling_keys(req, nemochonk=True).split())
            self.assertIn("seed", toks)
            sv = int(toks["seed"])
            self.assertGreaterEqual(sv, 1)
            self.assertLess(sv, 0x7fffffff)
            seen.add(sv)
        self.assertGreaterEqual(len(seen), 3)

    def test_done_line_with_stopped_is_a_cancel(self):
        from serve import server
        eng = server.StrataEngine.__new__(server.StrataEngine)
        eng._parse_done("DONE 3 120 10.5 22.0 stopped 0 0 16")
        self.assertEqual((eng.last["finish"], eng.last["reused"], eng.last["generated"]), ("cancel", 16, 3))
        eng._parse_done("DONE 3 120 10.5 22.0 stop 2 3 0")
        self.assertEqual((eng.last["finish"], eng.last["drafts_accepted"], eng.last["drafts_offered"]), ("stop", 2, 3))
        self.assertNotIn("pred_drafted", eng.last)
        # nc/fastmtp's line: ... <finish> 0 0 <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>
        eng.nemochonk_engine = True
        eng._parse_done("DONE 12 120 10.5 22.0 stop 0 0 16 300 400 9 7")
        self.assertEqual((eng.last["reused"], eng.last["hits"], eng.last["lookups"], eng.last["pred_drafted"], eng.last["pred_accepted"]), (16, 300, 400, 9, 7))
        eng._parse_done("DONE 12 120 10.5 22.0 stop 2 3 16")                       # the PR engine's line: no such fields
        self.assertNotIn("pred_drafted", eng.last)


class MockProtocolTest(unittest.TestCase):
    """The mock speaks what nc_main.cpp --serve speaks (the engine lane compares its real output with this)."""

    def run_mock(self, stdin: str, *args):
        done = subprocess.run([sys.executable, str(MOCK), "--serve", "--model", "M", "--ctx", "64", "--chunk", "4", *args], input=stdin, capture_output=True, text=True, timeout=30)
        return done.stdout.splitlines()

    def test_start_lines_and_a_request(self):
        out = self.run_mock("GEN 8 temperature=1.0 min_p=0.005 foo=bar 5,6,7,8,9\nQUIT\n")
        self.assertTrue(out[0].startswith("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=262144 chunk=4 vram_experts="))
        self.assertEqual(out[1], "READY 64 stop")
        self.assertEqual([x.split()[0] for x in out[2:]], ["PP", "PP", "T", "T", "T", "DONE"])           # an unknown key (foo) is ignored, no ERR
        done = out[-1].split()
        self.assertEqual((done[0], done[1], done[2], len(done)), ("DONE", "3", "5", 9))                   # 8 fields after the word
        self.assertEqual(done[5], "stop")

    def test_errors_are_the_engines_codes(self):
        out = self.run_mock("GEN x 1,2\nGEN 4\nGEN 4 " + ",".join(["1"] * 80) + "\nQUIT\n")
        self.assertEqual(out[2:], ["ERR invalid_max_new", "ERR empty_prompt", "ERR prompt_exceeds_ctx"])

    def test_prefix_reuse_and_length(self):
        ids = ",".join(str(i) for i in range(1, 25))
        out = self.run_mock(f"GEN 1 {ids}\nGEN 1 {ids},99\nQUIT\n")
        self.assertIn("RESUME 24", out)
        self.assertEqual([l for l in out if l.startswith("DONE")][0].split()[5], "length")

    def test_the_predict_key_in_the_nc_fastmtp_form(self):
        import os
        env = {**os.environ, "NEMOCHONK_MOCK_PREDICT": "1"}
        run = lambda stdin, e=env: subprocess.run([sys.executable, str(MOCK), "--serve", "--model", "M", "--ctx", "64", "--chunk", "4"], input=stdin, capture_output=True, text=True, timeout=30, env=e).stdout.splitlines()
        out = run("GEN 8 predict=111,107,2 5,6,7\nQUIT\n")                            # the default reply is o k </s> = 111 107 2: all three come from the prediction
        done = [l for l in out if l.startswith("DONE")][0].split()
        self.assertEqual(len(done), 13)
        self.assertEqual((done[6], done[7], done[8], done[11], done[12]), ("0", "0", "0", "3", "3"))        # reused, then pred_drafted pred_accepted
        out = run("GEN 8 predict=111,100,2 5,6,7\nQUIT\n")
        done = [l for l in out if l.startswith("DONE")][0].split()
        self.assertEqual((done[11], done[12]), ("3", "1"))                                 # k was not predicted: a proposal at each of the 3 positions, only the first kept
        out = run("GEN 8 temperature=0.7 predict=111,107,2 5,6,7\nQUIT\n")
        done = [l for l in out if l.startswith("DONE")][0].split()
        self.assertEqual((done[11], done[12]), ("0", "0"))                                 # greedy only
        out = run("GEN 8 predict=111,107,2 5,6,7\nQUIT\n", {**os.environ, "NEMOCHONK_MOCK_PREDICT": "0"})       # the PR engine: the key is ignored, DONE has 8 fields
        self.assertEqual(len([l for l in out if l.startswith("DONE")][0].split()), 9)
        self.assertFalse([l for l in out if l.startswith("STAT")])

    def test_info_is_a_human_summary_not_a_facts_line(self):
        done = subprocess.run([sys.executable, str(MOCK), "--info", "--model", "M"], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0)
        self.assertNotIn("arch=", done.stdout)
        self.assertIn("architecture:", done.stdout)

    def test_an_unknown_option_is_refused(self):
        done = subprocess.run([sys.executable, str(MOCK), "--serve", "--model", "M", "--no-such-flag"], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 2)


class DraftingDefaultNote(unittest.TestCase):
    """0.2.35.1: a pack installed by 0.2.35 (no nemochonk_dmtp5 key) on a card that drafts by default (RTX 5090 / RTX PRO 6000 Blackwell / R9700) starts plain with one line; a drafting start keeps
    DMTP-5's room (1.25 GiB, + 1.9 GiB for the GPU picture reader) out of the engine's budget (`--vram-gib`); a 0.2.35 opt-in on a card that does not draft is not loaded."""

    PACK_ARGS = ["--model", "C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata", "--ctx", "131072"]
    RTX5090 = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5090"}
    RTX3090 = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 3090"}
    RTX2080 = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 2080 Ti"}
    R9700 = {"vendor": "amd", "name": "AMD Radeon AI PRO R9700"}

    def note(self, cfg, card, gib=31.4):
        from unittest import mock
        with mock.patch.object(K, "_lead_card", return_value=card), mock.patch.object(K, "_card_gib", return_value=gib):
            return K.drafting_default_note(cfg, list(cfg["args"]))

    def args(self, cfg, card, gib):
        from unittest import mock
        with mock.patch.object(K, "_lead_card", return_value=card), mock.patch.object(K, "_card_gib", return_value=gib), mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)), \
                mock.patch("builtins.print") as said:
            return K.engine_args(cfg), said

    def test_the_line(self):
        from strata_control import nemochonk_family as F
        self.assertEqual(self.note({"args": self.PACK_ARGS}, self.RTX5090, 31.4), F.DRAFT_NOT_DOWNLOADED_WORDS)
        self.assertEqual(self.note({"args": self.PACK_ARGS, "backend": "hip"}, self.R9700, 31.9), F.DRAFT_NOT_DOWNLOADED_WORDS)
        self.assertEqual(self.note({"args": self.PACK_ARGS}, self.RTX3090, 23.6), F.DRAFT_NOT_DOWNLOADED_WORDS)
        self.assertEqual(self.note({"args": self.PACK_ARGS}, self.RTX2080, 11.0), "")                      # Turing: does not draft
        self.assertEqual(self.note({"args": self.PACK_ARGS}, None, None), "")                              # the card cannot be read
        self.assertEqual(self.note({"args": self.PACK_ARGS, "backend": "sycl"}, None, None), "")
        self.assertEqual(self.note({"args": self.PACK_ARGS, "backend": "metal"}, None, None), "")
        self.assertEqual(self.note({"args": self.PACK_ARGS, "mtp": False}, self.RTX5090, 31.4), "")        # the app's Off
        self.assertEqual(self.note({"args": self.PACK_ARGS, F.DMTP5_CONFIG_KEY: "C:/m/D.strata"}, self.RTX5090, 31.4), "")
        self.assertEqual(self.note({"args": ["--model", "C:/m/x.gguf"]}, self.RTX5090, 31.4), "")

    def test_the_line_is_said_once_and_the_args_are_unchanged(self):
        from unittest import mock
        cfg = {"args": list(self.PACK_ARGS)}
        with mock.patch.object(K, "_lead_card", return_value=self.RTX5090), mock.patch.object(K, "_card_gib", return_value=31.4), mock.patch("builtins.print") as said:
            self.assertEqual(K.engine_args(cfg, announce=False), K.engine_args(cfg, announce=False))
            said.assert_not_called()
            K.engine_args(cfg)
            self.assertEqual(said.call_count, 1)

    def test_a_drafting_start_keeps_the_drafters_room(self):
        dm = {"nemochonk_dmtp5": "C:/m/D.strata"}
        got, _ = self.args({"args": list(self.PACK_ARGS), **dm}, self.RTX5090, 31.4)
        self.assertEqual(got[got.index("--vram-gib") + 1], "31.05")                       # 31.4 - 0.35 Fast Partial-MTP (no pictures)
        vis = {**dm, "nemochonk_vision": "C:/m/V.strata", "nemochonk_vision_device": "gpu"}
        got, _ = self.args({"args": list(self.PACK_ARGS), **vis}, self.RTX5090, 31.4)
        self.assertEqual(got[got.index("--vram-gib") + 1], "31.05")                       # 31.4 - 0.35 Fast Partial-MTP (0.00 GiB idle elastic Vision)
        cpu = {**vis, "nemochonk_vision_device": "cpu"}
        got, _ = self.args({"args": list(self.PACK_ARGS), **cpu}, self.RTX5090, 31.4)
        self.assertEqual(got[got.index("--vram-gib") + 1], "31.05")
        got, _ = self.args({"args": list(self.PACK_ARGS), **dm, "backend": "hip"}, self.R9700, 31.9)
        self.assertEqual(got[got.index("--vram-gib") + 1], "31.55")
        got, _ = self.args({"args": list(self.PACK_ARGS), **dm}, self.RTX3090, 23.6)
        self.assertIn("--dmtp5", got)
        self.assertEqual(got[got.index("--vram-gib") + 1], "23.25")                       # RTX 3090 drafts with Fast Partial-MTP (0.35 GiB hold)
        plain, _ = self.args({"args": list(self.PACK_ARGS)}, self.RTX5090, 31.4)
        self.assertNotIn("--vram-gib", plain)                                              # no drafter, no pictures: ALL the card
        pics = {"nemochonk_vision": "C:/m/V.strata", "nemochonk_vision_device": "gpu"}
        plainpic, _ = self.args({"args": list(self.PACK_ARGS), **pics}, self.RTX5090, 31.4)
        self.assertNotIn("--vram-gib", plainpic)                                           # no drafter, dynamic elastic GPU pictures: 0.00 GiB idle holdback
        cpupic, _ = self.args({"args": list(self.PACK_ARGS), **pics, "nemochonk_vision_device": "cpu"}, self.RTX5090, 31.4)
        self.assertNotIn("--vram-gib", cpupic)
        mine, _ = self.args({"args": list(self.PACK_ARGS), **dm, "user_args": ["--vram-gib", "20"]}, self.RTX5090, 31.4)
        self.assertEqual(mine[mine.index("--vram-gib") + 1], "20")                         # a number the person wrote stays

    def test_a_reserve_in_the_configs_args_is_in_the_cap(self):
        base = {"args": [*self.PACK_ARGS, "--vram-reserve-mib", "1500"], "headless": True}
        dm = {"nemochonk_dmtp5": "C:/m/D.strata"}
        got, _ = self.args({**base, **dm}, self.RTX5090, 31.4)
        self.assertEqual(got[got.index("--vram-gib") + 1], "29.59")                       # 31.4 - 0.35 (drafter) - 1500 MiB
        self.assertNotIn("--vram-reserve-mib", got)                                        # counted once (#10660)
        same, _ = self.args({**base, **dm, "user_args": ["--vram-reserve-mib", "1500"]}, self.RTX5090, 31.4)
        self.assertEqual(same[same.index("--vram-gib") + 1], "29.59")
        app, _ = self.args({**base, **dm, "ui_reserve_applied": 1500}, self.RTX5090, 31.4)
        self.assertEqual(app[app.index("--vram-gib") + 1], "31.05")                       # the number the app itself wrote is not the person's
        plain, _ = self.args(base, self.RTX5090, 31.4)
        self.assertNotIn("--vram-gib", plain)                                              # no cap needed: the engine gets the reserve itself
        self.assertEqual(plain[plain.index("--vram-reserve-mib") + 1], "1500")

    def test_repeated_args_reserve_uses_last_value_like_ncx(self):
        for first, last in (("512", "1500"), ("1500", "512"), ("1500", "0")):
            with self.subTest(first=first, last=last):
                cfg = {"args": list(self.PACK_ARGS), "gpu": [0, 1], "headless": True, "nemochonk_dmtp5": "C:/m/D.strata"}
                flag = "--vram-reserve-mib"
                expected, _ = self.args({**cfg, "args": [*self.PACK_ARGS, flag, last]}, self.RTX5090, 31.4)
                got, _ = self.args({**cfg, "args": [*self.PACK_ARGS, flag, first, flag, last]}, self.RTX5090, 31.4)
                self.assertEqual(got, expected)

    def test_an_old_opt_in_on_a_card_that_does_not_draft_is_not_loaded(self):
        from strata_control import nemochonk_family as F
        got, said = self.args({"args": list(self.PACK_ARGS), "nemochonk_dmtp5": "C:/m/D.strata"}, self.RTX2080, 11.0)
        self.assertNotIn("--dmtp5", got)
        self.assertNotIn("--vram-gib", got)
        said.assert_any_call(f"[strata] {F.DRAFT_NOT_ON_THIS_CARD_WORDS}", flush=True)
        unknown, _ = self.args({"args": list(self.PACK_ARGS), "nemochonk_dmtp5": "C:/m/D.strata", "backend": "hip"}, None, 31.9)
        self.assertIn("--dmtp5", unknown)                                                  # an AMD card on Windows cannot be read: the key's word (setup wrote it from the plan)
        hand, _ = self.args({"args": list(self.PACK_ARGS), "user_args": ["--dmtp5", "MY"]}, self.RTX2080, 11.0)
        self.assertIn("--dmtp5", hand)                                                     # the person's own flag stays

    def test_vision_device_override_and_metal_no_vision(self):
        # Config `vision_device` override and user_args `--vision-mode` both work cleanly on ncx/ncsy; Metal strips vision cleanly
        vis_cfg = {"args": list(self.PACK_ARGS), "nemochonk_vision": "C:/m/V.strata", "vision_device": "gpu"}
        got, _ = self.args(vis_cfg, self.RTX5090, 31.4)
        self.assertEqual(got[got.index("--vision") + 1], "C:/m/V.strata")
        self.assertEqual(got[got.index("--vision-mode") + 1], "gpu")
        # user_args --vision-mode gpu still emits --vision from nemochonk_vision
        ua_cfg = {"args": list(self.PACK_ARGS), "nemochonk_vision": "C:/m/V.strata", "nemochonk_vision_device": "cpu", "user_args": ["--vision-mode", "gpu"]}
        got_ua, _ = self.args(ua_cfg, self.RTX5090, 31.4)
        self.assertEqual(got_ua[got_ua.index("--vision") + 1], "C:/m/V.strata")
        self.assertEqual(got_ua[got_ua.index("--vision-mode") + 1], "gpu")
        # Metal forwards --vision from nemochonk_vision (#12287) and forwards kv_resident & kv_grow to nc_engine.mm
        metal_cfg = {"args": [*self.PACK_ARGS, "--vision", "C:/m/V.strata", "--vision-mode", "gpu"], "backend": "metal", "nemochonk_vision": "C:/m/V.strata",
                     "kv_resident": 0, "kv_grow": False}
        got_m = K.engine_args(metal_cfg, announce=False)
        self.assertEqual(got_m[got_m.index("--vision") + 1], "C:/m/V.strata")
        self.assertNotIn("--vision-mode", got_m)
        for dev in ("gpu", "cpu"):
            got_md = K.engine_args({**metal_cfg, "nemochonk_vision_device": dev}, announce=False)
            self.assertEqual(got_md[got_md.index("--vision-mode") + 1], dev)
        # user_args --vision path override does not skip nemochonk_vision_device; explicit user_args --vision-mode still wins
        for extra in ({"backend": "metal"}, {}):
            got_path_ua, _ = self.args({"args": [*self.PACK_ARGS, "--vision", "C:/m/V.strata", "--vision-mode", "gpu"],
                                        "nemochonk_vision_device": "cpu", "user_args": ["--vision", "C:/m/manual.strata"], **extra},
                                       self.RTX5090, 31.4)
            self.assertEqual(got_path_ua[got_path_ua.index("--vision") + 1], "C:/m/manual.strata")
            self.assertEqual(got_path_ua[got_path_ua.index("--vision-mode") + 1], "cpu")
            got_path_auto, _ = self.args({"args": [*self.PACK_ARGS, "--vision", "C:/m/V.strata", "--vision-mode", "gpu"],
                                          "user_args": ["--vision", "C:/m/manual.strata"], **extra},
                                         self.RTX5090, 31.4)
            self.assertEqual(got_path_auto[got_path_auto.index("--vision") + 1], "C:/m/manual.strata")
            self.assertNotIn("--vision-mode", got_path_auto)
            got_both_ua, _ = self.args({"args": [*self.PACK_ARGS, "--vision", "C:/m/V.strata"],
                                        "nemochonk_vision_device": "cpu",
                                        "user_args": ["--vision", "C:/m/manual.strata", "--vision-mode", "gpu"], **extra},
                                       self.RTX5090, 31.4)
            self.assertEqual(got_both_ua[got_both_ua.index("--vision") + 1], "C:/m/manual.strata")
            self.assertEqual(got_both_ua[got_both_ua.index("--vision-mode") + 1], "gpu")
        self.assertEqual(got_m[got_m.index("--kv-resident") + 1], "0")
        self.assertIn("--no-kv-grow", got_m)
        # Metal with no nemochonk_vision strips any stale --vision / --vision-mode cleanly
        got_m_off = K.engine_args({"args": [*self.PACK_ARGS, "--vision", "C:/m/V.strata", "--vision-mode", "gpu"], "backend": "metal"}, announce=False)
        self.assertNotIn("--vision", got_m_off)
        self.assertNotIn("--vision-mode", got_m_off)
        got_m2 = K.engine_args({"args": list(self.PACK_ARGS), "backend": "metal", "kv_resident": 16384, "kv_grow": True}, announce=False)
        self.assertEqual(got_m2[got_m2.index("--kv-resident") + 1], "16384")
        self.assertIn("--kv-grow", got_m2)

    def test_nemochonk_template_preserve_reasoning_cap_uses_self_template(self):
        """#105 P2-1: frontend.py:298 must call self.template.render (not self.tpl.render) so caps detects preserve_thinking."""
        import tempfile
        from pathlib import Path
        from serve import frontend
        tpl_src = (
            "[MODEL_SETTINGS]{{ reasoning_effort | default('high') }}[/MODEL_SETTINGS]"
            "{% if tools %}[AVAILABLE_TOOLS]{{ tools }}[/AVAILABLE_TOOLS]{% endif %}"
            "{% for m in messages %}"
            "{% if m.role == 'assistant' %}"
            "{% if m.reasoning_content and (preserve_thinking is not defined or preserve_thinking) %}[THINK]{{ m.reasoning_content }}[/THINK]{% endif %}"
            "{% if m.tool_calls %}{% for tc in m.tool_calls %}[TOOL_CALLS]{{ tc.function.name }}[ARGS]{{ tc.function.arguments | tojson }}{% endfor %}{% endif %}"
            "{{ m.content }}"
            "{% elif m.role == 'tool' %}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]"
            "{% else %}[INST]{{ m.content }}[/INST]{% endif %}"
            "{% endfor %}"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nemo.jinja"
            p.write_text(tpl_src, encoding="utf-8")
            ct = frontend.ChatTemplate(p)
            self.assertTrue(ct._is_nemochonk)
            self.assertTrue(ct.caps["supports_preserve_reasoning"])

    def test_layer_split_of_is_always_false_for_nemochonk(self):
        from serve.server_parts.engines import layer_split_of
        self.assertFalse(layer_split_of({"arch": "nemochonk", "gpu": [0, 1], "args": list(self.PACK_ARGS)}))
        self.assertTrue(layer_split_of({"arch": "qwen4", "gpu": [0, 1], "args": ["--native", "x"]}))

    def test_dual_amd_windows_vram_lookup_uses_hip_order_and_single_gpu_is_noop(self):
        from unittest import mock
        from serve import telemetry as T
        rx9070 = {"name": "AMD Radeon RX 9070 XT", "vram_bytes": int(15.92 * (1 << 30))}
        r9700 = {"name": "AMD Radeon AI PRO R9700", "vram_bytes": int(31.86 * (1 << 30))}
        # Single GPU -> _hip_names_for returns None (literal no-op)
        with mock.patch.object(K.os, "name", "nt"), mock.patch.object(T, "windows_amd_cards", return_value=[rx9070]):
            self.assertIsNone(K._hip_names_for({"backend": "hip"}))
        # Dual AMD reversed registry vs HIP [R9700, RX 9070 XT]: card 0 resolves R9700 (31.86 GiB), not RX 9070 XT (15.92 GiB)
        vram_by_name = {"AMD Radeon AI PRO R9700": int(31.86 * (1 << 30)), "AMD Radeon RX 9070 XT": int(15.92 * (1 << 30))}

        class _FakeOff:
            def ok(self):
                return False

        def fake_monitor(index=0, amd=False, hip_names=None):
            order = hip_names or ["AMD Radeon RX 9070 XT", "AMD Radeon AI PRO R9700"]
            mem = vram_by_name[order[index]]
            return mock.Mock(ok=lambda: True, read=lambda: {"mem_total": mem})

        cfg = {"args": list(self.PACK_ARGS), "backend": "hip", "nemochonk_dmtp5": "C:/m/D.strata"}
        with mock.patch.object(K.os, "name", "nt"), \
                mock.patch.object(T, "windows_amd_cards", return_value=[r9700, rx9070]), \
                mock.patch.object(T, "gpu_reader", side_effect=lambda *a, **k: _FakeOff()), \
                mock.patch.object(T, "monitor_reader", side_effect=fake_monitor), \
                mock.patch.object(K, "_lead_card", return_value=None), \
                mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
            got = K.engine_args(cfg, exe="C:/engine/strata-nemochonk.exe", announce=False)
        vram_gib = float(got[got.index("--vram-gib") + 1])
        self.assertGreater(vram_gib, 28.0, f"expected R9700 32 GB cap, not 16 GB RX 9070 XT cap: {got}")

    def test_dmtp5_kept_for_tesla_pg500_v100_via_compute_cap(self):
        """#10613: nvidia-smi reports V100 SXM2 as 'Tesla PG500-216'; compute_cap 7.0 classifies it as Volta."""
        from unittest import mock
        from strata_control import tune_machine
        smi_line = "0, Tesla PG500-216, 32768, 128, 580.196.07, 7.0\n"
        with mock.patch.object(tune_machine.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(tune_machine, "_run", return_value=smi_line), \
                mock.patch.object(K, "_card_gib", return_value=31.7), \
                mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
            cards = tune_machine.gpus()
            self.assertEqual(cards[0]["compute_cap"], "7.0")
            lead = K._lead_card({"gpu": [0]}, amd=False)
            self.assertEqual(lead["compute_cap"], "7.0")
            got = K.engine_args({"args": list(self.PACK_ARGS), "nemochonk_dmtp5": "C:/m/D.strata"}, announce=False)
            self.assertIn("--dmtp5", got)

    def test_dmtp5_kept_for_linux_amd_kfd_gfx_and_skips_igpu(self):
        """#10538 / #10614: Linux AMD without product_name reads KFD gfx arch, skips iGPU beside dGPU, and never strips --dmtp5 on unreadable generic names."""
        import tempfile
        from pathlib import Path
        from unittest import mock
        from strata_control import tune_machine
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # KFD node 0 = CPU, node 1 = Ryzen iGPU (512 MiB, gfx1036), node 2 = RX 7800 XT (16 GiB, gfx1101, no product_name)
            for idx, props in (
                (0, "cpu_cores_count 12\nsimd_count 0\ngfx_target_version 0\n"),
                (1, "cpu_cores_count 0\nsimd_count 8\ngfx_target_version 100306\ndrm_render_minor 128\n"),
                (2, "cpu_cores_count 0\nsimd_count 120\ngfx_target_version 110001\ndrm_render_minor 129\n"),
            ):
                p = root / f"class/kfd/kfd/topology/nodes/{idx}/properties"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(props, encoding="utf-8")
            for minor, total_mb in ((128, 512), (129, 16384)):
                dev = root / f"class/drm/renderD{minor}/device"
                dev.mkdir(parents=True, exist_ok=True)
                (dev / "mem_info_vram_total").write_text(str(total_mb * 1024 * 1024), encoding="utf-8")
                (dev / "mem_info_vram_used").write_text(str(64 * 1024 * 1024), encoding="utf-8")
            found = tune_machine._linux_amd_gpus(root, ids_paths=())
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["index"], 0)
            self.assertEqual(found[0]["name"], "AMD GPU 0")
            self.assertEqual(found[0]["gfx"], "gfx1101")
            # Lead card carries gfx1101 -> rdna3 -> keeps --dmtp5
            with mock.patch.object(tune_machine, "gpus", return_value=found), \
                    mock.patch.object(K, "_card_gib", return_value=15.9), \
                    mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
                got = K.engine_args({"args": list(self.PACK_ARGS), "backend": "hip", "nemochonk_dmtp5": "/m/D.strata"}, announce=False)
                self.assertIn("--dmtp5", got)

            # RDNA4 gfx1201 with generic name keeps --dmtp5
            rdna4 = [{"vendor": "amd", "index": 0, "name": "AMD GPU 0", "gfx": "gfx1201", "arch": "gfx1201", "vram_total_mib": 16384}]
            with mock.patch.object(tune_machine, "gpus", return_value=rdna4), \
                    mock.patch.object(K, "_card_gib", return_value=15.9), \
                    mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
                got4 = K.engine_args({"args": list(self.PACK_ARGS), "backend": "hip", "nemochonk_dmtp5": "/m/D.strata"}, announce=False)
                self.assertIn("--dmtp5", got4)

            # Unreadable generic name with NO gfx falls back to letting the engine decide (keeps --dmtp5)
            unreadable = [{"vendor": "amd", "index": 0, "name": "AMD GPU 0", "vram_total_mib": 16384}]
            with mock.patch.object(tune_machine, "gpus", return_value=unreadable), \
                    mock.patch("serve.server.hip_gpu_archs", return_value=None), \
                    mock.patch.object(K, "_card_gib", return_value=15.9), \
                    mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)):
                self.assertIsNone(K._lead_card({"gpu": [0], "backend": "hip"}, amd=True))
                got_u = K.engine_args({"args": list(self.PACK_ARGS), "backend": "hip", "nemochonk_dmtp5": "/m/D.strata"}, announce=False)
                self.assertIn("--dmtp5", got_u)

            # Identified RDNA2 gfx1030 still drops --dmtp5
            rdna2 = [{"vendor": "amd", "index": 0, "name": "AMD GPU 0", "gfx": "gfx1030", "arch": "gfx1030", "vram_total_mib": 16384}]
            with mock.patch.object(tune_machine, "gpus", return_value=rdna2), \
                    mock.patch.object(K, "_card_gib", return_value=15.9), \
                    mock.patch.object(K, "_ram_now", return_value=(0.0, 0.0)), \
                    mock.patch("builtins.print"):
                got2 = K.engine_args({"args": list(self.PACK_ARGS), "backend": "hip", "nemochonk_dmtp5": "/m/D.strata"}, announce=False)
                self.assertNotIn("--dmtp5", got2)

    def test_tool_choice_none_omits_tools_from_prompt_on_nemochonk(self):
        """#12326: NemoChonk has no logit_bias ban for [TOOL_CALLS], so tool_choice='none' omits tools from the prompt."""
        import json as _json
        import urllib.request
        from serve import server as S
        from serve.test_logit_bias import RecordingBiasEngine, SpecialTokTokenizer

        tok = SpecialTokTokenizer({"[TOOL_CALLS]": 5})
        eng = RecordingBiasEngine(tok)
        eng.nemochonk_engine = True
        svc = S.Service(eng, tok, S.ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        seen_tools: list = []
        orig_prepare = svc.prepare

        def spy_prepare(messages, tools, *a, **kw):
            seen_tools.append(tools)
            return orig_prepare(messages, tools, *a, **kw)

        svc.prepare = spy_prepare
        httpd = S.serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        tool = [{"type": "function", "function": {"name": "wetter", "description": "weather",
                                                  "parameters": {"type": "object", "properties": {"stadt": {"type": "string"}}}}}]
        try:
            for path, body in (
                ("/v1/chat/completions", {"model": "m", "max_tokens": 8, "tool_choice": "none",
                                          "messages": [{"role": "user", "content": "hi"}], "tools": tool}),
                ("/v1/messages", {"model": "m", "max_tokens": 8, "tool_choice": {"type": "none"},
                                  "messages": [{"role": "user", "content": "hi"}],
                                  "tools": [{"name": "wetter", "description": "weather",
                                             "input_schema": {"type": "object", "properties": {"stadt": {"type": "string"}}}}]}),
                ("/v1/responses", {"model": "m", "input": "hi", "max_output_tokens": 8, "tool_choice": "none",
                                   "tools": [{"type": "function", "name": "wetter",
                                              "parameters": {"type": "object", "properties": {"stadt": {"type": "string"}}}}]}),
            ):
                seen_tools.clear()
                req = urllib.request.Request(base + path, data=_json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertEqual(r.status, 200)
                self.assertEqual(seen_tools, [None], f"{path} must omit tools from prompt when tool_choice=none on NemoChonk")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
