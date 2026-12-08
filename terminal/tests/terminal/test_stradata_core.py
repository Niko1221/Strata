"""Stradata's pieces, no graphics card and no network: the GGUF reader, the pairing of model files by content (a renamed Qwen4 pack finds its
PLE table), the plan for two RX 6800 cards, the settings file, the themes, the status panel, the loading stages, the LM Studio models list,
and the two shared fixes it depends on (a renamed .strata tier is still its tier; --ple-io / --ram-budget-mib reach an engine that has them).

    python -m pytest tests/terminal/test_stradata_core.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

GIB = 1 << 30


def _gguf_module():
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf
    return gguf


def write_gguf(path: Path, arch: str, tensors: dict, kv: dict | None = None) -> Path:
    gguf = _gguf_module()
    import numpy as np
    w = gguf.GGUFWriter(str(path), arch=arch)
    for k, v in (kv or {}).items():
        if isinstance(v, str):
            w.add_string(k, v)
        elif isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_int32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, list):
            w.add_array(k, v)
    for name, shape in tensors.items():
        w.add_tensor(name, np.zeros(shape, dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def write_strata(path: Path, size: int = 4096) -> Path:
    with open(path, "wb") as f:
        f.write(b"STRATA\x00\x01" + b"\0" * 4088)
        f.truncate(size)
    return path


def rx6800_pair(**over):
    from stradata import hardware as H
    mem = H.Memory(total=int(62.7 * GIB), available=58 * GIB, memlock_limit=over.pop("memlock", 8 << 20))
    gpus = [H.Gpu(0, "amd", "AMD Radeon RX 6800", "gfx1030", vram_total=16 * GIB, vram_used=GIB // 2, display=True, link_speed_gts=16.0, link_width=16),
            H.Gpu(1, "amd", "AMD Radeon RX 6800", "gfx1030", vram_total=16 * GIB, vram_used=0, link_speed_gts=16.0, link_width=over.pop("link1", 16))]
    return H.Hardware("Linux", "Linux Mint 22 MATE", "6.8", "MATE", "box", H.Cpu("AMD Ryzen 5 3600 6-Core Processor", 6, 12, True), mem, gpus=gpus)


def engine(version="0.1.76", **features):
    from stradata import engine as E
    return E.EngineInfo(found=True, version=version, backend="hip", features=features)


class Isolated(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.env = mock.patch.dict(os.environ, {"STRADATA_HOME": str(self.tmp / "home"), "STRADATA_MODELS": str(self.tmp / "models")})
        self.env.start()
        from stradata import discovery
        discovery._CACHE.clear()

    def tearDown(self):
        self.env.stop()
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)


class SharedFixes(Isolated):
    def test_a_renamed_tier_is_still_its_tier(self):
        from strata_control import qwen4_family as F
        self.assertEqual(F.build_of_file("Qwen4-35B-A3B-Ultra.strata"), "Ultra")
        self.assertEqual(F.build_of_file("/m/Qwen4-35B-A3B-Ultra-abliterated.strata"), "Ultra")
        self.assertEqual(F.build_of_file("C:\\m\\Qwen4-35B-A3B-Balanced-abliterated.strata"), "Balanced")
        self.assertEqual(F.build_of_file("qwen4_35b_a3b_compact_v2.strata"), "Compact")
        for name in ("Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Vision.strata", "Qwen4-35B-A3B-PLE-Q8_0.gguf", "ultra.strata",
                     "Qwen4-35B-A3B-Ultra-Balanced.strata", "", None):
            self.assertIsNone(F.build_of_file(name), name)

    def test_a_tier_is_known_by_its_exact_size(self):
        from strata_control import qwen4_family as F
        p = write_strata(self.tmp / "my-merge.strata", F.FILES["Qwen4-35B-A3B-Balanced.strata"][0])
        self.assertEqual(F.build_of_file(str(p)), "Balanced")
        self.assertIsNone(F.build_of_file(str(write_strata(self.tmp / "other.strata", 12345))))

    def test_the_server_starts_a_renamed_pack_on_the_strata_engine(self):
        from serve import qwen4_kind as K
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-custom-x", "backend": "hip",
               "args": ["--model", "/m/Qwen4-35B-A3B-Ultra-abliterated.strata", "--ple-gguf", "/m/Qwen4-35B-A3B-PLE-Q8_0.gguf", "--max-ctx", "65536"]}
        self.assertTrue(K.is_strata_build(cfg))

    def test_ple_io_and_ram_budget_reach_only_an_engine_that_has_them(self):
        from serve import qwen4_kind as K
        from strata_control import qwen4_family as F
        cfg = {"exe": "component:strata-q4-lite/strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ultra", "backend": "hip",
               "args": ["--model", "/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "/m/p.gguf", "--max-ctx", "65536", "--ple-io", "mmap", "--ram-budget-mib", "18000"]}
        with mock.patch.object(F, "installed_engine_version", return_value="0.1.76"):
            out = K.strata_engine_args(cfg, announce=False)
            self.assertEqual(out[out.index("--ple-io") + 1], "mmap")
            self.assertEqual(out[out.index("--ram-budget-mib") + 1], "18000")
        with mock.patch.object(F, "installed_engine_version", return_value="0.1.74"):
            out = K.strata_engine_args(cfg, announce=False)
            self.assertNotIn("--ple-io", out)
            self.assertNotIn("--ram-budget-mib", out)
        self.assertNotIn("--ple-io", F.STRATA_SERVE_FLAGS.copy())       # the static table is unchanged


class GgufReader(Isolated):
    def test_every_key_the_template_and_the_sampling(self):
        from stradata import gguf as G
        p = write_gguf(self.tmp / "m.gguf", "qwen35moe", {"token_embd.weight": (4, 8)},
                       {"general.name": "Test 35B", "qwen35moe.context_length": 262144, "tokenizer.chat_template": "{{ messages }}",
                        "tokenizer.chat_template.tool_use": "TOOLS", "general.sampling.temp": 0.6, "general.sampling.top_k": 20,
                        "general.sampling.top_p": 0.95, "general.sampling.penalty_repeat": 1.05, "general.sampling.sequence": "edkypmxt",
                        "tokenizer.ggml.eos_token_id": 7, "general.file_type": 15})
        info = G.read(p)
        self.assertEqual(info.arch, "qwen35moe")
        self.assertEqual(info.name, "Test 35B")
        self.assertEqual(info.context_length, 262144)
        self.assertEqual(info.chat_template, "{{ messages }}")
        self.assertEqual(sorted(info.chat_templates), ["default", "tool_use"])
        self.assertEqual(info.sampling(), {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "repetition_penalty": 1.05})
        self.assertEqual(info.sampling_info(), {"sequence": "edkypmxt"})
        self.assertEqual(info.special_tokens(), {"eos_token_id": 7})
        self.assertEqual(info.file_type, "Q4_K_M")
        self.assertEqual(info.role(), "model")
        self.assertEqual([t.name for t in info.tensors], ["token_embd.weight"])

    def test_long_arrays_are_summarised_and_roles(self):
        from stradata import gguf as G
        gguf = _gguf_module()
        import numpy as np
        p = self.tmp / "tok.gguf"
        w = gguf.GGUFWriter(str(p), arch="llama")
        w.add_token_list([f"t{i}" for i in range(5000)])
        w.add_tensor("x", np.zeros((2, 2), dtype=np.float16))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        info = G.read(p)
        self.assertEqual(info.kv["tokenizer.ggml.tokens"], G.ArrayInfo("string", 5000))
        self.assertEqual(info.vocab_size, 5000)
        mm = G.read(write_gguf(self.tmp / "mmproj-F16.gguf", "clip", {"v.patch_embd.weight": (4, 4)}, {"clip.projector_type": "qwen3vl_merger"}))
        self.assertEqual((mm.role(), mm.projector_type), ("mmproj", "qwen3vl_merger"))
        ple = G.read(write_gguf(self.tmp / "ple.gguf", "qwen4exp", {"per_layer_token_embd.weight": (8, 8)}))
        self.assertEqual(ple.role(), "ple")
        bad = self.tmp / "bad.gguf"
        bad.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\xff" * 16)
        self.assertIsNone(G.safe_read(bad)[0])
        self.assertIsNotNone(G.safe_read(bad)[1])


class Pairing(Isolated):
    def qwen4_folder(self, name="Qwen4-35B-A3B-Ultra-abliterated", ple_here=True):
        d = self.tmp / "models" / name
        d.mkdir(parents=True)
        write_strata(d / f"{name}.strata", 28_078_309_376)
        if ple_here:
            write_gguf(d / "Qwen4-35B-A3B-PLE-Q8_0.gguf", "qwen4exp", {"per_layer_token_embd.weight": (8, 8)})
        write_strata(d / "Qwen4-35B-A3B-MTP.strata")
        write_strata(d / "Qwen4-35B-A3B-Vision.strata")
        (d / "tokenizer").mkdir()
        (d / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
        return d

    def test_a_renamed_pack_finds_its_ple_table_and_companions(self):
        from stradata import discovery as D
        self.qwen4_folder()
        r = D.scan(self.tmp / "models", use_disk_cache=False)
        self.assertEqual(len(r.models), 1)
        m = r.models[0]
        self.assertEqual((m.id, m.family, m.tier, m.format), ("Qwen4-35B-A3B-Ultra-abliterated", "qwen4-35b-a3b", "Ultra", "strata"))
        self.assertEqual(m.ple.name, "Qwen4-35B-A3B-PLE-Q8_0.gguf")
        self.assertEqual(m.ple.quant, "Q8")
        self.assertEqual((m.mtp.name, m.vision.name), ("Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Vision.strata"))
        self.assertTrue(m.has_vision_files)
        self.assertTrue(m.can_start(), m.missing)
        self.assertEqual(len(m.files), 4)

    def test_a_ple_table_in_the_models_folder_serves_the_packs_below(self):
        from stradata import discovery as D
        self.qwen4_folder(ple_here=False)
        write_gguf(self.tmp / "models" / "Qwen4-35B-A3B-PLE-Q4.gguf", "qwen4exp", {"per_layer_token_embd.weight": (8, 8)})
        m = D.scan(self.tmp / "models", use_disk_cache=False).models[0]
        self.assertEqual(m.ple.name, "Qwen4-35B-A3B-PLE-Q4.gguf")
        self.assertTrue(m.can_start())

    def test_what_is_missing_is_said(self):
        from stradata import discovery as D
        d = self.qwen4_folder(ple_here=False)
        (d / "tokenizer" / "tokenizer.json").unlink()
        (d / "Qwen4-35B-A3B-MTP.strata").unlink()
        m = D.scan(self.tmp / "models", use_disk_cache=False).models[0]
        self.assertFalse(m.can_start())
        self.assertTrue(any("PLE table" in x for x in m.missing))
        self.assertTrue(any("tokenizer" in x for x in m.missing))
        self.assertIn("Qwen4-35B-A3B-MTP.strata", [x[0] for x in m.downloadable])

    def test_other_ggufs_are_listed_with_the_reason(self):
        from stradata import discovery as D
        d = self.tmp / "models" / "llama"
        d.mkdir(parents=True)
        write_gguf(d / "Llama-3-8B-Q4_K_M.gguf", "llama", {"token_embd.weight": (4, 4)}, {"tokenizer.chat_template": "x"})
        write_gguf(d / "mmproj-model-f16.gguf", "clip", {"v.w": (4, 4)})
        m = D.scan(self.tmp / "models", use_disk_cache=False).models[0]
        self.assertFalse(m.supported)
        self.assertIn("llama", m.reason)
        self.assertEqual(m.mmproj.name, "mmproj-model-f16.gguf")
        self.assertTrue(m.has_vision_files)

    def test_split_ggufs_are_one_model(self):
        from stradata import discovery as D
        d = self.tmp / "models" / "split"
        d.mkdir(parents=True)
        for i in (1, 2):
            write_gguf(d / f"Big-Q4-0000{i}-of-00003.gguf", "llama", {f"t{i}": (2, 2)})
        m = D.scan(self.tmp / "models", use_disk_cache=False).models[0]
        self.assertEqual(len(m.shards), 2)
        self.assertTrue(any("parts 3 of 3" in x for x in m.missing))


class Planning(Pairing):
    def plan(self, settings=None, hw=None, eng=None):
        from stradata import discovery as D, planner as P, settings as S
        if not any((self.tmp / "models").glob("*")):
            self.qwen4_folder()
        m = D.scan(self.tmp / "models", use_disk_cache=False).models[0]
        s = S.Settings(path=self.tmp / "s.json")
        for k, v in (settings or {}).items():
            s.set(k, v)
        return P.plan(m, hw or rx6800_pair(), eng or engine(vision="1", parallel="1"), s.effective(m.id))

    def test_two_rx6800_run_two_replicas_at_64k(self):
        p = self.plan()
        self.assertTrue(p.ok, p.errors)
        self.assertEqual((p.mode, p.cards, p.context, p.kv), ("replicas", [0, 1], 65536, "int8"))
        self.assertTrue(p.mtp)
        self.assertEqual(p.ple_io, "mmap")
        self.assertIsNotNone(p.ram_budget_mib)
        self.assertTrue(p.ram["fits"])
        self.assertEqual(p.vram_reserve_mib, {0: 1024, 1: 512})                 # the card with the screen keeps more free
        self.assertEqual(p.replica_args, {0: ["--vram-reserve", "1024"], 1: ["--vram-reserve", "512"]})
        a = p.args
        self.assertEqual(a[a.index("--max-ctx") + 1], "65536")
        self.assertEqual(a[a.index("--vision-device") + 1], "cpu")               # Ultra spills: the cards keep their memory for experts
        for cp in p.card_plans:
            self.assertGreater(cp.experts_frac, 0.3)
            self.assertLess(cp.experts_frac, 0.5)
        self.assertEqual(p.sampling, {})                                       # the model's own per-mode values (the card's)
        self.assertEqual(p.sampling_view["instruct"]["presence_penalty"], 1.5)

    def test_single_mode_takes_the_faster_link_when_experts_spill(self):
        p = self.plan({"gpu_mode": "single"}, hw=rx6800_pair(link1=4))
        self.assertEqual((p.mode, p.cards), ("single", [0]))
        self.assertIn("--vram-reserve", p.args)
        p2 = self.plan({"gpu_mode": "single", "main_gpu": "1"})
        self.assertEqual(p2.cards, [1])

    def test_an_older_engine_gets_no_ram_flags_and_no_pictures(self):
        p = self.plan(eng=engine("0.1.74"))
        self.assertNotIn("--ple-io", p.args)
        self.assertNotIn("--ram-budget-mib", p.args)
        self.assertNotIn("--vision", p.args)
        self.assertTrue(any("does not read pictures" in w for w in p.warnings))

    def test_an_unlimited_memlock_locks_the_table_for_one_engine(self):
        p = self.plan({"gpu_mode": "single"}, hw=rx6800_pair(memlock=None))
        self.assertEqual(p.ple_io, "auto")
        self.assertNotIn("--ple-io", p.args)
        self.assertIn("--ram-reserve-mib", p.args)

    def test_custom_sampling_and_context(self):
        p = self.plan({"sampling_source": "custom", "temperature": "0.6", "top_k": 40, "context": 131072})
        self.assertEqual(p.sampling, {"temperature": 0.6, "top_k": 40})
        self.assertEqual(p.context, 131072)

    def test_no_engine_or_no_card_cannot_start(self):
        from stradata import engine as E, hardware as H
        p = self.plan(eng=E.EngineInfo())
        self.assertFalse(p.ok)
        self.assertTrue(any("engine is not installed" in e for e in p.errors))
        hw = rx6800_pair()
        hw.gpus = []
        self.assertFalse(self.plan(hw=hw).ok)

    def test_a_context_the_card_cannot_hold_is_refused(self):
        hw = rx6800_pair()
        for g in hw.gpus:
            g.vram_used = 14 * GIB
        p = self.plan(hw=hw)
        self.assertFalse(p.ok)
        self.assertTrue(any("smaller context" in e for e in p.errors))

    def test_the_run_config(self):
        from stradata import runconfig
        p = self.plan({"api_key": "k1", "model_alias": "my-model"})
        cfg = runconfig.build(p, {"host": "0.0.0.0", "port": 8080, "api_key": "k1", "model_alias": "my-model", "allowed_hosts": "llm.lan"},
                              tokenizer_dir=self.tmp / "tok", log=self.tmp / "e.log")
        self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ultra")
        self.assertEqual(cfg["aliases"][:2], ["my-model", "Qwen4-35B-A3B-Ultra-abliterated"])
        self.assertEqual(cfg["replicas"], [{"gpus": [0], "args": ["--vram-reserve", "1024"]}, {"gpus": [1], "args": ["--vram-reserve", "512"]}])
        self.assertIs(cfg["replica_cpus"], False)
        self.assertEqual(cfg["api_key"], "k1")
        self.assertIn("llm.lan", cfg["allowed_hosts"])
        self.assertEqual(cfg["qwen4_mtp_mode"], "on")
        self.assertEqual((cfg["arch"], cfg["backend"], cfg["port"]), ("qwen4exp_q4_lite", "hip", 8080))


class SettingsFile(Isolated):
    def test_check_save_load_and_overrides(self):
        from stradata import settings as S
        s = S.load(self.tmp / "s.json")
        self.assertEqual(s.get("context"), 65536)
        self.assertEqual(s.get("port"), 8080)
        s.set("port", "9090")
        s.set("context", 131072, "m1")
        s.set("gpus", "0,1")
        with self.assertRaises(S.SettingError):
            s.set("port", 70000)
        with self.assertRaises(S.SettingError):
            s.set("host", "0.0.0.0", "m1")                              # the same for every model
        with self.assertRaises(S.SettingError):
            s.set("top_k", 65)
        s.save()
        self.assertEqual(oct(os.stat(self.tmp / "s.json").st_mode & 0o777), "0o600")
        t = S.load(self.tmp / "s.json")
        self.assertEqual((t.get("port"), t.get("context"), t.get("context", "m1"), t.get("gpus")), (9090, 65536, 131072, [0, 1]))
        t.clear("context", "m1")
        self.assertEqual(t.get("context", "m1"), 65536)
        self.assertEqual(S.check("parallel", "auto"), "auto")
        self.assertIsNone(S.check("temperature", ""))

    def test_a_damaged_file_gives_the_defaults(self):
        from stradata import settings as S
        p = self.tmp / "s.json"
        p.write_text("{not json", encoding="utf-8")
        s = S.load(p)
        self.assertEqual(s.get("port"), 8080)
        self.assertTrue(s.problems)
        self.assertTrue((self.tmp / "s.json.bad").exists())
        p.write_text(json.dumps({"settings": {"port": "x", "context": 32768}}), encoding="utf-8")
        s = S.load(p)
        self.assertEqual((s.get("port"), s.get("context")), (8080, 32768))


class Themes(unittest.TestCase):
    def test_saved_themes_are_checked(self):
        from stradata import themes as T
        self.assertIsNotNone(T.clean_theme("my-theme", {"primary": "#112233", "background": "#000000"}))
        self.assertIsNone(T.clean_theme("Bad Name", {"primary": "#112233"}))
        self.assertIsNone(T.clean_theme("ok", {"primary": "red"}))
        self.assertIsNone(T.clean_theme("ok", {"background": "#000000"}))
        names = T.theme_names({"my-theme": {"primary": "#112233"}, "stradata": {"primary": "#000000"}})
        self.assertEqual(names[0], "stradata")
        self.assertIn("my-theme", names)
        for name, colours in T.OWN_THEMES.items():
            self.assertEqual(T.clean_theme(name, colours)["primary"], colours["primary"])


class Panel(unittest.TestCase):
    def test_from_the_servers_answers(self):
        from rich.console import Console
        from stradata.tui.panel import PanelData, bar, panel_from, render, sparkline
        metrics = {"live": {"state": "generating", "phase": "answering", "tok_s": 88.4, "generated": 120, "prompt_tokens": 900},
                   "requests": [{"decode_tok_s": 90.1, "prompt_read": 2000, "prompt_ms": 1000, "first_engine_token_s": 1.1, "output_tokens": 300,
                                 "drafts_offered": 100, "drafts_accepted": 60}],
                   "totals": {"requests": 3, "output_tokens": 900}}
        d = panel_from(metrics, {"busy": True, "phase": "answering", "generated": 120, "max_tokens": 4096, "tail": "hello"}, {"status": "ok"})
        self.assertEqual((d.state, d.phase, d.tok_s, d.last_prefill, d.drafts, d.requests_total), ("busy", "answering", 88.4, 2000.0, (100, 60), 3))
        d.gpus = [{"label": "GPU0", "used": 14 * GIB, "total": 16 * GIB, "busy": 97, "temp": 71, "power": 200}]
        console = Console(width=46, record=True)
        console.print(render(d, 44))
        text = console.export_text()
        for word in ("WORKING", "88.4 tok/s", "120/4,096", "60/100", "GPU0"):
            self.assertIn(word, text)
        self.assertEqual(len(sparkline([1, 2, 3], 10)), 10)
        self.assertEqual(len(bar(0.5, 12)), 12)
        idle = panel_from({"live": {"state": "idle"}, "requests": [], "totals": {}}, {"busy": False}, {"status": "ok"}, PanelData())
        self.assertEqual(idle.state, "ready")


class LoadingStages(unittest.TestCase):
    def test_the_engines_lines_move_the_bar(self):
        from stradata.session import Progress
        p = Progress()
        p.feed("engine.r0.log", "model qwen4-35b-a3b tier Ultra format strata_v1.2 geometry q4_lite, 894 trunk tensors")
        p.feed("engine.r1.log", "model qwen4-35b-a3b tier Ultra format strata_v1.2 geometry q4_lite, 894 trunk tensors")
        self.assertEqual(p.stage, "header")
        p.feed("engine.r0.log", "experts: 4100 in VRAM (9.10 GiB), 6140 in pinned host memory (14.20 GiB), ranked by strp; card free before 15.20 GiB (elastic)")
        self.assertLess(p.share, 0.7)                                       # the other replica is not there yet
        p.feed("engine.r1.log", "experts: 4300 in VRAM (9.60 GiB), 5940 in pinned host memory (13.70 GiB), ranked by strp; card free before 15.70 GiB (elastic)")
        self.assertEqual(p.stage, "experts")
        self.assertEqual(p.experts["engine.r0.log"], (4100, 9.1, 6140, 14.2))
        p.feed("server", "strata-q4-lite: unknown option --foo")
        self.assertTrue(p.errors)
        p.feed("server", "ready: http://127.0.0.1:8080/v1  (OpenAI: ...)")
        self.assertTrue(p.ready)
        self.assertEqual(p.share, 1.0)


class LogFollowing(Isolated):
    def test_new_lines_only_and_a_new_file(self):
        from stradata.supervisor import LogFollower
        p = self.tmp / "a.log"
        p.write_text("one\ntwo\npart", encoding="utf-8")
        f = LogFollower(p)
        self.assertEqual(f.read(), ["one", "two"])
        with open(p, "a", encoding="utf-8") as out:
            out.write("ial\nthree\n")
        self.assertEqual(f.read(), ["partial", "three"])
        self.assertEqual(f.read(), [])
        p.unlink()
        p.write_text("fresh\n", encoding="utf-8")
        self.assertEqual(f.read(), ["fresh"])


class LmStudio(unittest.TestCase):
    def test_the_models_list(self):
        sys.path.insert(0, str(TERMINAL))
        from serve import lmstudio

        class Svc:
            model, aliases, model_arch, idle_unload_s, started_at = "qwen4-35b-a3b-ultra", ["Qwen4-35B-A3B-Ultra-abliterated"], "qwen4exp_q4_lite", 0, 1.0

            def has_vision(self):
                return True

            def loaded(self):
                return True

            def reported_ctx(self):
                return 65536
        data = lmstudio.models_payload(Svc())["data"]
        self.assertEqual([m["id"] for m in data], ["qwen4-35b-a3b-ultra", "Qwen4-35B-A3B-Ultra-abliterated"])
        self.assertEqual((data[0]["type"], data[0]["state"], data[0]["max_context_length"]), ("vlm", "loaded", 65536))
        self.assertIn("vision", data[0]["capabilities"])
        self.assertEqual(lmstudio.POST_ALIASES["/api/v0/chat/completions"], "/v1/chat/completions")


class Tokenizer(Isolated):
    def test_the_template_comes_from_the_models_files(self):
        from stradata import tokenizer as T
        d = self.tmp / "tok"
        d.mkdir()
        (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": "FROM-CONFIG"}), encoding="utf-8")
        self.assertEqual(T.template_text({"tokenizer_config.json": d / "tokenizer_config.json"}), "FROM-CONFIG")
        (d / "chat_template.jinja").write_text("FROM-FILE\r\n", encoding="utf-8")
        self.assertEqual(T.template_text({"tokenizer_config.json": d / "tokenizer_config.json", "chat_template.jinja": d / "chat_template.jinja"}), "FROM-FILE\n")
        files = T.with_shipped_qwen4({})
        self.assertEqual(sorted(files), ["chat_template.jinja", "generation_config.json", "tokenizer_config.json"])
        self.assertEqual(T.generation_config(files)["top_k"], 20)


if __name__ == "__main__":
    unittest.main()
