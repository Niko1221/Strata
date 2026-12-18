import sys
import unittest
from pathlib import Path

TERMINAL_DIR = Path(__file__).resolve().parents[1]
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import frontend, nemochonk_dialect, nemochonk_kind
from strata_control import nemochonk_family, nemochonk_fit, shape_engine


class TestNemochonkTui(unittest.TestCase):
    def test_shape_engine(self):
        self.assertIn(shape_engine.NEMOCHONK_SHAPE, shape_engine.CUSTOM_SHAPES)
        self.assertTrue(shape_engine.exe_name(shape_engine.NEMOCHONK_SHAPE).startswith("strata-nemochonk"))

    def test_asymmetric_dual_gpu_plan_puts_stronger_primary(self):
        # Order reversed: 4060 Ti first, 5080 second -> 5080 (index 1) must become primary, 4060 Ti (index 0) peer
        gpus = [
            {"index": 0, "name": "RTX 4060 Ti", "compute_cap": "8.9", "vram_gb": 16},
            {"index": 1, "name": "RTX 5080", "compute_cap": "12.0", "vram_gb": 16},
        ]
        plan = nemochonk_fit.plan_nemochonk(gpus, ram_gb=95.0, ctx=8192, mtp=True)
        self.assertEqual(plan["mode"], "peer_direct")
        self.assertIn("--peer-device", plan["args"])
        self.assertEqual(plan["args"][plan["args"].index("--gpu-ids") + 1], "1")
        self.assertEqual(plan["args"][plan["args"].index("--peer-device") + 1], "0")
        self.assertEqual(plan["args"][plan["args"].index("--peer-direct") + 1], "1")
        self.assertEqual(plan["args"][plan["args"].index("--mtp") + 1], "1")

    def test_symmetric_dual_gpu_uses_split_pipeline(self):
        gpus = [
            {"index": 0, "name": "RTX 3090", "compute_cap": "8.6", "vram_gb": 24},
            {"index": 1, "name": "RTX 3090", "compute_cap": "8.6", "vram_gb": 24},
        ]
        plan = nemochonk_fit.plan_nemochonk(gpus, ram_gb=128.0)
        self.assertEqual(plan["mode"], "split_pipeline")
        self.assertIn("--gpus", plan["args"])
        self.assertEqual(plan["args"][plan["args"].index("--gpus") + 1], "2")

    def test_gguf_disables_mtp_in_run_config(self):
        gpus = [{"index": 0, "name": "RTX 5080", "compute_cap": "12.0", "vram_gb": 16}]
        cfg = nemochonk_family.build_run_config(
            r"D:\StrataModels\NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M-00001-of-00002.gguf",
            r"d:\test\Strata-nemochonk\build-nemochonk\strata-nemochonk.exe",
            gpus,
            ram_gb=95.0,
        )
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertFalse(cfg["mtp"])
        self.assertTrue(nemochonk_kind.is_nemochonk(cfg))
        self.assertIn("--serve", nemochonk_kind.engine_args(cfg))

    def test_nemochonk_dialect_streaming_think_and_tool_call(self):
        d = nemochonk_dialect.NemochonkDialect()
        # Split [THINK] and [CALLS] across multiple deltas
        chunks = [
            "[THI",
            "NK]2+2=4[/TH",
            "INK]Answer: [CAL",
            "LS]get_weather[AR",
            "GS]{\"city\": \"Paris\", \"unit\": \"c\"}",
            " done",
        ]
        out = "".join(d.feed(c) for c in chunks) + d.feed("", final=True)
        self.assertEqual(
            out,
            "<think>2+2=4</think>Answer: <tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nParis\n</parameter>\n<parameter=unit>\nc\n</parameter>\n"
            "</function>\n</tool_call> done",
        )

    def test_nemochonk_output_parser_events(self):
        p = frontend.NemochonkOutputParser()
        evs = p.feed("[THINK]plan[/THINK]ok") + p.finish("stop")
        types = [(e.kind, e.text) for e in evs if e.kind in ("reasoning", "content")]
        self.assertIn(("reasoning", "plan"), types)
        self.assertIn(("content", "ok"), types)

    def test_render_v15_prompt(self):
        s = nemochonk_dialect.render_v15_prompt(
            [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}],
            reasoning_effort="low",
        )
        self.assertTrue(s.startswith("<s>[MODEL_SETTINGS]"))
        self.assertIn("[SYSTEM_PROMPT]Be brief[/SYSTEM_PROMPT]", s)
        self.assertTrue(s.endswith("[INST]Hi[/INST]"))

    def test_nemochonk_dialect_official_tool_calls_tag(self):
        d = nemochonk_dialect.NemochonkDialect()
        chunks = [
            "[TOOL_CAL",
            "LS]search_docs[AR",
            "GS]{\"query\": \"strata\"}",
        ]
        out = "".join(d.feed(c) for c in chunks) + d.feed("", final=True)
        self.assertEqual(
            out,
            "<tool_call>\n<function=search_docs>\n<parameter=query>\nstrata\n</parameter>\n</function>\n</tool_call>",
        )

    def test_nemochonk_output_parser_tool_call_flush(self):
        p = frontend.NemochonkOutputParser()
        evs = p.feed("[TOOL_CALLS]run[ARGS]{\"x\": 1}") + p.finish("stop")
        tool_evs = [e for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(tool_evs), 1)
        self.assertEqual(tool_evs[0].call.name, "run")


if __name__ == "__main__":
    unittest.main()
