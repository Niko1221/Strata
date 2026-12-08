"""Stradata end to end, with no graphics card: a models folder with a renamed Qwen4 .strata pack (the abliterated name), its PLE table,
its draft layer and its tokenizer; the loader pairs them, plans two replicas on two simulated RX 6800 cards, writes the run config,
starts the real server (serve/server.py) on the `strata-q4-lite` stand-in (tools/q4s_mock_engine.py), and the endpoint answers:
/health, /v1/models (the model's own name listed), /api/v0/models (LM Studio), a streamed chat completion through Stradata's client,
/status and /metrics for the status panel; then `stop` ends the server.

    python -m pytest tests/terminal/test_stradata_e2e.py
"""
from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
for p in (TERMINAL, TERMINAL / "tools", TERMINAL / "serve"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

GIB = 1 << 30


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ple_gguf(path: Path) -> None:
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf
    import numpy as np
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_tensor("per_layer_token_embd.weight", np.zeros((8, 8), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _get(url, key=""):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


@unittest.skipIf(os.name == "nt", "the stand-in engine is a shell script here")
class StradataEndToEnd(unittest.TestCase):
    def test_load_serve_chat_stop(self):
        from test_qwen4_serve_e2e import small_tokenizer
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = {"STRADATA_HOME": str(tmp / "home"), "STRADATA_MODELS": str(tmp / "models"), "STRATA_DATA_DIR": str(tmp / "strata")}
            folder = tmp / "models" / "Qwen4-35B-A3B-Ultra-abliterated"
            folder.mkdir(parents=True)
            (folder / "Qwen4-35B-A3B-Ultra-abliterated.strata").write_bytes(b"STRATA\x00\x01" + b"\0" * 4088)
            (folder / "Qwen4-35B-A3B-MTP.strata").write_bytes(b"STRATA\x00\x01" + b"\0" * 64)
            _ple_gguf(folder / "Qwen4-35B-A3B-PLE-Q8_0.gguf")
            _tok_dir, tok, ids = small_tokenizer(tmp / "tokbuild")
            (folder / "tokenizer").mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                (folder / "tokenizer" / name).write_bytes((tmp / "tokbuild" / "raw" / name).read_bytes())
            script = tmp / "script.json"
            script.write_text(json.dumps([tok.encode("<think>\nok</think>\n\nhello from stradata<|im_end|>", parse_special=True)]), encoding="utf-8")
            engine = tmp / "strata-q4-lite"
            engine.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TERMINAL / "tools" / "q4s_mock_engine.py"}" "$@"\n', encoding="utf-8")
            engine.chmod(0o755)
            env.update({"STRADATA_ENGINE": str(engine), "Q4S_MOCK_SCRIPT": str(script), "Q4S_MOCK_END_IDS": f"{ids['<|im_end|>']},{ids['<|endoftext|>']}",
                        "PYTHONPATH": str(TERMINAL)})
            with mock.patch.dict(os.environ, env):
                from stradata import client, discovery, engine as E, hardware as H, session, settings, supervisor
                result = discovery.scan(tmp / "models", use_disk_cache=False)
                self.assertEqual(len(result.models), 1)
                ms = result.models[0]
                self.assertEqual((ms.family, ms.tier, ms.format), ("qwen4-35b-a3b", "Ultra", "strata"))
                self.assertIsNotNone(ms.ple, "the PLE table next to a renamed pack is found")
                self.assertIsNotNone(ms.mtp)
                self.assertTrue(ms.can_start(), ms.missing)
                hw = H.Hardware("Linux", "Linux Mint 22 MATE", "6.8", "MATE", "box", H.Cpu("AMD Ryzen 5 3600 6-Core Processor", 6, 12, True),
                                H.Memory(total=64 * GIB, available=60 * GIB, memlock_limit=8 << 20),
                                gpus=[H.Gpu(0, "amd", "AMD Radeon RX 6800", "gfx1030", vram_total=16 * GIB, vram_used=GIB // 2, display=True, link_speed_gts=16.0, link_width=16),
                                      H.Gpu(1, "amd", "AMD Radeon RX 6800", "gfx1030", vram_total=16 * GIB, vram_used=0, link_speed_gts=16.0, link_width=16)])
                eng = E.find("hip", ask=False)
                self.assertTrue(eng.found)
                s = settings.load()
                port = _free_port()
                s.set("port", port)
                s.set("host", "127.0.0.1")
                prep = session.prepare(ms, hw, eng, s.effective(ms.id))
                self.assertEqual(prep.plan.mode, "replicas")
                self.assertEqual(prep.config["model_name"], "qwen4-35b-a3b-ultra")
                self.assertIn("Qwen4-35B-A3B-Ultra-abliterated", prep.config["aliases"])
                self.assertEqual([r["gpus"] for r in prep.config["replicas"]], [[0], [1]])
                state = session.start(prep)
                try:
                    c = client.Client(port)
                    deadline = time.time() + 90
                    while time.time() < deadline and not c.health():
                        self.assertTrue(supervisor.alive(state["pid"]), "\n".join(supervisor.tail(state["server_log"], 60)))
                        time.sleep(0.3)
                    health = c.health()
                    self.assertIsNotNone(health, "\n".join(supervisor.tail(state["server_log"], 80)))
                    prog = session.Progress()
                    for line in supervisor.tail(state["server_log"], 400):
                        prog.feed("server", line)
                    self.assertTrue(prog.ready)
                    names = [m["id"] for m in _get(f"http://127.0.0.1:{port}/v1/models")["data"]]
                    self.assertIn("qwen4-35b-a3b-ultra", names)
                    self.assertIn("Qwen4-35B-A3B-Ultra-abliterated", names)
                    lm = _get(f"http://127.0.0.1:{port}/api/v0/models")["data"]
                    self.assertEqual(lm[0]["type"], "llm")
                    self.assertEqual(lm[0]["state"], "loaded")
                    pieces = list(c.chat_stream([{"role": "user", "content": "hi"}], model="Qwen4-35B-A3B-Ultra-abliterated", max_tokens=64))
                    text = "".join(v for k, v in pieces if k == "content")
                    self.assertIn("hello from stradata", text, pieces)
                    self.assertTrue(any(k == "usage" for k, _ in pieces))
                    metrics = c.metrics()
                    self.assertEqual(metrics["totals"]["requests"], 1)
                    from stradata.tui.panel import panel_from, render
                    panel = panel_from(metrics, c.status(), health)
                    self.assertEqual(panel.requests_total, 1)
                    render(panel)
                    self.assertEqual(supervisor.running()["model_id"], ms.id)
                finally:
                    if os.environ.get("STRADATA_E2E_SHOW"):
                        print("\n".join(supervisor.tail(state["server_log"], 60)))
                    self.assertTrue(supervisor.stop(timeout=30))
                self.assertIsNone(supervisor.running())


if __name__ == "__main__":
    unittest.main()
