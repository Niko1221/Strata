"""Managed local `llama-server` fallback backend for arbitrary GGUF architectures.

Allows Strata's server and CLI to run any GGUF architecture (Llama, Mistral, Gemma, Qwen dense,
DeepSeek, Phi, Command-R, etc.) with LoRA adapters (`--lora-scaled`), custom chat templates
(`--chat-template-file`), multimodal projectors (`--mmproj`), and Prometheus telemetry — without
bundling `llama-server` into Strata's default release packages.

Binary discovery order:
  1. `cfg["llama_server_exe"]`
  2. `STRATA_LLAMA_SERVER` environment variable
  3. `<components>/llama-cpp/llama-server[.exe]`
  4. System `PATH` (`shutil.which("llama-server")`)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from strata_control import engine_component as ec


class LlamaServerUnavailable(RuntimeError):
    """Raised when `llama-server` cannot be found or fails to become ready."""


def find_llama_server(cfg: dict[str, Any] | None = None) -> Path | None:
    """Resolve the `llama-server` executable without modifying anything."""
    candidates: list[str] = []
    if isinstance(cfg, dict) and cfg.get("llama_server_exe"):
        candidates.append(str(cfg["llama_server_exe"]))
    env_bin = os.environ.get("STRATA_LLAMA_SERVER", "").strip()
    if env_bin:
        candidates.append(env_bin)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    try:
        comp_bin = ec.components_dir() / "llama-cpp" / exe
        candidates.append(str(comp_bin))
    except Exception:  # noqa: BLE001
        pass
    for raw in candidates:
        p = Path(raw).expanduser()
        if p.is_file():
            return p
    found = shutil.which("llama-server")
    return Path(found) if found else None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_llama_args(cfg: dict[str, Any], port: int) -> list[str]:
    """Construct `llama-server` CLI arguments from a Strata custom run config."""
    model_path = str(cfg.get("model_path") or cfg.get("custom_source") or "")
    if not model_path:
        raise LlamaServerUnavailable("No model_path / custom_source set in run config")
    ctx = max(512, int(cfg.get("max_context") or 32768))
    ngl = int(cfg.get("gpu_layers", 999))
    parallel = max(1, int(cfg.get("parallel") or 1))
    args = [
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx),
        "-ngl", str(ngl),
        "-np", str(parallel),
        "--jinja",
        "--metrics",
        "--no-webui",
    ]
    kv = str(cfg.get("kv_quant") or "q8_0").strip().lower()
    kv_map = {"int8": "q8_0", "q8": "q8_0", "q8_0": "q8_0", "fp16": "f16", "f16": "f16", "q4_0": "q4_0"}
    kv_type = kv_map.get(kv, "q8_0")
    args += ["-ctk", kv_type, "-ctv", kv_type]

    if cfg.get("mmproj_path"):
        args += ["--mmproj", str(cfg["mmproj_path"])]
    if cfg.get("chat_template_file"):
        args += ["--chat-template-file", str(cfg["chat_template_file"])]
    for entry in cfg.get("loras") or []:
        if not isinstance(entry, dict) or not entry.get("path"):
            continue
        scale = float(entry.get("scale", 1.0))
        if abs(scale - 1.0) < 1e-6:
            args += ["--lora", str(entry["path"])]
        else:
            args += ["--lora-scaled", str(entry["path"]), f"{scale:g}"]

    sampling = cfg.get("sampling") if isinstance(cfg.get("sampling"), dict) else {}
    if "temperature" in sampling:
        args += ["--temp", str(sampling["temperature"])]
    if "top_p" in sampling:
        args += ["--top-p", str(sampling["top_p"])]
    if "top_k" in sampling:
        args += ["--top-k", str(sampling["top_k"])]
    return args


_PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract throughput and KV usage counters from `llama-server`'s `/metrics` output."""
    raw: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line)
        if m:
            raw[m.group(1)] = float(m.group(2))
    return {
        "prompt_tps": raw.get("llamacpp:prompt_tokens_seconds", 0.0),
        "decode_tps": raw.get("llamacpp:predicted_tokens_seconds", 0.0),
        "kv_usage": raw.get("llamacpp:kv_cache_usage_ratio", 0.0),
        "requests_processing": raw.get("llamacpp:requests_processing", 0.0),
    }


class LlamaServerEngine:
    """Supervises a local `llama-server` subprocess on loopback and proxies OpenAI/health/metrics."""

    def __init__(self, cfg: dict[str, Any], *, port: int | None = None) -> None:
        self.cfg = dict(cfg)
        self.max_context = int(cfg.get("max_context") or 32768)
        self.port = int(port) if port else _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self.args: list[str] = []

    def start(self, timeout_s: float = 120.0) -> None:
        if self.is_alive():
            return
        exe = find_llama_server(self.cfg)
        if exe is None:
            raise LlamaServerUnavailable(
                "llama-server executable not found. Install llama.cpp and ensure `llama-server` is on PATH, "
                "or set STRATA_LLAMA_SERVER / llama_server_exe in the run config."
            )
        self.args = build_llama_args(self.cfg, self.port)
        self._proc = subprocess.Popen(
            [str(exe), *self.args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read().decode("utf-8", "replace") if self._proc.stderr else "").strip()
                raise LlamaServerUnavailable(f"llama-server exited early ({self._proc.returncode}): {err[-300:]}")
            if self.health():
                return
            time.sleep(0.25)
        self.stop()
        raise LlamaServerUnavailable(f"llama-server did not become healthy within {timeout_s:.0f}s")

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
        self._proc = None

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=1.5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def metrics(self) -> dict[str, Any]:
        base = {"device": "llama_cpp", "running": self.is_alive(), "port": self.port, "lora_count": len(self.cfg.get("loras") or [])}
        if not self.is_alive():
            return base
        try:
            with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=1.5) as resp:
                text = resp.read().decode("utf-8", "replace")
                base.update(parse_prometheus_metrics(text))
        except (urllib.error.URLError, OSError):
            pass
        return base

    def post_json(self, path: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
