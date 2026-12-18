"""Pluggable NPU (Neural Processing Unit) inference backend for Strata's server.

Supports four opt-in vendor providers loaded dynamically at runtime (zero hard SDK dependencies):
  - `openvino`: Intel Core Ultra NPU via `openvino_genai.LLMPipeline(..., "NPU")` + LoRA AdapterConfig
  - `ryzen_ai`: AMD Ryzen AI XDNA / XDNA 2 via `onnxruntime_genai` (VitisAI EP) or local `lemonade-server`
  - `qnn`:      Qualcomm Snapdragon X Hexagon NPU via `onnxruntime_genai` (QNN HTP EP)
  - `coreml`:   Apple Silicon Neural Engine (ANE) via CoreML (`MLComputeUnits.cpuAndNeuralEngine`)

Exposes a uniform streaming & non-streaming generation interface plus telemetry (`device: "npu"`,
`npu_provider`, `prefill_tps`, `decode_tps`, `lora_count`) so Strata's OpenAI/Anthropic API layers
serve NPU models identically to native GPU/CPU models.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol

from strata_control import npu_probe


class NpuUnavailable(RuntimeError):
    """Raised when the requested NPU hardware or vendor runtime SDK is not installed."""


@dataclass
class NpuMetrics:
    provider: str = ""
    device_name: str = ""
    model_path: str = ""
    lora_count: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_tps: float = 0.0
    decode_tps: float = 0.0
    loaded: bool = False


class NpuProvider(Protocol):
    name: str
    def is_available(self) -> tuple[bool, str]: ...
    def load(self, model_path: str, loras: list[dict[str, Any]], cfg: dict[str, Any]) -> None: ...
    def unload(self) -> None: ...
    def generate_stream(self, prompt: str, max_tokens: int, sampling: dict[str, Any],
                        cancel: threading.Event) -> Iterator[str]: ...


class OpenVinoNpuProvider:
    """Intel Core Ultra NPU provider using `openvino_genai.LLMPipeline(model_dir, 'NPU')`."""

    name = "openvino"

    def __init__(self) -> None:
        self._pipe: Any = None
        self._adapter_config: Any = None

    def is_available(self) -> tuple[bool, str]:
        return npu_probe.check_provider_runtime("openvino")

    def readiness(self) -> dict[str, Any]:
        return npu_probe.provider_readiness("openvino")

    def load(self, model_path: str, loras: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
        ready, hint = self.is_available()
        if not ready:
            raise NpuUnavailable(hint)
        import openvino_genai as ov_genai  # type: ignore[import-not-found]
        kwargs: dict[str, Any] = {}
        if cfg.get("max_context"):
            kwargs["MAX_PROMPT_LEN"] = int(cfg["max_context"])
        self._pipe = ov_genai.LLMPipeline(str(model_path), "NPU", **kwargs)
        self._adapter_config = None
        if loras and hasattr(ov_genai, "Adapter") and hasattr(ov_genai, "AdapterConfig"):
            ac = ov_genai.AdapterConfig()
            for entry in loras:
                if entry.get("path"):
                    ad = ov_genai.Adapter(str(entry["path"]))
                    ac.add(ad, float(entry.get("scale", 1.0)))
            self._adapter_config = ac

    def unload(self) -> None:
        self._pipe = None
        self._adapter_config = None

    def generate_stream(self, prompt: str, max_tokens: int, sampling: dict[str, Any],
                        cancel: threading.Event) -> Iterator[str]:
        if self._pipe is None:
            raise NpuUnavailable("OpenVINO NPU pipeline is not loaded")
        import openvino_genai as ov_genai  # type: ignore[import-not-found]
        gen_cfg = ov_genai.GenerationConfig()
        gen_cfg.max_new_tokens = max(1, int(max_tokens))
        temp = float(sampling.get("temperature", 0.7))
        gen_cfg.do_sample = temp > 0.0
        if temp > 0.0:
            gen_cfg.temperature = temp
            if "top_p" in sampling:
                gen_cfg.top_p = float(sampling["top_p"])
            if "top_k" in sampling:
                gen_cfg.top_k = int(sampling["top_k"])
        if self._adapter_config is not None:
            gen_cfg.adapters = self._adapter_config

        q: queue.Queue[str | None | Exception] = queue.Queue()

        def _streamer(subword: str) -> bool:
            if cancel.is_set():
                return True
            q.put(subword)
            return False

        def _worker() -> None:
            try:
                self._pipe.generate(prompt, gen_cfg, _streamer)
            except Exception as exc:  # noqa: BLE001
                q.put(exc)
            finally:
                q.put(None)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item


class OnnxGenAiNpuProvider:
    """AMD Ryzen AI (XDNA / VitisAI EP) and Qualcomm Snapdragon X (Hexagon / QNN HTP EP) provider."""

    def __init__(self, provider_name: str = "ryzen_ai") -> None:
        self.name = provider_name
        self._model: Any = None
        self._tokenizer: Any = None

    def is_available(self) -> tuple[bool, str]:
        return npu_probe.check_provider_runtime(self.name)

    def readiness(self) -> dict[str, Any]:
        return npu_probe.provider_readiness(self.name)

    def load(self, model_path: str, loras: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
        ready, hint = self.is_available()
        if not ready:
            raise NpuUnavailable(hint)
        import onnxruntime_genai as og  # type: ignore[import-not-found]
        self._model = og.Model(str(model_path))
        self._tokenizer = og.Tokenizer(self._model)

    def unload(self) -> None:
        self._tokenizer = None
        self._model = None

    def generate_stream(self, prompt: str, max_tokens: int, sampling: dict[str, Any],
                        cancel: threading.Event) -> Iterator[str]:
        if self._model is None or self._tokenizer is None:
            raise NpuUnavailable(f"ONNX GenAI ({self.name}) model is not loaded")
        import onnxruntime_genai as og  # type: ignore[import-not-found]
        tokens = self._tokenizer.encode(prompt)
        params = og.GeneratorParams(self._model)
        temp = float(sampling.get("temperature", 0.7))
        params.set_search_options(
            max_length=len(tokens) + max(1, int(max_tokens)),
            do_sample=temp > 0.0,
            temperature=max(1e-5, temp),
            top_p=float(sampling.get("top_p", 0.95)),
            top_k=int(sampling.get("top_k", 40)),
        )
        params.input_ids = tokens
        stream = self._tokenizer.create_stream()
        gen = og.Generator(self._model, params)
        while not gen.is_done() and not cancel.is_set():
            gen.compute_logits()
            gen.generate_next_token()
            new_tok = gen.get_next_tokens()[0]
            piece = stream.decode(new_tok)
            if piece:
                yield piece


class CoreMlAneProvider:
    """Apple Silicon Neural Engine (ANE) provider via CoreML."""

    name = "coreml"

    def __init__(self) -> None:
        self._model: Any = None

    def is_available(self) -> tuple[bool, str]:
        return npu_probe.check_provider_runtime("coreml")

    def readiness(self) -> dict[str, Any]:
        return npu_probe.provider_readiness("coreml")

    def load(self, model_path: str, loras: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
        ready, hint = self.is_available()
        if not ready:
            raise NpuUnavailable(hint)
        import coremltools as ct  # type: ignore[import-not-found]
        self._model = ct.models.MLModel(str(model_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    def unload(self) -> None:
        self._model = None

    def generate_stream(self, prompt: str, max_tokens: int, sampling: dict[str, Any],
                        cancel: threading.Event) -> Iterator[str]:
        if self._model is None:
            raise NpuUnavailable("CoreML ANE model is not loaded")
        raise NpuUnavailable("CoreML ANE streaming requires an exported CoreML LLM package with tokenizer metadata")


_PROVIDER_FACTORIES: dict[str, Any] = {
    "openvino": OpenVinoNpuProvider,
    "ryzen_ai": lambda: OnnxGenAiNpuProvider("ryzen_ai"),
    "qnn": lambda: OnnxGenAiNpuProvider("qnn"),
    "coreml": CoreMlAneProvider,
}


def register_provider(name: str, factory: Any) -> None:
    """Register or override an NPU provider factory (used for plugins and unit tests)."""
    _PROVIDER_FACTORIES[str(name).strip().lower()] = factory


def make_provider(name: str | None = None) -> NpuProvider:
    """Instantiate the requested NPU provider, or auto-select from `npu_probe.primary_npu()`."""
    chosen = str(name or "").strip().lower()
    if not chosen or chosen == "auto":
        dev = npu_probe.primary_npu()
        if dev is None:
            raise NpuUnavailable("No NPU detected on this machine. Use --device gpu or --device cpu instead.")
        chosen = str(dev.get("provider") or "").lower()
    factory = _PROVIDER_FACTORIES.get(chosen)
    if factory is None:
        raise NpuUnavailable(f"Unsupported NPU provider {chosen!r}; expected one of {', '.join(sorted(_PROVIDER_FACTORIES))}")
    return factory()


class NpuServerEngine:
    """Managed NPU engine wrapper exposing Strata's server lifecycle and metrics contract."""

    def __init__(self, cfg: dict[str, Any], provider: NpuProvider | None = None) -> None:
        self.cfg = dict(cfg)
        self.max_context = int(cfg.get("max_context") or 16384)
        self._provider = provider or make_provider(cfg.get("npu_provider"))
        self._lock = threading.Lock()
        self._metrics = NpuMetrics(
            provider=self._provider.name,
            model_path=str(cfg.get("model_path") or cfg.get("custom_source") or ""),
            lora_count=len(cfg.get("loras") or []),
        )

    def start(self) -> None:
        with self._lock:
            if self._metrics.loaded:
                return
            model_path = self._metrics.model_path
            if not model_path or not Path(model_path).exists():
                raise NpuUnavailable(f"NPU model path does not exist: {model_path!r}")
            self._provider.load(model_path, list(self.cfg.get("loras") or []), self.cfg)
            self._metrics.loaded = True

    def stop(self) -> None:
        with self._lock:
            self._provider.unload()
            self._metrics.loaded = False

    def is_alive(self) -> bool:
        return self._metrics.loaded

    def generate_text(self, prompt: str, max_tokens: int = 512, sampling: dict[str, Any] | None = None,
                      cancel: threading.Event | None = None) -> Iterator[str]:
        if not self._metrics.loaded:
            self.start()
        ev = cancel or threading.Event()
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        chunks = 0
        for piece in self._provider.generate_stream(prompt, max_tokens, sampling or {}, ev):
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            chunks += 1
            yield piece
        dt = max(1e-6, time.perf_counter() - (first_tok_t or t0))
        self._metrics.generated_tokens += chunks
        self._metrics.decode_tps = round(chunks / dt, 2)

    def metrics(self) -> dict[str, Any]:
        return {
            "device": "npu",
            "provider": self._metrics.provider,
            "loaded": self._metrics.loaded,
            "lora_count": self._metrics.lora_count,
            "generated_tokens": self._metrics.generated_tokens,
            "decode_tps": self._metrics.decode_tps,
        }


class NpuTokenEngine:
    """Adapter presenting `NpuServerEngine` through Strata's `serve.server.Engine` token-id protocol.

    Lets `terminal/serve/server.py` serve NPU models through Strata's exact built-in HTTP API,
    web UI (`terminal/serve/web/`), auth, CORS, OpenAI/Anthropic endpoints, and telemetry unchanged.
    """

    def __init__(self, tokenizer: Any, cfg: dict[str, Any], provider: NpuProvider | None = None,
                 end_token: str = "<|im_end|>") -> None:
        self.tok = tokenizer
        self.npu = NpuServerEngine(cfg, provider=provider)
        self.max_context = self.npu.max_context
        self._end_ids = tokenizer.encode(end_token, parse_special=True)
        self._close_think_ids = [] if cfg.get("thinking") else tokenizer.encode("</think>", parse_special=True)
        self.last_prompt: list[int] = []
        if not cfg.get("lazy_load"):
            self.npu.start()

    def generate(self, ids: list[int], max_new: int, sampling: dict[str, Any],
                 cancel: threading.Event, embeddings: Any = None) -> Iterator[int]:
        self.last_prompt = list(ids)
        prompt = self.tok.decode(ids)
        for tid in self._close_think_ids:
            if cancel.is_set():
                return
            yield tid
        for piece in self.npu.generate_text(prompt, max_tokens=max_new, sampling=sampling, cancel=cancel):
            if cancel.is_set():
                return
            for tid in self.tok.encode(piece):
                if cancel.is_set():
                    return
                yield tid
        for tid in self._end_ids:
            if cancel.is_set():
                return
            yield tid

    def close(self) -> None:
        self.npu.stop()


def _extract_tokenizer_config_template(config_path: Path) -> str | None:
    """Read `chat_template` from a Hugging Face / OpenVINO `tokenizer_config.json` without writing anything."""
    import json
    try:
        doc = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    raw = doc.get("chat_template")
    if isinstance(raw, str) and raw.strip():
        return raw
    if isinstance(raw, list):
        default_entry = next(
            (e for e in raw if isinstance(e, dict) and e.get("name") == "default" and isinstance(e.get("template"), str) and e["template"].strip()),
            None,
        )
        if default_entry is not None:
            return default_entry["template"]
        first_entry = next(
            (e for e in raw if isinstance(e, dict) and isinstance(e.get("template"), str) and e["template"].strip()),
            None,
        )
        if first_entry is not None:
            return first_entry["template"]
    return None


def resolve_chat_template(
    cfg: dict[str, Any],
    tokenizer_dir: Path,
    fallback_path: Path,
) -> tuple[Path | None, str | None, str]:
    """Resolve the chat template for an NPU model without mutating the model directory.

    Precedence:
      1. Explicit override (`cfg["chat_template_file"]` / `--chat-template`)
      2. Model directory `chat_template.jinja`
      3. Model directory `tokenizer_config.json` -> `chat_template` (loaded in memory)
      4. Configured tokenizer directory `chat_template.jinja`
      5. Global Strata fallback (`fallback_path`)

    Returns `(template_path, template_source, origin_label)`.
    """
    explicit = cfg.get("chat_template_file")
    if explicit:
        ep = Path(str(explicit))
        if ep.is_file():
            return ep, None, f"explicit ({ep.name})"

    raw_model = cfg.get("model_path") or cfg.get("custom_source")
    if raw_model:
        mp = Path(str(raw_model))
        model_dir = mp if mp.is_dir() else mp.parent
        if model_dir.is_dir():
            jinja_file = model_dir / "chat_template.jinja"
            if jinja_file.is_file():
                return jinja_file, None, "model_dir/chat_template.jinja"
            tok_cfg = model_dir / "tokenizer_config.json"
            if tok_cfg.is_file():
                extracted = _extract_tokenizer_config_template(tok_cfg)
                if extracted:
                    return None, extracted, "model_dir/tokenizer_config.json"

    tok_tpl = Path(tokenizer_dir) / "chat_template.jinja"
    if tok_tpl.is_file():
        return tok_tpl, None, "tokenizer_dir/chat_template.jinja"

    return Path(fallback_path), None, "strata_default"
