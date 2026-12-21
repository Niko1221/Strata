"""Serve a local Inkling model with the selected native Strata engine."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from serve.server_parts.http_api import explicit_no_key
from strata_cli.launch.settings import DEFAULT_PORT
from strata_control.childenv import quiet_crash_env
from strata_control.engine_component import family_args
from strata_control.inkling_pq2 import inspect_model


def _gpu_config(gpu: str | None, roles: str | None) -> dict:
    """Pin the server's native child to the chosen physical cards, even if CUDA enumerates them differently."""
    if gpu is None and roles is None:
        return {}
    if gpu is not None and roles is not None:
        raise ValueError("Choose either --gpu or --gpu-roles.")
    from strata_control import doctor, gpu_roles

    indices = doctor.selected_gpu_indices(gpu)
    cards, problem = doctor.nvidia_cards()
    if not cards:
        if indices and len(indices) == 1:
            return {}  # Legacy native ordinal, including on machines without nvidia-smi.
        raise ValueError(f"Cannot identify the NVIDIA cards for this native launch: {problem}")
    by_index = {card["index"]: card["uuid"] for card in cards}
    if roles is not None:
        rows = [{**card, "vram_gb": (card["memory_mib"] or 0) / 1024} for card in cards]
        named = gpu_roles.roles_from_text(roles, rows)
        cfg = gpu_roles.mirror(named, rows)
        indices = gpu_roles.order(named, rows)
    else:
        cfg = {"gpu": indices[0] if len(indices) == 1 else indices, "gpu_order": "as_given"}
    if not 1 <= len(indices) <= 4 or not set(indices) <= by_index.keys():
        raise ValueError("Select one to four distinct NVIDIA cards present on this computer.")

    # The enclosing job may already reserve a card for a game. Never widen that mask.
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        visible = gpu_roles.env_visible(list(by_index), "nvidia")
        if visible is None:
            visible = []
            for token in inherited.split(","):
                token = token.strip()
                matches = [i for i, uuid in by_index.items() if token.startswith("GPU-") and uuid.startswith(token)]
                if len(matches) != 1:
                    break  # CUDA ignores ordinals after an invalid token, too
                visible.extend(matches)
        if not set(indices) <= set(visible):
            raise ValueError("The chosen physical cards are outside or cannot be resolved within CUDA_VISIBLE_DEVICES.")
    cfg["env"] = {"CUDA_VISIBLE_DEVICES": ",".join(by_index[i] for i in indices), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    return cfg


def launch(a) -> int:
    supported = {"command", "raw_argv", "inkling_engine", "family", "model_path", "context", "port", "kv", "vision",
                 "data_dir", "parallel", "api_key", "api_key_env", "no_api_key", "access", "gpu", "gpu_roles", "plan", "output",
                 "yes", "drafting"}
    unsupported = sorted(k for k, value in vars(a).items() if k not in supported and value)
    if unsupported:
        flags = ", ".join("--" + key.replace("_", "-") for key in unsupported)
        raise ValueError(f"The foreground native launch does not implement {flags}.")
    if a.access not in (None, "local") or a.family not in (None, "inkling-2-mini"):
        raise ValueError("Use --family inkling-2-mini and --access local with this native engine.")
    if not a.model_path:
        raise ValueError("Supply the Inkling .strata or PQ2_0 GGUF file with --model-path.")
    if a.drafting not in (None, "off"):
        raise ValueError("The foreground native launch has drafting off.")
    model = Path(a.model_path).expanduser().resolve()
    engine = Path(a.inkling_engine).expanduser().resolve()
    if not model.is_file() or not engine.is_file():
        raise ValueError("Select a model file and the native Strata binary.")
    selector = family_args(engine, "inkling2")
    if engine.stem.lower() != "strata-inkling" and not selector:
        raise ValueError("Select strata-inkling or a Strata engine with Inkling-2-Mini support.")
    manifest = None
    if model.suffix.lower() == ".strata":
        from tools.inkling_tokenizer import read_manifest
        try:
            manifest = read_manifest(model)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Could not read the Inkling .strata manifest: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("arch") != "inkling2_loop":
            raise ValueError("Select an Inkling-2-Mini text .strata file.")
        config = manifest.get("config")
        text_config = config.get("text_config") if isinstance(config, dict) else None
        maximum = text_config.get("model_max_length") if isinstance(text_config, dict) else None
        if type(maximum) is not int or maximum <= 0:
            raise ValueError("The Inkling .strata manifest is missing a valid model_max_length.")
    else:
        maximum = inspect_model(model)
    context, slots = a.context or 4096, a.parallel or 1
    if context > maximum:
        raise ValueError(f"The model supports at most {maximum:,} tokens per request.")
    kv = a.kv or "k8v4"
    if kv not in ("k8v4", "k8v8", "fp16", "fp8"):
        raise ValueError("Available Inkling KV formats are k8v4, k8v8, fp8 and fp16.")
    args = ["--native", str(model), "--max-context", str(context), "--parallel", str(slots),
            "--kv", kv, "--draft", "off"]
    placement = _gpu_config(a.gpu, getattr(a, "gpu_roles", None))
    if a.gpu is not None and not placement:
        args += ["--gpu", str(a.gpu).strip()]
    if a.vision and a.vision != "off":
        from strata_control.inkling_family import VISION_FILE
        vision = model.parent / VISION_FILE
        if not vision.is_file():
            raise ValueError(f"The native vision reader requires {VISION_FILE} beside the text model.")
        args += ["--vision", str(vision)]
    if a.api_key and a.api_key_env:
        raise ValueError("Choose one API key source.")
    key = os.environ.get(a.api_key_env) if a.api_key_env else a.api_key
    if a.api_key_env and not key:
        raise ValueError(f"The API key environment variable {a.api_key_env} is empty.")
    child_env = quiet_crash_env(os.environ.copy())
    if key or a.no_api_key:
        child_env.pop("STRATA_API_KEY", None)
    effective_key = key or child_env.get("STRATA_API_KEY")
    port = a.port or DEFAULT_PORT
    url = f"http://127.0.0.1:{port}/v1"
    if a.plan:
        from serve import inkling_kind
        card_args = inkling_kind.engine_args({"args": [], "drafting": "off", **placement}, announce=False)
        plan = dict(schema_version=1, ok=True, backend="strata-inkling", mode="foreground", url=url,
                    model=model.stem, context_per_slot=context, slots=slots,
                    authenticated=bool(effective_key and not explicit_no_key(effective_key)),
                    cuda_visible_devices=placement.get("env", {}).get("CUDA_VISIBLE_DEVICES", child_env.get("CUDA_VISIBLE_DEVICES")),
                    native_command=[str(engine), *selector, "--serve", *args, *card_args])
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if a.output == "json":
        raise ValueError("Use --plan --output json for a machine-readable plan. Serving streams native logs.")
    terminal = Path(__file__).resolve().parents[2]
    data_dir = Path(a.data_dir).expanduser() if a.data_dir else None
    if data_dir:
        data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="inkling-native-", dir=data_dir) as tmp:
        folder = Path(tmp).resolve()
        tokenizer_dir = folder / "tokenizer"
        if manifest is not None:
            from tools.inkling_tokenizer import convert_manifest
            try:
                convert_manifest(manifest, tokenizer_dir, tokenizer_json_path=model.with_name("tokenizer.json"))
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"Could not prepare the Inkling tokenizer: {exc}") from exc
        else:
            from tools.strata_tokenizer import extract
            extract(model, folder)
        cfg = dict(exe=str(engine), args=args, cwd=str(engine.parent), tokenizer=str(tokenizer_dir),
                   model_name=model.stem, arch="inkling2_loop", backend="nvidia", log=str(folder / "engine.log"),
                   lib_dirs=[str(engine.parent)], port=port, parallel=slots, drafting="off", api_key=key or "none", **placement)
        from strata_cli.launch.runner import write_private
        configuration = folder / "run.json"
        write_private(configuration, cfg)
        print(f"Serving {model.stem} at {url} with {engine.name}. Press Ctrl+C to stop.", flush=True)
        command = [sys.executable, str(terminal / "strata.py"), "serve", "--config", str(configuration),
                   "--host", "127.0.0.1", "--port", str(port)]
        try:
            with subprocess.Popen(command, env=child_env) as child:
                try:
                    if os.name == "nt":
                        from serve import winjob
                        winjob.contain(child)
                    return child.wait()
                finally:
                    if child.poll() is None:
                        child.terminate()
        except OSError as exc:
            raise ValueError(f"Could not start the native server: {exc}") from exc
