#!/usr/bin/env python
"""Fork START-HERE: serve the local Abiray (Qwen4 q4_lite) / KAT (qwen35moe) builds on the fork engines.

The upstream setup.py installs the upstream engines from the signed feed; this fork keeps its own engines and
packs on disk. This script is the fork's front door: it checks the local engine binaries and model files, writes
the serve.server config and starts the model.

    START-HERE.bat                -> this script (falls through to setup.py only when nothing local is installed)
    START-HERE.bat --list         -> what is installed and where
    START-HERE.bat --check        -> verify files, no server
    START-HERE.bat --model kat    -> start KAT instead of the default
    START-HERE.bat --port 8090
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CUDA = r"F:/CUDA/cuda-13.3/bin"
IMAGE_EXE = HERE.parent / "engine-image" / "strata-image.exe"
sys.path.insert(0, str(HERE / "tools" / "image"))
import sakura  # noqa: E402  (the fork's image profile: Sakura Qwen-Image-2.1-Turbo Uncensored)
STRATA_EXE = os.environ.get("STRATA_FORK_STRATA_EXE", r"G:/tmp/build-sync7db/strata.exe")
Q36_EXE = os.environ.get("STRATA_FORK_Q36_EXE", r"G:/tmp/build-sync7db/strata-q36.exe")
QWEN4_TOKENIZER = r"D:/Strata/packs/qwen4-abiray-iq4/tokenizer"
Q36_TOKENIZER = r"D:/Strata/packs/qwen36-iq4xs/tokenizer"

MODELS = {
    "abiray": {
        "title": "Abiray Qwen4-35B-A3B IQ4_XS (q4_lite)",
        "engine": "qwen4",
        "exe": STRATA_EXE,
        "files": [r"D:/Strata/packs/qwen4-abiray-iq4",
                  r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
                  r"D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf",
                  QWEN4_TOKENIZER],
        "tokenizer": QWEN4_TOKENIZER,
        "arch": "qwen4exp_q4_lite",
    },
    "kat": {
        "title": "KAT-Coder Qwen3.6-35B-A3B IQ4_XS (qwen35moe)",
        "engine": "q36",
        "exe": Q36_EXE,
        "files": [r"D:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
                  Q36_TOKENIZER],
        "tokenizer": Q36_TOKENIZER,
        "arch": "qwen35moe",
    },
}


def present(path: str) -> bool:
    return pathlib.Path(path).exists()


def ensure_deps() -> bool:
    """The venv START-HERE made has no serve packages until setup.py runs; the fork front door installs the pinned
    runtime set itself (requirements.txt) the first time."""
    try:
        import jinja2  # noqa: F401
        return True
    except Exception:
        pass
    req = HERE / "requirements.txt"
    if not req.exists():
        print(f"  {req} not found")
        return False
    print("  installing the serve runtime packages (first start) ...")
    rc = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])
    if rc != 0:
        print("  pip install failed; run: python -m pip install -r terminal/requirements.txt")
        return False
    return True


def auto_context() -> int:
    """The window this machine can actually hold (the model's metadata allows 1M).
    Rule measured on this rig: 8 GiB VRAM + 32 GiB RAM carries 204800 tokens at kv q4_0 (the 200k acceptances);
    smaller cards or less RAM get 32768 at fp16."""
    vram = 0
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                      text=True, timeout=10)
        vram = max(int(x) for x in out.split() if x.strip().isdigit())
    except Exception:
        pass
    ram_gib = 0
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram_gib = m.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    if vram >= 7500 and ram_gib >= 28:
        return 204800
    return 32768


def tokenizer_stop_ok(tok_dir: str) -> bool:
    """A stripped vocab writes <|im_end|> as six ordinary tokens, so no EOS is ever seen; the pack's has it whole."""
    try:
        vocab = json.loads((pathlib.Path(tok_dir) / "vocab.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return "<|im_end|>" in vocab


def check(model: str) -> tuple[bool, list[str]]:
    m = MODELS[model]
    missing = [p for p in m["files"] if not present(p)]
    if not present(m["exe"]):
        missing.append(m["exe"])
    if present(m["tokenizer"]) and not tokenizer_stop_ok(m["tokenizer"]):
        missing.append(m["tokenizer"] + " (vocab без <|im_end|>)")
    return (not missing), missing


def show_list() -> int:
    ok_any = False
    for name, m in MODELS.items():
        ok, missing = check(name)
        ok_any = ok_any or ok
        state = "ready" if ok else "MISSING " + ", ".join(missing)
        print(f"  {name:7s} {m['title']}\n          {state}")
        print(f"          engine: {m['exe']}")
    iok, imiss = images_ready(a.images_profile)
    print(f"  images  {sakura.MODEL_NAME} ({'ready' if iok else 'off: ' + ', '.join(imiss)})")
    if not ok_any:
        print("\n  nothing local is ready: the normal setup (setup.py) would download the upstream engine and a model")
        return 3
    return 0


def images_ready(profile: str = "quality") -> tuple[bool, list[str]]:
    missing = [] if IMAGE_EXE.exists() else [str(IMAGE_EXE)]
    dit, te = sakura.PROFILES[profile][0], sakura.PROFILES[profile][5]
    for name in (dit, te, "vae"):
        p = sakura.path(sakura.MODELS_DIR, name)
        if not p.exists() or p.stat().st_size != sakura.FILES[name][1]:
            missing.append(str(p))
    return (not missing), missing


def warm_images(profile: str) -> None:
    """IMG-WARM: page the image profile's weights in, in the background, so the first request is warm."""
    if not IMAGE_EXE.is_file():
        return
    try:
        sec = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=profile)
        cmd = [str(IMAGE_EXE), "--warm", "--te", sec["te"], "--dit", sec["dit"], "--vae", sec["vae"]]
        env = {**os.environ, "PATH": CUDA + os.pathsep + os.environ.get("PATH", "")}
        subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    except Exception:
        pass


def serve_cfg(model: str, ctx: int, port: int, ssd: bool = False, images: bool = False,
              images_profile: str = "quality", draft_mode: str = "auto"):
    m = MODELS[model]
    if m["engine"] == "qwen4":
        q4_pack = pathlib.Path(r"D:/Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack")
        draft_on = draft_mode == "dflash2"      # measured 2026-12-12: DFlash2 is not faster on 8 GiB; opt-in only
        args = ["--pack", r"D:/Strata/packs/qwen4-abiray-iq4",
                "--native", r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
                "--native-dense-gguf", r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
                "--ple-gguf", r"D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf",
                "--expert-profile", r"C:/Projects/Strata-3060Ti/tmp/qwen4-profile.bin", "--expert-cache", "auto", "--prefill", "4096",
                "--ple-io", "direct", "--max-context", str(ctx),
                "--kv", "fp16" if ctx <= 32768 else "q4_0"]
        if ctx > 32768:
            args += ["--vram-reserve-mib", "512"]
        if ssd:
            args += ["--ssd-experts"]   # colibri-style cold tier, already in generate.cpp (GPU+SSD / CPU+SSD mode)
        if draft_on:
            args += ["--draft-model", str(q4_pack)]          # DFlash2 for Qwen4: serve/drafting.apply adds --draft dflash2, --spec 6, --draft-conf
        else:
            args += ["--spec", "2"]                          # the MTP sidecar
        tokenizer = QWEN4_TOKENIZER
    else:
        args = ["--native", r"D:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
                "--max-context", str(ctx), "--chunk", "128", "--batch", "1", "--prefill", "2048",
                "--mtp", "0", "--draft-vocab", "8192", "--kv-type", "q4_0",
                "--vram-reserve-mib", "512", "--att-mb", "256"]
        if ctx > 32768:
            args += ["--no-graph"]
        tokenizer = Q36_TOKENIZER
    cfg = {"exe": m["exe"], "cwd": str(pathlib.Path(m["exe"]).parent), "args": args,
           "tokenizer": tokenizer, "model_name": model, "arch": m["arch"],
           "lib_dirs": [str(pathlib.Path(m["exe"]).parent), CUDA],
           "log": str(pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{model}-{port}.log"),
           "port": port, "lazy_load": False, "min_free_vram_mib": 0}
    if m["engine"] == "qwen4" and draft_on:
        cfg["drafting"] = "dflash2"                     # drafting.apply: --draft dflash2, the pack, --spec 6, --draft-conf
    if images:
        # the image job shares the GPU through gpu_policy (auto -> unload the text engine on an 8 GiB card);
        # "profiles" lets one request pick another model/steps (viggle4 / quality / chatr_bf16) from the UI
        img = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=images_profile)
        img["profiles"] = {name: sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=name)
                           for name in sakura.PROFILES}
        cfg["images"] = img
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="abiray")
    ap.add_argument("--context", type=int, default=0, help="0 = the window this machine holds (auto_context)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ssd", action="store_true", help="experts stream from the SSD (--ssd-experts) instead of staying in RAM")
    ap.add_argument("--draft", choices=["auto", "mtp", "dflash2"], default="auto",
                    help="qwen4 drafter: auto = DFlash2 when its Qwen4 pack is in D:/Strata/dflash2, else MTP")
    ap.add_argument("--images-profile", choices=sorted(sakura.PROFILES), default="quality",
                    help="image profile: quality (Sakura Q8+TE8, 8 steps), viggle4/viggle4_q8 (Viggle Q8+TE8, 4 steps) or chatr_bf16 (BF16+TE8); viggle4_q5 is an optional low-quant probe")
    ap.add_argument("--images", choices=["auto", "on", "off"], default="auto",
                    help="image generation through strata-image (auto: on when the program and the model files are there)")
    a = ap.parse_args()
    if a.context <= 0:
        a.context = auto_context()
        print(f"  context: {a.context} (auto for this machine)")
    if a.list:
        return show_list()
    ok, missing = check(a.model)
    if not ok:
        print(f"  fork model {a.model}: missing {', '.join(missing)}")
        print("  falling back to the normal setup")
        return 3
    iok, imiss = images_ready(a.images_profile)
    if a.check:
        print(f"  {a.model}: ready ({MODELS[a.model]['exe']})")
        print(f"  images: {'ready' if iok else 'off (' + ', '.join(imiss) + ')'}")
        return 0
    images_on = iok if a.images == "auto" else a.images == "on"
    if a.images == "on" and not iok:
        print(f"  image generation: missing {', '.join(imiss)}")
        return 1
    if not ensure_deps():
        return 1
    cfg = serve_cfg(a.model, a.context, a.port, ssd=a.ssd, images=images_on,
                    images_profile=a.images_profile, draft_mode=a.draft)
    cfgp = pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{a.model}-{a.port}.json"
    cfgp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    env = {**os.environ, "PATH": CUDA + os.pathsep + os.environ.get("PATH", "")}
    if images_on:
        warm_images(a.images_profile)                  # the first picture then reads no weights from the SSD
    if a.model == "abiray":
        q4_pack = pathlib.Path(r"D:/Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack")
        draft_on = a.draft == "dflash2"
        pack_note = " (DFlash2 pack present; --draft dflash2 to try)" if q4_pack.is_file() and a.draft == "auto" else ""
        print(f"  qwen4 drafter: {'DFlash2 (--draft dflash2)' if draft_on else 'MTP (--spec 2)'}{pack_note}")
    print(f"  starting {MODELS[a.model]['title']}")
    print(f"  OpenAI base URL: http://127.0.0.1:{a.port}/v1")
    return subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata",
                            "--config", str(cfgp), "--port", str(a.port)], cwd=str(HERE), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
