"""tools/image/sakura.py - Sakura Qwen-Image-2.1-Turbo Uncensored for Strata's own image runner (strata-image).

The ChatR-style build from webmp3: the official Turbo DiT (8 steps, CFG 1, euler, Turbo sigmas) quantized with
sd.cpp's recipes, an abliterated Qwen3-VL-8B text encoder and the official VAE.  serve/images.py runs it through
engine-image/strata-image (runner "strata"): the DiT's block weights stream through the GPU from RAM/SSD
(terminal/serve/images.py, engine/src/image/dit/qi21_dit_stream.cu).

  quant    Q8_0 7.07 GiB (the host's file), Q5_K_M 4.60 GiB (a resident-mode control)
  encoder  4bit 4.68 GiB for an 8 GiB card (8bit 8.11 GiB: the encoder streams its layers, but 4bit leaves room)
  vae      qwen_image_2.1_vae_bf16.safetensors (the official file, sha256 bb21f747...)
  license  Qwen Research License (non-commercial)

Paths: the host downloads them into D:/Strata/models/webmp3/ (setup does not fetch these; the SHA-256s are the
Uncensored repository's SHA256SUMS).
"""
from __future__ import annotations

from pathlib import Path

MODEL_NAME = "sakura-qwen-image-2.1-turbo-uncensored"
MODELS_DIR = r"D:/Strata/models/webmp3"
REPO = "webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF"

# name -> (file, bytes, sha256)
FILES = {
    "Q8_0": ("Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf", 7_591_580_704,
             "58983d624bdcb0eed18bd76951f686ed5a9220ad49f4fa1c3d775bced521b845"),
    "Q5_K_M": ("Sakura-Image-2.1-Turbo-Q5_K_M-4.60GiB.gguf", 4_936_094_752,
               "0631b8cceca19f0ba0609745548e2400ebee02d62dbfcd47f936ad451ee6a9e7"),
    "TE4": ("Sakura-TextEncoder-Qwen3VL-8B-Uncensored-4bit-4.68GiB.gguf", 5_027_784_896,
            "d18db8e88ba0d109c937abb878c15c592965867fd0ab5fa43bc206091b699151"),
    "TE8": ("Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit-8.11GiB.gguf", 8_709_519_552,
            "1522b6e7dcea858c459756d00c4582b7f1e07d3af2e5fbc8d3cea1e7d6b676f2"),
    # the Wan-layout VAE our wan_vae reads (Unsloth's copy; the Comfy-Org file is diffusers-named)
    "vae": ("unsloth_vae/qwen_image_2.1_vae_bf16.safetensors", 675_508_656,
            "71879ffd5321e6d10c3c87513e2b474b1252efa7f3dec2969214a9bf06a6dd5c"),
    # Viggle/Qwen-Image-2.1-viggle-turbo, 4-step DMD (Abiray GGUFs): 4 passes instead of 8; Q4 was a test probe
    "VIGGLE4_Q5": ("viggle4/qwen_image_2.1_turbo_Q5_K_M.gguf", 5_007_399_712,
                  "92521fe8d6e25cd8e23dae57f077cac29d07d23ee128c50e79d9b1e60343888a"),
    "VIGGLE4_Q8": ("viggle4/qwen_image_2.1_turbo_Q8_0.gguf", 7_591_582_496,
                  "1261d1bf9bc52e1c3f6c9b4bf6f673f4cb43fdefc1259d2b6c2b51394c593572"),
    # ChatR Qwen-Image-2.1 Uncensored, base at step 90000: 14.23 GB BF16, 35 steps, CFG 5.0
    "CHATR_BF16": ("chatr/qwen-image-2.1-step90000-BF16.gguf", 14_230_297_376,
                   "027501fd6abb571a2415e9728c128e96acdf3271222ea4fbf69f9efad4f136d3"),
}

# profile -> (DiT file key, dit-mode, max_side, steps, sigmas, encoder)
PROFILES = {
    # the Q8+/BF16 defaults; lower quants stay supported below but are not shipped (quality loss)
    "quality": ("Q8_0", "streamed", 2048, 8, None, "TE8"),        # Sakura Turbo 8-step, 8-bit TE
    "viggle4": ("VIGGLE4_Q8", "streamed", 2048, 4, "dynamic", "TE8"),   # alias of viggle4_q8
    "viggle4_q5": ("VIGGLE4_Q5", "resident", 1152, 4, "dynamic", "TE4"),   # optional low-quant probe
    "viggle4_q8": ("VIGGLE4_Q8", "streamed", 2048, 4, "dynamic", "TE8"),   # 4-step DMD, near-lossless
    "chatr_bf16": ("CHATR_BF16", "streamed", 1152, 35, "dynamic", "TE8"),  # ChatR base BF16, CFG 5.0
}


def path(models_dir: str | Path, name: str) -> Path:
    return Path(models_dir) / FILES[name][0]


def section(models_dir: str | Path = MODELS_DIR, exe: str | Path = "", profile: str = "quality",
            te: str | None = None, backend: str = "cuda") -> dict:
    """The run config's "images" section for serve/images.py's strata runner."""
    dit_key, dit_mode, max_side, steps, sigmas, prof_te = PROFILES[profile]
    te = te or prof_te
    cfg_scale = 5.0 if profile == "chatr_bf16" else 1.0
    cfg = {"runner": "strata", "model_name": MODEL_NAME + ("-viggle4" if profile == "viggle4" else ""),
           "exe": str(exe), "backend": backend, "profile": profile, "quant": dit_key,
           "dit": str(path(models_dir, dit_key)), "te": str(path(models_dir, te)),
           "vae": str(path(models_dir, "vae")),
           "plan": "te-released", "te_mode": "streamed", "dit_mode": dit_mode, "steps": steps,
           "cfg_scale": cfg_scale, "negative": " " if cfg_scale != 1.0 else "",
           "gpu_policy": "auto", "reload": "lazy", "max_n": 1, "max_side": max_side, "timeout_s": 3600,
           "keep_files": 64}
    if sigmas:
        cfg["sigmas"] = sigmas
    if exe:                                  # DLL search path for a server started without START-HERE's PATH
        dirs = [str(Path(exe).resolve().parent)]
        cuda = Path(r"F:/CUDA/cuda-13.3/bin")
        if cuda.is_dir():
            dirs.append(str(cuda))
        cfg["lib_dirs"] = dirs
    return cfg
