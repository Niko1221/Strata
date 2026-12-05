"""Start Strata's server for Qwen4-35B-A3B (.strata) inside the gfx1103 container, from environment variables.

Settings (all optional; the paths are inside the container, the model folder mounted at /models):
  MODEL        the build: Qwen4-35B-A3B-Compact / -Balanced / -Ultra.strata (default /models/Qwen4-35B-A3B-Compact.strata)
  PLE          the PLE table .gguf (default: Qwen4-35B-A3B-PLE-Q4.gguf, else -PLE-Q8_0.gguf, beside the model)
  MTP          auto (default: Qwen4-35B-A3B-MTP.strata beside the model) | off | a path
  SPEC         drafts per round with MTP (default 1: measured best on the 780M)
  CONTEXT      tokens: 32k ... 512k or a number (default 256k)
  KV           int8 (default) | fp16 | fp8 | k8v4 | q4_0
  EFFORT       thinking level when a request names none: off | low | high (default, the model's) | xhigh
  MODEL_NAME   the name clients see in /v1/models (start.py default qwen4-35b-a3b-<build>; the compose file sets Qwen4-35B-A3B)
  API_KEY      the key clients must send; empty = no key
  TOKENIZER    a converted tokenizer folder; empty = made once in /data/tokenizer from the model folder's tokenizer/ (the 4 Hugging Face files)
  ENGINE_ARGS  extra strata-q4-lite flags, space separated
  SERVER_ARGS  extra serve/server.py flags, space separated
Any STRATA_* variable reaches the server and the engine as it is (the image sets the 780M switches; see the Dockerfile).
"""
import json
import os
import re
import shlex
import sys
from pathlib import Path

TERMINAL = Path("/opt/strata/terminal")
EXE = "/opt/strata/bin/strata-q4-lite"
DATA = Path("/data")


def die(msg: str) -> None:
    print(f"[X] {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def tokens(text: str) -> int:
    m = re.fullmatch(r"(\d+)\s*([kK]?)", text)
    if not m:
        die(f"CONTEXT={text!r}: use a number of tokens or 32k / 64k / 128k / 256k / 512k")
    return int(m.group(1)) * (1024 if m.group(2) else 1)


model = Path(env("MODEL", "/models/Qwen4-35B-A3B-Compact.strata"))
if not model.is_file():
    die(f"MODEL={model}: no such file inside the container (is the model folder mounted at /models?)")
build = next((b for b in ("Compact", "Balanced", "Ultra") if model.name == f"Qwen4-35B-A3B-{b}.strata"), None)
if build is None:
    die(f"MODEL={model}: expected Qwen4-35B-A3B-Compact / -Balanced / -Ultra.strata")
folder = model.parent

ple = env("PLE")
if not ple:
    ple = next((str(p) for p in (folder / "Qwen4-35B-A3B-PLE-Q4.gguf", folder / "Qwen4-35B-A3B-PLE-Q8_0.gguf") if p.is_file()), "")
if not ple or not Path(ple).is_file():
    die(f"PLE={ple or '(auto)'}: the PLE table is missing (Qwen4-35B-A3B-PLE-Q4.gguf beside the model)")

mtp = env("MTP", "auto")
if mtp.lower() == "auto":
    p = folder / "Qwen4-35B-A3B-MTP.strata"
    mtp = str(p) if p.is_file() else ""
elif mtp.lower() == "off":
    mtp = ""
elif not Path(mtp).is_file():
    die(f"MTP={mtp}: no such file")

ctx = tokens(env("CONTEXT", "256k"))
kv = env("KV", "int8")
effort = env("EFFORT", "high").lower()
if effort not in ("off", "low", "high", "xhigh"):
    die(f"EFFORT={effort!r}: off | low | high | xhigh")
name = env("MODEL_NAME", f"qwen4-35b-a3b-{build.lower()}")

# the tokenizer: converted once into /data from the model folder's Hugging Face files
tok = env("TOKENIZER")
if not tok:
    out = DATA / "tokenizer" / "qwen4"
    if not (out / "vocab.json").is_file():
        raw = folder / "tokenizer"
        need = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
        if not all((raw / n).is_file() for n in need):
            die(f"no tokenizer: put the model repo's tokenizer/ folder ({', '.join(need)}) at {raw}, or set TOKENIZER")
        sys.path.insert(0, str(TERMINAL / "tools"))
        sys.path.insert(0, str(TERMINAL))
        import shutil
        import strata_tokenizer
        hf = DATA / "tokenizer" / "qwen4-hf"
        hf.mkdir(parents=True, exist_ok=True)
        for n in need:
            shutil.copyfile(raw / n, hf / n)
        from strata_control import qwen4_family
        strata_tokenizer.extract_hf(hf, out.parent / "qwen4-conv", pre=qwen4_family.TOKENIZER_PRE)
        (out.parent / "qwen4-conv" / "tokenizer").rename(out)
        print(f"[strata] tokenizer converted into {out}", flush=True)
    tok = str(out)

args = ["--model", str(model), "--ple-gguf", ple, "--max-ctx", str(ctx), "--kv", kv]
if mtp:
    args += ["--mtp", mtp, "--spec", env("SPEC", "1")]
args += shlex.split(env("ENGINE_ARGS"))
(DATA / "logs").mkdir(parents=True, exist_ok=True)
(DATA / "config").mkdir(parents=True, exist_ok=True)
cfg = {"exe": EXE, "args": args, "cwd": str(TERMINAL), "tokenizer": tok, "model_name": name, "arch": "qwen4exp_q4_lite",
       "log": str(DATA / "logs" / f"engine-{name}.log"), "port": 8080, "drafting": "off", "effort": effort,
       "thinking": "off" if effort == "off" else "on", "backend": "hip"}
cfg_path = DATA / "config" / "strata-qwen4.json"
cfg_path.write_text(json.dumps(cfg, indent=1))
print(f"[strata] {name}: {model.name} + {Path(ple).name}" + (f" + {Path(mtp).name} (spec {env('SPEC', '1')})" if mtp else " (no MTP)")
      + f", context {ctx}, KV {kv}, effort {effort}", flush=True)

cmd = ["/opt/venv/bin/python", str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path), "--host", "0.0.0.0", "--port", "8080"]
if env("API_KEY"):
    os.environ["STRATA_API_KEY"] = env("API_KEY")
cmd += shlex.split(env("SERVER_ARGS"))
os.chdir(TERMINAL)
os.execv(cmd[0], cmd)
