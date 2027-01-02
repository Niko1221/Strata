"""Start Strata's server for a Qwen4-35B-A3B GGUF build (ISTA-DASLab GSQ-RCO or Unsloth UD) on the main `strata` engine inside the gfx1103 container.

The run config is the one setup writes for the build (strata_control.qwen4_family.gguf_engine_args, unified memory), plus two memory settings for a
Radeon 780M with 64 GB of shared RAM, measured there (Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, 32K context):
  --mmap-experts      the experts are mapped from the trunk file instead of copied into a second, locked RAM arena (the GPU's expert cache
                      already holds all of them in GTT, which is the same RAM): about 11 GiB less memory in use, the same speed.
  --ple-io direct     the n-gram (PLE) table, 20.3 GiB for the Q8_0 table, is read from the SSD instead of locked in RAM; the residency policy
                      locked it and left 1.5 GB of RAM free.  Direct reads were as fast here (prompt 373 / 417 tok/s against 333 / 397).

Settings (environment; paths are inside the container, the model folder mounted at /models):
  MODEL_DIR     the folder with the build's files (default /models)
  BUILD         GSQ-RCO-IQ3_XXS (default) | GSQ-RCO-IQ2_S | GSQ-RCO-IQ3_S | UD-...: the published build the files are
  CONTEXT       tokens: 32k ... 256k or a number (default 256k)
  KV            int8 (default) | fp16
  EFFORT        off | low | high (default) | xhigh
  MTP           on (default: the draft layer runtime mtp-rt-blk40 beside the files) | off
  PLE_IO        direct (default) | mmap | ram | auto (the engine's residency policy)
  MMAP_EXPERTS  1 (default) | 0
  VISION        gpu (default) | cpu | off: the picture reader (mmproj-BF16.gguf in MODEL_DIR or MODEL_DIR/vision; off when the file is missing)
  VISION_MAX_TOKENS  the most tokens one picture becomes (default 1024)
  MODEL_NAME    another name clients can use (an alias; default Qwen4-35B-A3B); the model's own name is setup's, qwen4-35b-a3b-<build>
  API_KEY       the key clients must send; empty = no key
  ENGINE_ARGS / SERVER_ARGS   extra flags, space separated
The folder must already hold the prepared files (setup's step 6; the commands are printed when one is missing).
"""
import json
import os
import shlex
import sys
from pathlib import Path

TERMINAL = Path("/opt/strata/terminal")
sys.path.insert(0, str(TERMINAL))
from strata_control import qwen4_family as fam  # noqa: E402

EXE = "/opt/strata/bin/strata"
DATA = Path("/data")
M = Path(os.environ.get("MODEL_DIR") or "/models")


def die(msg: str) -> None:
    print(f"[X] {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def tokens(text: str) -> int:
    t = text.lower().rstrip("k")
    if not t.isdigit():
        die(f"CONTEXT={text!r}: use a number of tokens or 32k / 64k / 128k / 256k")
    return int(t) * (1024 if text.lower().endswith("k") else 1)


build = env("BUILD", "GSQ-RCO-IQ3_XXS")
if build not in fam.GGUF_QUANTS:
    die(f"BUILD={build}: one of {', '.join(fam.GGUF_BUILDS)}")
files = fam.gguf_files(build)
shard1, shard2 = M / files["shard1"][0], M / files["shard2"][0]
trunk, pack = M / fam.gguf_trunk_view(build), M / fam.gguf_pack_name(build)
profile, mtp_rt = M / fam.GGUF_PROFILE_FILE, M / fam.gguf_mtp_rt_name(build)
missing = [p for p in (shard2, trunk, pack / "tokenizer" / "vocab.json", profile) if not p.exists()]
if missing:
    die("not prepared: " + ", ".join(str(p) for p in missing) + "\n  prepare once with the tools in terminal/tools (setup's step 6):\n"
        f"  python tools/qwen4_split_gguf.py --gguf {shard1} --out {trunk}\n  python tools/iq_pack.py --gguf {trunk} --out {pack} --compat-bf16\n"
        f"  python -c \"from strata_control import qwen4_family as f; from pathlib import Path; f.write_uniform_profile(Path('{profile}'))\"\n"
        f"  python tools/qwen4_mtp_rt.py --gguf {shard1} --out {mtp_rt} --experts native && cp data/draft_vocab.bin {mtp_rt}/")

ctx = tokens(env("CONTEXT", "256k"))
kv = env("KV", "int8")
effort = env("EFFORT", "high").lower()
if effort not in ("off", "low", "high", "xhigh"):
    die(f"EFFORT={effort!r}: off | low | high | xhigh")
ram_gb = int(next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal")) / 2**20)
vision = env("VISION", "gpu").lower()
if vision not in ("gpu", "cpu", "off"):
    die(f"VISION={vision!r}: gpu | cpu | off")
mmproj = next((p for p in (M / fam.GGUF_FILES["mmproj"][0], M / "vision" / fam.GGUF_FILES["mmproj"][0]) if p.is_file()), None)
if vision != "off" and mmproj is None:
    print(f"[strata] no {fam.GGUF_FILES['mmproj'][0]} in {M} or {M / 'vision'}: pictures off", flush=True)
    vision = "off"
args = fam.gguf_engine_args(str(trunk), str(shard2), pack=str(pack), profile=str(profile), vision=vision != "off", ctx=ctx, kv=kv, vram_gb=None, ram_gb=ram_gb, unified=True, backend="hip")
ple_io = env("PLE_IO", "direct").lower()
if ple_io not in ("direct", "mmap", "ram", "auto"):
    die(f"PLE_IO={ple_io!r}: direct | mmap | ram | auto")
if ple_io != "auto":
    args += ["--ple-io", ple_io]
if env("MMAP_EXPERTS", "1") != "0":
    args += ["--mmap-experts"]
args += shlex.split(env("ENGINE_ARGS"))
name = env("MODEL_NAME", "Qwen4-35B-A3B")
(DATA / "logs").mkdir(parents=True, exist_ok=True)
(DATA / "config").mkdir(parents=True, exist_ok=True)
# model_name stays the build's own (the server reads the build from it: another name makes it start the .strata engine's flag list); MODEL_NAME is an alias
cfg = {"exe": EXE, "args": args, "cwd": str(TERMINAL), "tokenizer": str(pack / "tokenizer"), "model_name": fam.model_key(build), "aliases": [name], "arch": fam.ARCH,
       "log": str(DATA / "logs" / "engine.log"), "port": 8080, "drafting": "off", "backend": "hip", **fam.effort_keys(effort)}
run_env = fam.gguf_run_env(build)
if run_env:
    cfg["env"] = run_env
if vision != "off":
    cfg["vision"] = {"exe": "/opt/strata/bin/strata-vision-hip" if vision == "gpu" else "/opt/strata/bin/strata-vision", "mmproj": str(mmproj), "model": str(trunk),
                     "gpu": vision == "gpu", "max_tokens": int(env("VISION_MAX_TOKENS", "1024"))}
if env("MTP", "on").lower() != "off":
    if (mtp_rt / "dense.bin").is_file():
        cfg[fam.MTP_CONFIG_KEY] = str(mtp_rt)
    else:
        print(f"[strata] no draft layer runtime at {mtp_rt}: MTP off", flush=True)
cfg_path = DATA / "config" / "strata-qwen4-gguf.json"
cfg_path.write_text(json.dumps(cfg, indent=1))
print(f"[strata] {name}: {build}, context {ctx}, KV {kv}, effort {effort}, n-gram table {ple_io}, experts "
      + ("mapped" if "--mmap-experts" in args else "in a RAM arena") + (", MTP " + mtp_rt.name if fam.MTP_CONFIG_KEY in cfg else ", no MTP") + f", pictures {vision}", flush=True)

cmd = ["/opt/venv/bin/python", str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path), "--host", "0.0.0.0", "--port", "8080"]
if env("API_KEY"):
    os.environ["STRATA_API_KEY"] = env("API_KEY")
cmd += shlex.split(env("SERVER_ARGS"))
os.chdir(TERMINAL)
os.execv(cmd[0], cmd)
