"""Prepare one GGUF build for the engine with the CONTROL'S OWN SETUP CODE of the branch (the trunk view, the pack, the draft-layer runtime, the uniform profile, the tokenizer), as `strata setup` does.

usage: prep_gguf.py <repo> <cache> <ud|gsq|df2>
  ud   UD-Q4_K_XL        (draft layer by the BF16 route: tools/mtp_fetch.py -> mtp_pack.py -> mtp_rt.py, "mtp-rt")
  gsq  GSQ-RCO-IQ3_S     (draft layer in the file: tools/qwen4_mtp_rt.py, "mtp-rt-blk40")
  df2  the Qwen4 DFlash2 pack (tools/dflash2_pack.py --q4_0 from the pinned safetensors, size and SHA-256 checked against drafting.QWEN4_PACK_*)
Run with the venv python; HOME and the Strata home point into the cache so nothing is written to the runner user's own folders.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    repo, cache, which = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
    data = cache / os.environ.get("STRATA_DATA_NAME", "data")
    home = cache / "home"
    home.mkdir(parents=True, exist_ok=True)
    for k in ("STRATA_HOME", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        os.environ[k] = str(home)
    os.environ["STRATA_DATA_DIR"] = str(data)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.path.insert(0, str(repo / "terminal"))
    sys.path.insert(1, str(repo / "terminal" / "tools"))
    from strata_control import qwen4_family as F, drafting

    if which == "df2":
        src = cache / "dl" / "df2"
        out = data / drafting.FOLDER / drafting.QWEN4_PACK_NAME
        out.parent.mkdir(parents=True, exist_ok=True)
        if not (out.is_file() and out.stat().st_size == drafting.QWEN4_PACK_BYTES):
            subprocess.check_call([sys.executable, str(repo / "terminal" / "tools" / "dflash2_pack.py"), str(src / "model.safetensors"), str(src / "config.json"), str(out), "--q4_0"])
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        ok = out.stat().st_size == drafting.QWEN4_PACK_BYTES and h == drafting.QWEN4_PACK_SHA256
        print(f"DF2_PACK {out} size={out.stat().st_size} sha256={h} pinned_ok={ok}")
        return 0 if ok else 1

    import setup as S
    build = {"ud": "UD-Q4_K_XL", "gsq": "GSQ-RCO-IQ3_S"}[which]
    folder = data / "models" / "qwen4-35b-a3b" / build
    shard1 = folder / F.gguf_files(build)["shard1"][0].rsplit("/", 1)[-1]
    pack = data / "packs" / (F.TAG + build).lower()
    t0 = time.time()
    trunk = S.qwen4_gguf_prepare(folder, shard1, pack, build)
    print(f"PREP trunk={trunk} pack={pack} in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    if os.environ.get("STRATA_SKIP_MTP") == "1":              # the live-package cells need no draft-layer build: a runtime put beside the shards is used when there is one
        rt = (folder / F.gguf_mtp_rt_name(build)) if (folder / F.gguf_mtp_rt_name(build) / "dense.bin").is_file() else None
    elif F.gguf_mtp_in_file(build):
        rt = S.qwen4_gguf_file_mtp_rt(folder, build, shard1, False)
    else:
        rt = S.qwen4_gguf_mtp_rt(folder, build)
    print(f"PREP mtp_rt={rt} in {time.time() - t0:.0f} s", flush=True)
    profile = folder / F.GGUF_PROFILE_FILE
    if not profile.is_file():
        F.write_uniform_profile(profile)
    tokdir = pack / "tokenizer"
    if not (tokdir / "vocab.json").is_file():
        tokdir = S.qwen4_tokenizer_dir(trunk, tokdir, None, folder) or tokdir
    info = {"build": build, "folder": str(folder), "shard1": str(shard1), "shard2": str(folder / F.gguf_files(build)["shard2"][0].rsplit("/", 1)[-1]), "trunk": str(trunk), "pack": str(pack),
            "mtp_rt": str(rt) if rt else None, "profile": str(profile), "tokenizer": str(tokdir), "run_env": F.gguf_run_env(build)}
    (folder / "prep.json").write_text(json.dumps(info, indent=1) + "\n")
    print("PREP_OK", json.dumps(info))
    return 0 if rt else 3


if __name__ == "__main__":
    sys.exit(main())
