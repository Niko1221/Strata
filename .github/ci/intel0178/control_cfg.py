"""Write the run config `strata setup` writes for a UD-Q4_K_XL / GSQ-RCO-IQ3_S install (the Control's own qwen4_family of the tree named by STRATA_SRC), so the Control's own server (terminal/serve/server.py --engine strata --config ...)
starts the engine the way users do.
usage: control_cfg.py <ud|gsq> <plain|mtp|dflash2|auto> <engine package dir> <out cfg.json> <port>
env: STRATA_SRC (tree), STRATA_CI_CACHE, STRATA_DATA_NAME (default data)"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    kind, variant, pkg, out, port = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
    src = Path(os.environ["STRATA_SRC"]).resolve()
    cache = Path(os.environ["STRATA_CI_CACHE"]).resolve()
    home = cache / "home"
    for k in ("STRATA_HOME", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        os.environ[k] = str(home)
    sys.path.insert(0, str(src / "terminal"))
    from strata_control import qwen4_family as F
    data = cache / os.environ.get("STRATA_DATA_NAME", "data")
    if kind == "compact":                         # a .strata tier: strata-q4-lite, the tokenizer folder made from the four pinned HF files as setup does (strata_tokenizer.extract_hf)
        d = data / "models" / "qwen4-35b-a3b" / "compact"
        build = "Compact"
        tokparent = data / "packs" / "qwen4-35b-a3b-compact"
        if not (tokparent / "tokenizer" / "vocab.json").is_file():
            sys.path.insert(1, str(src / "terminal" / "tools"))
            import strata_tokenizer
            raw = tokparent / (F.TOKENIZER_DIR + "-hf")
            raw.mkdir(parents=True, exist_ok=True)
            for name in F.TOKENIZER_FILES:
                (raw / name).write_bytes((d / "tokenizer" / name).read_bytes())
            strata_tokenizer.extract_hf(raw, tokparent, pre=F.TOKENIZER_PRE)
        args = F.engine_args(d / "Qwen4-35B-A3B-Compact.strata", ple=d / "Qwen4-35B-A3B-PLE-Q4.gguf", ctx=8192, backend="sycl")
        prep = {"tokenizer": str(tokparent / "tokenizer"), "mtp_rt": str(d / "Qwen4-35B-A3B-MTP.strata"), "run_env": {}}
        exe_name = "strata-q4-lite"
    else:
        build = {"ud": "UD-Q4_K_XL", "gsq": "GSQ-RCO-IQ3_S"}[kind]
        prep = json.loads((data / "models" / "qwen4-35b-a3b" / build / "prep.json").read_text())
        args = F.gguf_engine_args(prep["trunk"], prep["shard2"], pack=prep["pack"], profile=prep["profile"], ctx=8192, spec_k=3, backend="sycl")
        exe_name = "strata"
    cfg = {"exe": str(pkg / exe_name), "args": args, "cwd": str(src / "terminal"), "tokenizer": prep["tokenizer"], "model_name": F.model_key(build), "arch": F.ARCH, "log": str(out.with_suffix(".engine.log")),
           "lib_dirs": [str(pkg)], "port": port, "drafting": "off", "backend": "sycl", **F.effort_keys("off")}
    if prep.get("run_env"):
        cfg["env"] = dict(prep["run_env"])
    mtp = prep.get("mtp_rt")
    if variant in ("mtp", "auto") and mtp:
        cfg[F.MTP_CONFIG_KEY] = str(mtp)
        cfg[F.MTP_MODE_KEY] = "on" if variant == "mtp" else "auto"
        cfg[F.MTP_SPEC_CONFIG_KEY] = 3
        if variant == "mtp":
            cfg["drafting"] = "mtp"
    elif variant == "dflash2":
        cfg["drafting"] = "dflash2"
        if mtp:
            cfg[F.MTP_CONFIG_KEY] = str(mtp)
            cfg[F.MTP_MODE_KEY] = "auto"
    elif variant == "plain":
        cfg[F.MTP_MODE_KEY] = "off"
        cfg["mtp"] = False
    out.write_text(json.dumps(cfg, indent=1))
    print(f"cfg {out}: model {cfg['model_name']} variant {variant} exe {cfg['exe']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
