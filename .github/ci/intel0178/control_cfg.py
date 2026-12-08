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
    build = {"ud": "UD-Q4_K_XL", "gsq": "GSQ-RCO-IQ3_S"}[kind]
    prep = json.loads((cache / os.environ.get("STRATA_DATA_NAME", "data") / "models" / "qwen4-35b-a3b" / build / "prep.json").read_text())
    args = F.gguf_engine_args(prep["trunk"], prep["shard2"], pack=prep["pack"], profile=prep["profile"], ctx=8192, spec_k=3, backend="sycl")
    cfg = {"exe": str(pkg / "strata"), "args": args, "cwd": str(src / "terminal"), "tokenizer": prep["tokenizer"], "model_name": F.model_key(build), "arch": F.ARCH, "log": str(out.with_suffix(".engine.log")),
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
