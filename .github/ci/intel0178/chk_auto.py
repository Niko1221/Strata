"""What Control 0.1.78's Auto picks on this card (the B70), from the REAL argv the branch's server builds (serve.server.engine_args) for UD-Q4_K_XL, a GSQ-RCO build and Compact, with the real
hardware detection of the branch's strata_control.  Needs the prepared UD / GSQ folders (prep.json) and the Compact files."""
from __future__ import annotations

import json
import sys

from lib0178 import env_paths, record


def kind_of(argv: list[str]) -> str:
    if "--draft" in argv and "dflash2" in argv:
        return "DFlash2"
    if "--mtp" in argv:
        return "MTP"
    return "plain + lookup"


def main() -> int:
    repo, cache, res, pkg = env_paths()
    from strata_control import drafting, qwen4_family as F, qwen4_fit
    from serve import server
    backend, archs = drafting.hardware_for("sycl")
    hw = {"backend": backend, "archs": archs}
    record(res, "auto: hardware as Control sees it", "INFO", **{k: (v if not isinstance(v, list) else ",".join(map(str, v))) for k, v in hw.items()})
    base = cache / "data" / "models" / "qwen4-35b-a3b"
    cases = []
    for build in ("UD-Q4_K_XL", "GSQ-RCO-IQ3_S"):
        p = base / build / "prep.json"
        if not p.is_file():
            record(res, f"auto: {build}", "FAIL", error="not prepared")
            continue
        prep = json.loads(p.read_text())
        args = F.gguf_engine_args(prep["trunk"], prep["shard2"], pack=prep["pack"], profile=prep["profile"], ctx=131072, spec_k=3, vram_gb=31.9, ram_gb=30.0, backend="sycl")
        cases.append((build, {"exe": str(pkg / "strata"), "arch": F.ARCH, "model_name": F.model_key(build), "backend": "sycl", "args": args, F.MTP_CONFIG_KEY: prep["mtp_rt"], F.MTP_MODE_KEY: "auto",
                              "env": prep.get("run_env") or {}}))
    d = base / "compact"
    args = F.engine_args(d / "Qwen4-35B-A3B-Compact.strata", ple=d / "Qwen4-35B-A3B-PLE-Q4.gguf", ctx=131072, backend="sycl")
    cases.append(("Compact", {"exe": str(pkg / "strata-q4-lite"), "arch": F.ARCH, "model_name": F.model_key("Compact"), "backend": "sycl", "args": args, F.MTP_CONFIG_KEY: str(d / "Qwen4-35B-A3B-MTP.strata"), F.MTP_MODE_KEY: "auto"}))
    for build, cfg0 in cases:
      for variant in ("auto", "mtp", "dflash2"):
        cfg = dict(cfg0)
        if variant != "auto":
            cfg["drafting"] = variant
        try:
            vram_mib = server.drafting_vram_mib(cfg, backend, archs)
        except Exception as e:  # noqa: BLE001
            vram_mib = None
            vram_err = str(e)[:120]
        gib = vram_mib / 1024.0 if vram_mib else None
        try:
            fit_on = qwen4_fit.mtp_auto_on(gib, False, build, None, "sycl")
        except Exception as e:  # noqa: BLE001
            fit_on = f"error {e}"
        dec = drafting.decide(cfg.get("drafting", "auto"), model_name=cfg["model_name"], family=F.FAMILY, backend="sycl", archs=archs, vram_mib=vram_mib, args=cfg["args"], engine=cfg["exe"])
        try:
            argv = [str(x) for x in server.engine_args(cfg, cfg["exe"], announce=False)]
            picked = kind_of(argv)
        except Exception as e:  # noqa: BLE001
            argv, picked = [], f"error {type(e).__name__}: {e}"[:200]
        record(res, f"auto: {build} drafting={variant} on this card", "INFO" if not picked.startswith("error") else "FAIL", picks=picked, decide_drafter=getattr(dec, "drafter", None), decide_note=str(getattr(dec, "note", ""))[:120],
               card_vram_gib=round(gib, 1) if gib else None, mtp_auto_on=fit_on, drafting_key=str(cfg.get("drafting", "auto (default, key absent)")), kv_resident=("--kv-resident" in argv), argv=" ".join(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
