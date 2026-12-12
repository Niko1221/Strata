"""A GGUF build (UD-Q4_K_XL or GSQ-RCO-IQ3_S) on the B70 with the PACKAGE's `strata`: plain vs MTP at 4K / 64 greedy tokens in three MTP arms of Control 0.1.78 (the current argv, + --mtp-q4 proj,
+ --mtp-q4 proj --mtp-hnorm stream), greedy parity against plain, the opt-in DFlash2 arm (UD only), and the Linux Battlemage routed-experts path on vs off (REVIEW-INTEL F6).
The argv is built by the branch's own Control code (qwen4_family.gguf_engine_args, and serve.server.engine_args for DFlash2).
usage: chk_gguf.py <ud|gsq> [arms: plain mtp mtpq4 mtpq4h df2 f6]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from lib0178 import Engine, doc_prompt, env_paths, first_diff, record, tokenizer

N_PROMPT, N_GEN = 4096, 64


def main() -> int:
    repo, cache, res, pkg = env_paths()
    kind = sys.argv[1]
    arms_wanted = sys.argv[2:] or ["plain", "mtp", "mtpq4", "mtpq4h", "df2", "f6"]
    from strata_control import qwen4_family as F
    build = {"ud": "UD-Q4_K_XL", "gsq": "GSQ-RCO-IQ3_S"}[kind]
    folder = cache / "data" / "models" / "qwen4-35b-a3b" / build
    prep = json.loads((folder / "prep.json").read_text())
    exe = pkg / "strata"
    logs = res / "logs"
    logs.mkdir(exist_ok=True)
    tok = tokenizer(folder)
    prompt = doc_prompt(tok, repo, N_PROMPT)
    warm = doc_prompt(tok, repo, N_PROMPT, skip=700)
    rt = prep["mtp_rt"]
    env = dict(prep.get("run_env") or {})

    def argv(mtp_rt=None):
        return ["--serve"] + F.gguf_engine_args(prep["trunk"], prep["shard2"], pack=prep["pack"], profile=prep["profile"], mtp_rt=mtp_rt, ctx=8192, spec_k=3, backend="sycl")

    results: dict[str, dict] = {}

    def measure(tag: str, args: list[str], env_extra: dict | None = None):
        eng = None
        try:
            eng = Engine(exe, args, {**env, **(env_extra or {})}, log=logs / f"{kind}-{tag}.stderr")
            w = eng.gen(warm, 8)                         # warm-up: kernels are JIT-compiled from SPIR-V on first use
            r = eng.gen(prompt, N_GEN)
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)[:300], "argv": args}
        finally:
            if eng:
                eng.close()
        d = r["done"] or {}
        out = {"tokens": r["tokens"], "prefill_tps": d.get("prefill_tps"), "decode_tps": d.get("decode_tps"), "accepted": d.get("accepted"), "offered": d.get("offered"), "finish": d.get("finish"),
               "prompt_tokens": d.get("prompt_tokens"), "generated": len(r["tokens"]), "ready_s": round(eng.ready_s or 0, 1), "err": r.get("err"), "argv": args, "env": {**env, **(env_extra or {})},
               "warm_prefill_tps": (w["done"] or {}).get("prefill_tps"), "text": tok.decode(r["tokens"])[:160]}
        return out

    def report(name: str, tag: str, r: dict, ref: dict | None):
        if "error" in r or r.get("err") or not r.get("tokens"):
            record(res, name, "FAIL", error=r.get("error") or r.get("err") or "no tokens", argv=" ".join(map(str, r.get("argv", []))))
            return
        data = {"prefill_tps": r["prefill_tps"], "decode_tps": r["decode_tps"], "generated": r["generated"], "prompt_tokens": r["prompt_tokens"], "ready_s": r["ready_s"], "argv": " ".join(map(str, r["argv"])), "text": r["text"]}
        if r.get("offered"):
            data["accept_rate"] = round(r["accepted"] / r["offered"], 3)
            data["accepted"], data["offered"] = r["accepted"], r["offered"]
        status = "PASS"
        if ref is not None and ref.get("tokens"):
            n = first_diff(ref["tokens"], r["tokens"])
            total = min(len(ref["tokens"]), len(r["tokens"]))
            data["parity"] = f"{n}/{total}"
            data["parity_exact"] = n == total and len(ref["tokens"]) == len(r["tokens"])
            data["speed_vs_plain"] = round(r["decode_tps"] / ref["decode_tps"], 3) if r.get("decode_tps") and ref.get("decode_tps") else None
            if not data["parity_exact"]:
                status = "FAIL"
        record(res, name, status, **data)

    def arm(key: str, label: str, args: list[str], env_extra=None, ref_key: str | None = "plain"):
        if key not in arms_wanted:
            return
        results[key] = measure(key, args, env_extra)
        report(f"{build} 4K/64 [{label}]", key, results[key], results.get(ref_key) if ref_key else None)

    arm("plain", "plain + lookup (--spec 2)", argv(None), ref_key=None)
    if "plain" not in results and any(a in arms_wanted for a in ("mtp", "mtpq4", "mtpq4h", "df2", "f6")):
        results["plain"] = measure("plain-ref", argv(None))
    if rt:
        arm("mtp", "MTP current argv", argv(rt))
        arm("mtpq4", "MTP + --mtp-q4 proj", argv(rt) + ["--mtp-q4", "proj"])
        arm("mtpq4h", "MTP + --mtp-q4 proj --mtp-hnorm stream", argv(rt) + ["--mtp-q4", "proj", "--mtp-hnorm", "stream"])
    else:
        record(res, f"{build} MTP arms", "FAIL", error="no draft-layer runtime was built")

    if "df2" in arms_wanted:
        if kind != "ud":
            record(res, f"{build} DFlash2 opt-in", "SKIPPED", reason="UD-Q4_K_XL only")
        else:
            try:
                from serve import server
                cfg = {"exe": str(exe), "arch": F.ARCH, "model_name": F.model_key(build), "backend": "sycl", "drafting": "dflash2", "args": argv(None)[1:], F.MTP_CONFIG_KEY: rt, F.MTP_MODE_KEY: "auto"}
                a2 = ["--serve"] + [str(x) for x in server.engine_args(cfg, str(exe), announce=False)]
                dflash = "--draft" in a2 and "dflash2" in a2
                if not dflash:
                    record(res, f"{build} DFlash2 opt-in", "FAIL", error="Control's argv for drafting=dflash2 has no DFlash2 flags", argv=" ".join(a2))
                else:
                    results["df2"] = measure("df2", a2)
                    report(f"{build} 4K/64 [DFlash2 opt-in, Control's argv]", "df2", results["df2"], results.get("plain"))
            except Exception as e:  # noqa: BLE001
                record(res, f"{build} DFlash2 opt-in", "FAIL", error=f"{type(e).__name__}: {e}"[:300])

    if "f6" in arms_wanted:
        # the routed-experts prompt path: default (on for a G31 card since the runtime check) against STRATA_SYCL_BMG_ROUTED_EXPERTS=0
        base = results.get("plain") or measure("plain-ref", argv(None), None)
        off = measure("f6-off", argv(None), {"STRATA_SYCL_BMG_ROUTED_EXPERTS": "0"})
        if "tokens" in base and "tokens" in off and base.get("prefill_tps") and off.get("prefill_tps"):
            n = first_diff(base["tokens"], off["tokens"])
            record(res, f"{build} routed experts (F6) on (default) vs off (=0)", "PASS" if n == min(len(base["tokens"]), len(off["tokens"])) else "FAIL",
                   prefill_tps_default=base["prefill_tps"], prefill_tps_off=off["prefill_tps"], ratio_on_over_off=round(base["prefill_tps"] / off["prefill_tps"], 3), decode_default=base.get("decode_tps"), decode_off=off.get("decode_tps"),
                   parity=f"{n}/{min(len(base['tokens']), len(off['tokens']))}")
        else:
            record(res, f"{build} routed experts (F6)", "FAIL", error=str(off.get("error") or base.get("error") or "no timing"))
    (res / f"{kind}-tokens.json").write_text(json.dumps({k: v.get("tokens") for k, v in results.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
