"""Which drafters are lossless on the Linux B70?  Same 4K prompt, 64 greedy tokens, each arm in a fresh engine start after a warm-up, compared token by token against plain, with the argv of the BRANCH'S OWN Control
(serve.server.engine_args for a config of the build, drafting plain / MTP / DFlash2 by name), the context cut to 8192.
usage: chk_drafters.py <compact|ud|gsq> [arm ...]     arms: plain mtp dflash2   (default all)"""
from __future__ import annotations

import json
import os
import sys

from lib0178 import Engine, doc_prompt, env_paths, first_diff, record, tokenizer

PFX = os.environ.get("STRATA_ROW_PREFIX", "")
N_PROMPT, N_GEN = 4096, 64
XOFF = {"Q4_TRUNK_XMX_MIN": "1000000", "STRATA_L32_TRUNK_XMX_MIN": "1000000", "STRATA_Q4_TRUNK_1PASS": "0"}


def with_ctx(argv: list[str], ctx: int = 8192) -> list[str]:
    out = list(argv)
    for flag in ("--max-context", "--max-ctx"):
        if flag in out[:-1]:
            out[out.index(flag) + 1] = str(ctx)
    return out


def main() -> int:
    repo, cache, res, pkg = env_paths()
    kind = sys.argv[1]
    want = sys.argv[2:] or (["plain", "mtp", "dflash2", "dflash2fix"] if kind == "compact" else ["plain", "mtp", "dflash2"])
    from strata_control import qwen4_family as F
    from serve import server
    base = cache / os.environ.get("STRATA_DATA_NAME", "data") / "models" / "qwen4-35b-a3b"
    logs = res / "logs" / ("drafters-" + kind + "-" + (__import__("re").sub(r"[^A-Za-z0-9_-]+", "_", PFX).strip("_") or "main"))
    logs.mkdir(parents=True, exist_ok=True)
    env: dict = {}
    if kind == "compact":
        d = base / "compact"
        build, exe, mdir = "Compact", pkg / "strata-q4-lite", d
        M_, PLE_ = d / "Qwen4-35B-A3B-Compact.strata", d / "Qwen4-35B-A3B-PLE-Q4.gguf"
        args = F.engine_args(d / "Qwen4-35B-A3B-Compact.strata", ple=d / "Qwen4-35B-A3B-PLE-Q4.gguf", ctx=8192, backend="sycl")
        sidecar = str(d / "Qwen4-35B-A3B-MTP.strata")
    else:
        build = {"ud": "UD-Q4_K_XL", "gsq": "GSQ-RCO-IQ3_S"}[kind]
        mdir = base / build
        prep = json.loads((mdir / "prep.json").read_text())
        exe = pkg / "strata"
        args = F.gguf_engine_args(prep["trunk"], prep["shard2"], pack=prep["pack"], profile=prep["profile"], ctx=8192, spec_k=3, backend="sycl")
        sidecar = prep["mtp_rt"]
        env = dict(prep.get("run_env") or {})
    tok = tokenizer(mdir)
    prompt = doc_prompt(tok, repo, N_PROMPT)
    warm = doc_prompt(tok, repo, N_PROMPT, skip=700)

    def cfg_for(arm: str) -> dict:
        cfg = {"exe": str(exe), "arch": F.ARCH, "model_name": F.model_key(build), "backend": "sycl", "args": list(args), F.MTP_CONFIG_KEY: sidecar}
        if arm == "plain":
            cfg.update({F.MTP_MODE_KEY: "off", "drafting": "off", "mtp": False})
        elif arm == "mtp":
            cfg.update({F.MTP_MODE_KEY: "on", "drafting": "mtp"})
        elif arm in ("dflash2", "dflash2fix", "dflash2q4"):
            cfg.update({F.MTP_MODE_KEY: "auto", "drafting": "dflash2"})
        return cfg

    results: dict[str, dict] = {}
    for arm in want:
        try:
            argv = with_ctx(["--serve"] + [str(x) for x in server.engine_args(cfg_for(arm), str(exe), announce=False)])
            if arm == "dflash2q4":                       # the q4-lite engine's own spelling of the DFlash2 flags (--draft-vocab, no --draft-fallback / --mtp-draft-vocab)
                pack_df2 = cache / "data" / "dflash2" / "qwen4-35b-a3b-dflash2.q4_0.pack"
                argv = ["--serve", "--model", str(M_), "--ple-gguf", str(PLE_), "--max-ctx", "8192", "--draft", "dflash2", "--draft-model", str(pack_df2), "--draft-vocab", str(repo / "terminal" / "data" / "draft_vocab.bin"), "--spec", "5", "--draft-conf", "0.5", "--draft-tap", "block-input"]
            if arm == "dflash2fix":                      # the flags strata-q4-lite says "unknown option" to are taken out: --draft-fallback X, --mtp-draft-vocab X
                for fl in ("--draft-fallback", "--mtp-draft-vocab"):
                    while fl in argv:
                        i = argv.index(fl)
                        del argv[i:i + 2]
        except Exception as e:  # noqa: BLE001
            record(res, f"{PFX}{build} drafter {arm}", "FAIL", error=f"argv: {type(e).__name__}: {e}"[:250])
            continue
        argv += os.environ.get("CI_EXTRA_ARGS", "").split()                      # e.g. CI_EXTRA_ARGS="--no-capture"
        has = {"plain": not any(f in argv for f in ("--mtp", "--draft")), "mtp": "--mtp" in argv and "--draft" not in argv, "dflash2": "--draft" in argv and "dflash2" in argv, "dflash2fix": "--draft" in argv and "dflash2" in argv, "dflash2q4": "--draft" in argv and "dflash2" in argv}[arm]
        eng = None
        if os.environ.get("CI_DUMP_DIR"):                  # the argv and the first request as files, so a debugger can run the same start
            import shlex
            dd = __import__("pathlib").Path(os.environ["CI_DUMP_DIR"]); dd.mkdir(parents=True, exist_ok=True)
            (dd / f"{kind}-{arm}.argv").write_text(" ".join(shlex.quote(str(a)) for a in argv))
            (dd / f"{kind}-{arm}.req").write_text("GEN 4 " + os.environ.get("CI_GEN_KEYS", "temperature=0") + " " + ",".join(map(str, doc_prompt(tok, repo, int(os.environ.get("CI_FIRST_N", "200"))))) + "\nQUIT\n")
        try:
            extra = dict(kv.split("=", 1) for kv in os.environ.get("CI_ENV_EXTRA", "").split() if "=" in kv)          # e.g. CI_ENV_EXTRA="STRATA_PREFILL_MMQ=0 STRATA_COPY_ENGINE=0"
            eng = Engine(exe, argv, {**env, **(XOFF if os.environ.get("CI_XMX_OFF") == "1" else {}), **extra}, log=logs / f"{arm}.stderr", ready_timeout=900)
            s0 = eng.gen(doc_prompt(tok, repo, int(os.environ.get("CI_FIRST_N", "200"))), 4, keys=os.environ.get("CI_GEN_KEYS", "temperature=0"))
            if s0.get("err"):
                raise RuntimeError("first request (200-token prompt): " + s0["err"])
            w = eng.gen(warm, 8)
            if w.get("err"):
                raise RuntimeError("4K warm-up request: " + w["err"])
            r = eng.gen(prompt, N_GEN)
        except Exception as e:  # noqa: BLE001
            record(res, f"{PFX}{build} drafter {arm}", "FAIL", error=str(e)[:900], argv=" ".join(argv)[-400:], argv_has_this_drafter=has)
            continue
        finally:
            if eng:
                eng.close()
        dn = r["done"] or {}
        results[arm] = r
        row = dict(prefill_tps=dn.get("prefill_tps"), decode_tps=dn.get("decode_tps"), generated=len(r["tokens"]), accepted=dn.get("accepted"), offered=dn.get("offered"), argv_has_this_drafter=has, err=r.get("err"),
                   argv=" ".join(argv).replace(str(cache / "data"), "<D>"))
        if dn.get("offered"):
            row["accept_rate"] = round(dn["accepted"] / dn["offered"], 3)
        status = "PASS"
        if arm != "plain" and "plain" in results and results["plain"]["tokens"]:
            n = first_diff(results["plain"]["tokens"], r["tokens"])
            tot = min(len(results["plain"]["tokens"]), len(r["tokens"]))
            row.update(parity=f"{n}/{tot}", lossless=(n == tot and len(r["tokens"]) == len(results["plain"]["tokens"])), first_diff_at=n)
            pd = results["plain"]["done"] or {}
            if pd.get("decode_tps") and dn.get("decode_tps"):
                row["speed_vs_plain"] = round(dn["decode_tps"] / pd["decode_tps"], 3)
            if not row["lossless"]:
                status = "FAIL"
        if r.get("err") or not r["tokens"]:
            status = "FAIL"
        record(res, f"{PFX}{build} drafter {arm} (4K prompt, {N_GEN} greedy tokens)", status, **row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
