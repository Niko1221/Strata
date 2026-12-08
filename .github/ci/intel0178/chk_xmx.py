"""Compact plain decode with the trunk XMX GEMM ON (default) vs OFF, on the JIT package and (when one was built) the AOT package: is the PLAIN answer the same, and what does the switch cost in prefill at 4K and 16K?
Same prompt, greedy, fresh engine start per cell after a warm-up.  The trunk-XMX-off set is the one that made the Compact MTP bench lossless.
usage (env STRATA_PKG_JIT, STRATA_PKG_AOT): chk_xmx.py"""
from __future__ import annotations

import os
import sys

from lib0178 import Engine, doc_prompt, env_paths, first_diff, record, tokenizer

XOFF = {"Q4_TRUNK_XMX_MIN": "1000000", "STRATA_L32_TRUNK_XMX_MIN": "1000000", "STRATA_Q4_TRUNK_1PASS": "0"}


def main() -> int:
    repo, cache, res, pkg = env_paths()
    logs = res / "logs" / "xmx"
    logs.mkdir(parents=True, exist_ok=True)
    d = cache / "data" / "models" / "qwen4-35b-a3b" / "compact"
    M, PLE = d / "Qwen4-35B-A3B-Compact.strata", d / "Qwen4-35B-A3B-PLE-Q4.gguf"
    tok = tokenizer(d)
    pkgs = {"JIT": os.environ.get("STRATA_PKG_JIT")}
    if os.environ.get("STRATA_PKG_AOT"):
        pkgs["AOT"] = os.environ["STRATA_PKG_AOT"]
    prompts = {4096: (doc_prompt(tok, repo, 4096), 128), 16384: (doc_prompt(tok, repo, 16384), 32)}
    warm = doc_prompt(tok, repo, 4096, skip=700)
    out: dict = {}
    for label, p in pkgs.items():
        if not p or not os.path.isfile(os.path.join(p, "strata-q4-lite")):
            record(res, f"{label} xmx cells", "SKIPPED", reason="no package")
            continue
        for xmx, env in (("ON", {}), ("OFF", XOFF)):
            for n, (ids, gen) in prompts.items():
                eng = None
                try:
                    eng = Engine(os.path.join(p, "strata-q4-lite"), ["--serve", "--model", M, "--ple-gguf", PLE, "--max-context", str(n + 1024)], env, log=logs / f"{label}-{xmx}-{n}.stderr")
                    eng.gen(warm, 8)
                    r = eng.gen(ids, gen)
                except Exception as e:  # noqa: BLE001
                    record(res, f"{label} Compact plain trunk XMX {xmx} {n // 1024}K", "FAIL", error=str(e)[:200])
                    continue
                finally:
                    if eng:
                        eng.close()
                dn = r["done"] or {}
                out[(label, xmx, n)] = r["tokens"]
                record(res, f"{label} Compact plain trunk XMX {xmx} {n // 1024}K prompt", "INFO", prefill_tps=dn.get("prefill_tps"), decode_tps=dn.get("decode_tps"), generated=len(r["tokens"]), prompt_tokens=dn.get("prompt_tokens"),
                       text=tok.decode(r["tokens"])[:100])
        for n in prompts:
            a, b = out.get((label, "ON", n)), out.get((label, "OFF", n))
            if a and b:
                k = first_diff(a, b)
                tot = min(len(a), len(b))
                record(res, f"{label} Compact plain answer, trunk XMX ON vs OFF, {n // 1024}K prompt", "PASS" if k == tot else "FAIL", first_diff_at=k, compared=tot, identical=(k == tot))
    if "JIT" in pkgs and "AOT" in pkgs:
        for n in prompts:
            a, b = out.get(("JIT", "ON", n)), out.get(("AOT", "ON", n))
            if a and b:
                k = first_diff(a, b)
                tot = min(len(a), len(b))
                record(res, f"Compact plain answer, JIT ON vs AOT ON, {n // 1024}K prompt", "PASS" if k == tot else "FAIL", first_diff_at=k, compared=tot, identical=(k == tot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
