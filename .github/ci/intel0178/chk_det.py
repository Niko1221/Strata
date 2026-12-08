"""Determinism of Compact on the B70 with the package's strata-q4-lite --serve: the same 4K prompt, 128 greedy tokens, plain twice, MTP twice (and MTP with 1 and 3 steps), each in a fresh engine start after a warm-up request.
Reports: first differing token position of every pair, accepted / offered drafts, tok/s.  A plain run that differs from itself, or an MTP run whose mismatch position or acceptance moves, points at a race or uninitialized memory.
usage: chk_det.py [arm ...]   arms: plain1 plain2 mtp1 mtp2 mtp_s1 mtp_s3 mtp_s1b mtp_s3b   (default: all)"""
from __future__ import annotations

import os
import sys

from lib0178 import Engine, doc_prompt, env_paths, first_diff, record, tokenizer

PFX = os.environ.get("STRATA_ROW_PREFIX", "")
N_PROMPT, N_GEN = 4096, 128


def main() -> int:
    repo, cache, res, pkg = env_paths()
    logs = res / "logs" / "det"
    logs.mkdir(parents=True, exist_ok=True)
    exe = pkg / "strata-q4-lite"
    d = cache / "data" / "models" / "qwen4-35b-a3b" / "compact"
    M, PLE, MTP = (d / n for n in ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata"))
    tok = tokenizer(d)
    prompt = doc_prompt(tok, repo, N_PROMPT)
    warm = doc_prompt(tok, repo, N_PROMPT, skip=700)
    base = ["--serve", "--model", M, "--ple-gguf", PLE, "--max-context", "8192"]
    arms = {
        "plain1": base, "plain2": base,
        "mtp1": base + ["--mtp", MTP, "--spec", "2"], "mtp2": base + ["--mtp", MTP, "--spec", "2"],
        "mtp_s1": base + ["--mtp", MTP, "--spec", "1"], "mtp_s1b": base + ["--mtp", MTP, "--spec", "1"],
        "mtp_s3": base + ["--mtp", MTP, "--spec", "3"], "mtp_s3b": base + ["--mtp", MTP, "--spec", "3"],
    }
    want = sys.argv[1:] or list(arms)
    out: dict[str, dict] = {}
    for name in want:
        eng = None
        try:
            eng = Engine(exe, arms[name], log=logs / f"{name}.stderr")
            eng.gen(warm, 8)
            r = eng.gen(prompt, N_GEN)
        except Exception as e:  # noqa: BLE001
            record(res, f"{PFX}determinism {name}", "FAIL", error=str(e)[:200])
            continue
        finally:
            if eng:
                eng.close()
        dn = r["done"] or {}
        out[name] = r
        record(res, f"{PFX}determinism {name} (4K prompt, {N_GEN} greedy tokens)", "INFO", generated=len(r["tokens"]), prefill_tps=dn.get("prefill_tps"), decode_tps=dn.get("decode_tps"), accepted=dn.get("accepted"), offered=dn.get("offered"),
               accept_rate=round(dn["accepted"] / dn["offered"], 3) if dn.get("offered") else None, first_tokens=r["tokens"][:12])
    names = list(out)
    pairs = [("plain1", "plain2"), ("mtp1", "mtp2"), ("mtp_s1", "mtp_s1b"), ("mtp_s3", "mtp_s3b"), ("plain1", "mtp1"), ("plain1", "mtp_s1"), ("plain1", "mtp_s3"), ("plain2", "mtp2")]
    for a, b in pairs:
        if a in out and b in out:
            n = first_diff(out[a]["tokens"], out[b]["tokens"])
            tot = min(len(out[a]["tokens"]), len(out[b]["tokens"]))
            record(res, f"{PFX}determinism {a} vs {b}", "PASS" if n == tot else "FAIL", first_diff_at=n, compared=tot, same=(n == tot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
