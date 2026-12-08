"""Compact.strata on the B70 with the PACKAGE's strata-q4-lite and the pinned sidecar: --selfcheck, plain vs MTP at 4K (the engine's own bench), the MTP flags of Control 0.1.78, one picture prompt, --serve multi-turn resume and stop."""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import os

from lib0178 import Engine, env_paths, first_diff, record, tokenizer

PFX = os.environ.get("STRATA_ROW_PREFIX", "")


def rec(res, name, status, **data):
    record(res, PFX + name, status, **data)


def run(cmd, timeout, log: Path):
    t0 = time.time()
    with open(log, "wb") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env={**__import__("os").environ, "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu"})
    return p.returncode, log.read_text(errors="replace"), round(time.time() - t0, 1)


def main() -> int:
    repo, cache, res, pkg = env_paths()
    logs = res / "logs" / (re.sub(r"[^A-Za-z0-9_-]+", "_", PFX).strip("_") or "main")
    logs.mkdir(parents=True, exist_ok=True)
    exe = pkg / "strata-q4-lite"
    d = cache / "data" / "models" / "qwen4-35b-a3b" / "compact"
    M, PLE, MTP, VIS = (d / n for n in ("Qwen4-35B-A3B-Compact.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata", "Qwen4-35B-A3B-Vision.strata"))
    which = sys.argv[1:] or ["selfcheck", "bench", "picture", "serve"]
    tok = tokenizer(d)

    if "selfcheck" in which:
        rc, out, dt = run([exe, "--selfcheck", "--model", M, "--mtp", MTP], 1800, logs / "compact-selfcheck.log")
        worst = re.findall(r"worst_err=([0-9.eE+-]+)", out)
        fw = re.findall(r"fwht_diff=([0-9.eE+-]+)", out)
        rec(res, "compact selfcheck (pinned MTP sidecar)", "PASS" if rc == 0 and "FAIL" not in out else "FAIL", rc=rc, seconds=dt, worst_err=worst, fwht_diff=fw, tail=out.strip().splitlines()[-3:])

    if "bench" in which:
        # a 1K bench first warms the JIT-compiled kernels (the package is SPIR-V JIT), the 4K line is the measured one; the whole thing twice (run 1 / run 2) to see whether a MISMATCH repeats
        base = [exe, "--model", M, "--ple-gguf", PLE, "--mtp", MTP, "--bench-ctx", "1024,4096", "--bench-gen", "129"]
        pat = r"BENCH ctx=(\d+) prefill_ppts=([\d.]+) mtp_prefill_ppts=([\d.]+) plain_tps=([\d.]+) mtp_tps=([\d.]+) speedup=([\d.]+)x acc1=([\d.]+) acc2=([\d.]+) tok_per_verify=([\d.]+) lossless=(\w+) vram_gib=([\d.]+)"
        for arm, extra in (("current argv run 1", []), ("current argv run 2", []), ("+ --mtp-q4 proj", ["--mtp-q4", "proj"]), ("+ --mtp-q4 proj --mtp-hnorm stream", ["--mtp-q4", "proj", "--mtp-hnorm", "stream"])):
            if extra and "run" in arm:
                continue
            rc, out, dt = run(base + extra, 2400, logs / f"compact-bench-{len(extra)}-{arm[-1] if 'run' in arm else 'x'}.log")
            ms = [m for m in re.finditer(pat, out) if m.group(1) == "4096"]
            m = ms[-1] if ms else None
            if rc == 0 and m:
                g = m.groups()
                rec(res, f"compact 4K plain vs MTP [{arm}]", "PASS" if g[9] == "PASS" else "FAIL", prefill_tps=float(g[1]), plain_tps=float(g[3]), mtp_tps=float(g[4]), speedup=float(g[5]), acc1=float(g[6]), acc2=float(g[7]),
                       tok_per_verify=float(g[8]), lossless=g[9], vram_gib=float(g[10]), seconds=dt, all_lines=[l for l in out.splitlines() if l.startswith("BENCH")])
            else:
                msg = out.strip().splitlines()[-1] if out.strip() else ""
                rec(res, f"compact 4K plain vs MTP [{arm}]", "NOT-APPLICABLE" if (extra and rc == 2) else "FAIL", rc=rc, seconds=dt, engine_said=msg[:300])

    if "picture" in which:
        from PIL import Image, ImageDraw
        img = res / "picture.png"
        im = Image.new("RGB", (448, 448), (250, 250, 250))
        dr = ImageDraw.Draw(im)
        dr.ellipse((60, 60, 260, 260), fill=(220, 30, 30))
        dr.rectangle((230, 230, 400, 400), fill=(30, 60, 220))
        dr.text((150, 20), "STRATA", fill=(0, 0, 0))
        im.save(img)
        ids = tok.encode("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this picture in one sentence.<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
        eng = Engine(exe, ["--serve", "--model", M, "--ple-gguf", PLE, "--mtp", MTP, "--vision", VIS, "--max-context", "8192"], log=logs / "compact-picture.stderr")
        try:
            r = eng.gen(ids, 48, keys=f"temperature=0 image={quote(str(img), safe='')}")
        finally:
            rc = eng.close()
        text = tok.decode(r["tokens"])
        d_ = r["done"] or {}
        okp = bool(r["img"]) and len(r["tokens"]) >= 16 and "err" not in r
        rec(res, "compact picture prompt (--serve, Vision.strata)", "PASS" if okp else "FAIL", img_lines=r["img"], generated=len(r["tokens"]), prompt_tokens=d_.get("prompt_tokens"), prefill_tps=d_.get("prefill_tps"), decode_tps=d_.get("decode_tps"),
               answer=text[:300], mentions_color=any(w in text.lower() for w in ("red", "blue", "circle", "square")), err=r.get("err"), rc=rc)

    if "serve" in which:
        eng = Engine(exe, ["--serve", "--model", M, "--ple-gguf", PLE, "--mtp", MTP, "--max-context", "8192"], log=logs / "compact-serve.stderr")
        try:
            sys1 = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
            p1 = tok.encode(sys1, parse_special=True)
            t1 = eng.gen(p1, 16)
            nxt = tok.encode("<|im_end|>\n<|im_start|>user\nAnd the capital of Italy?<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            p2 = p1 + t1["tokens"] + nxt
            t2 = eng.gen(p2, 16)
            nxt3 = tok.encode("<|im_end|>\n<|im_start|>user\nAnd Spain? Answer with a poem of a few lines.<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            p3 = p2 + t2["tokens"] + nxt3
            t3 = eng.gen(p3, 16, keys="temperature=0.8 top_p=0.9 seed=7")
            nxt4 = tok.encode("<|im_end|>\n<|im_start|>user\nWrite a very long story about a dragon.<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
            p4 = p3 + t3["tokens"] + nxt4
            t4 = eng.gen(p4, 512, stop_after=8)
        finally:
            rc = eng.close()
        resume_ok = t2["resume"] > 0 and t2["resume"] >= len(p1)
        cancel_ok = bool(t4["done"]) and t4["done"]["finish"] == "cancel" and len(t4["tokens"]) < 512
        rec(res, "compact --serve multi-turn resume", "PASS" if (resume_ok and t1["done"] and t2["done"]) else "FAIL", turn1=len(t1["tokens"]), turn2_resume=t2["resume"], turn2_prompt=len(p2), resume_ok=resume_ok, answer1=tok.decode(t1["tokens"])[:120], answer2=tok.decode(t2["tokens"])[:120])
        rec(res, "compact --serve sampled turn", "PASS" if (t3["done"] and len(t3["tokens"]) == 16) else "FAIL", sampled=len(t3["tokens"]), resume=t3["resume"])
        rec(res, "compact --serve STOP -> cancel", "PASS" if cancel_ok else "FAIL", turn4_tokens=len(t4["tokens"]), finish=(t4["done"] or {}).get("finish"), cancel_ok=cancel_ok, exit_rc=rc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
