#!/usr/bin/env python3
"""Quick API client used for the 2026-12-31 RTX 3060 Strata vs Betelgeuse comparison.

Sends one non-streaming /v1/chat/completions request and prints the server timings as JSON.
Usage:
  python3 bench_client.py --base http://127.0.0.1:8086 --key <key> --model qwen4-35b-a3b-gsq-rco-iq3_xxs --mode short --max-tokens 32 --reasoning none
"""
import argparse
import json
import random
import string
import time
import urllib.error
import urllib.request


def chat(base, key, model, prompt, max_tokens=64, reasoning="none", timeout=300):
    url = base.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if reasoning is not None:
        payload["reasoning_effort"] = reasoning
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + (key or "x"),
        },
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        dt = time.monotonic() - t0
        j = json.loads(raw)
        msg = (j.get("choices") or [{}])[0].get("message") or {}
        timings = j.get("timings") or {}
        usage = j.get("usage") or {}
        return {
            "ok": True,
            "wall_s": round(dt, 2),
            "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
            "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n"),
            "prompt_ms": timings.get("prompt_ms"),
            "prompt_tps": timings.get("prompt_per_second"),
            "pred_ms": timings.get("predicted_ms"),
            "pred_tps": timings.get("predicted_per_second"),
            "draft_n": timings.get("draft_n"),
            "draft_accepted": timings.get("draft_n_accepted"),
            "content": (msg.get("content") or "")[:200],
            "reasoning": (msg.get("reasoning_content") or "")[:120],
        }
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        return {"ok": False, "status": e.code, "error": body, "wall_s": round(time.monotonic() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": repr(e), "wall_s": round(time.monotonic() - t0, 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--key", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["short", "medium", "long"], default="short")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--reasoning", default="none")
    a = ap.parse_args()
    nonce = "".join(random.choices(string.ascii_lowercase + string.digits, k=8))
    if a.mode == "short":
        prompt = f"[{nonce}] Kisa bir selam ver ve 2+2 kactir tek kelimeyle soyle."
    elif a.mode == "medium":
        block = "The quick brown fox jumps over the lazy dog. 0123456789. " * 25
        prompt = (
            f"[{nonce}] Asagidaki metnin uzunlugunu kisaca yorumla.\n\n"
            + block * 6
            + "\n\nSadece kisa bir yorum yaz."
        )
    else:
        block = (
            "Satir {i}: Bu sentetik uzun baglam metni hiz olcumu icindir; "
            "son satirdaki anahtar kelimeyi hatirla. " * 4
        )
        body = "\n".join(block.format(i=i) for i in range(100))
        prompt = f"[{nonce}]\n{body}\n\nSon satirdaki anahtar kelimeyi ve gizli kodu yaz: GIZLI-KOD-{nonce}"
    print(json.dumps(chat(a.base, a.key, a.model, prompt, a.max_tokens, a.reasoning), ensure_ascii=False))
