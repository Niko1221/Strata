#!/usr/bin/env python3
"""measure_decode.py — decode suite of the 2026-12-31 2x RTX 4060 Ti split report.

3 x 330 tokens (count 1..300) and one 400-token answer after a fresh 91,478-token
prompt. tok/s = completion_tokens / wall. Prompt strings are Turkish (the suite
was written for a Turkish-speaking operator). Usage:
  python3 measure_decode.py --etiket G --base http://127.0.0.1:8080/v1 --out G-ek.json
"""
import argparse, json, os, re, statistics, sys, time, urllib.request, pathlib

MODEL = "qwen3.8-flash-next-iq3_s"


def anahtar():
    if os.environ.get("GATE_KEY"):
        return os.environ["GATE_KEY"]
    env = pathlib.Path("/root/.strata.env")
    if env.exists():
        m = re.search(r"STRATA_API_KEY=(\S+)", env.read_text())
        if m:
            return m.group(1).strip("\"'")
    return ""


def cagri(base, key, prompt, max_tokens, timeout=1800):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    hdr = {"Content-Type": "application/json"}
    if key:
        hdr["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers=hdr, method="POST")
    t0 = time.time(); first = None; txt = []; usage = {}; fin = None
    with urllib.request.urlopen(req, timeout=timeout) as f:
        for raw in f:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            p = s[5:].strip()
            if p == "[DONE]":
                break
            try:
                ev = json.loads(p)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                fin = ch.get("finish_reason") or fin
                d = ch.get("delta") or {}
                t = d.get("content") or ""
                if t:
                    if first is None:
                        first = time.time() - t0
                    txt.append(t)
    wall = time.time() - t0
    return {"text": "".join(txt), "wall": round(wall, 3), "ttft": round(first, 3) if first else None,
            "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "finish": fin}


def dolgu_say(hedef_token, nonce):
    satir = ("Satir {i}: bu dolgu metni yalniz baglam doldurmak icin var; "
             "icinde anlam aranmaz, sayilar siralidir ve tekrar etmez. ")
    hedef_karakter = int(hedef_token * 3.12)
    parcalar, i, n = [f"Kosum kimligi {nonce}. "], 1, 0
    while n < hedef_karakter:
        p = satir.format(i=i)
        parcalar.append(p); n += len(p); i += 1
    parcalar.append("\nSoru: 1'den 150'ye kadar virgulle sirayla say.")
    return "".join(parcalar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiket", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = anahtar()
    sonuc = {"etiket": a.etiket, "base": a.base, "tarih": time.strftime("%Y-%m-%d %H:%M:%S"), "decode": [], "uzun": None}

    print("decode eki: 330 tok ×3", flush=True)
    for i in range(1, 4):
        r = cagri(a.base, key, "1'den 300'e kadar, virgulle sirayla say.", 330)
        ct = r["completion_tokens"] or 0
        duz = round(ct / (r["wall"] - r["ttft"]), 2) if r["ttft"] is not None and r["wall"] > (r["ttft"] or 0) else None
        satir = {"kosu": i, "completion_tokens": ct, "wall": r["wall"], "ttft": r["ttft"],
                 "tok_s": round(ct / r["wall"], 2) if ct else None, "tok_s_ttft_cik": duz,
                 "finish": r["finish"]}
        sonuc["decode"].append(satir)
        print("  d%d ct=%s wall=%s ttft=%s tok/s=%s (ttft-cik=%s) finish=%s" % (
            i, ct, r["wall"], r["ttft"], satir["tok_s"], duz, r["finish"]), flush=True)

    nonce = "U%d" % (int(time.time()) % 100000)
    p = dolgu_say(85000, nonce)
    print("85K baglamda decode (nonce=%s)…" % nonce, flush=True)
    r = cagri(a.base, key, p, 400)
    ct = r["completion_tokens"] or 0
    duz = round(ct / (r["wall"] - r["ttft"]), 2) if r["ttft"] is not None and r["wall"] > (r["ttft"] or 0) else None
    sonuc["uzun"] = {"nonce": nonce, "prompt_tokens": r["prompt_tokens"], "cached": r["cached_tokens"],
                     "completion_tokens": ct, "wall": r["wall"], "ttft": r["ttft"],
                     "tok_s": round(ct / r["wall"], 2) if ct else None, "tok_s_ttft_cik": duz,
                     "finish": r["finish"], "text_ilk": r["text"][:80]}
    print("  uzun ct=%s prompt=%s cached=%s wall=%s ttft=%s tok/s=%s (ttft-cik=%s) finish=%s" % (
        ct, r["prompt_tokens"], r["cached_tokens"], r["wall"], r["ttft"], sonuc["uzun"]["tok_s"], duz, r["finish"]), flush=True)

    ts = [d["tok_s"] for d in sonuc["decode"] if d["tok_s"]]
    td = [d["tok_s_ttft_cik"] for d in sonuc["decode"] if d["tok_s_ttft_cik"]]
    sonuc["ozet"] = {"decode_medyan_tok_s": round(statistics.median(ts), 2) if ts else None,
                     "decode_medyan_ttft_cik": round(statistics.median(td), 2) if td else None,
                     "uzun_tok_s_ttft_cik": duz}
    pathlib.Path(os.path.dirname(os.path.abspath(a.out))).mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)
    print("ÖZET", json.dumps(sonuc["ozet"], ensure_ascii=False))
    print("yazıldı:", a.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("HATA:", type(e).__name__, e, file=sys.stderr)
        sys.exit(1)
