#!/usr/bin/env python3
"""q4 uzun-baglam: 4K/16K SOGUK prefill + igne dogrulama + sicak decode.
Kullanim: TAG=0.1.89 OUT=/root/bench/q4-uzun-0189.json python3 q4-uzun.py
Cagrilar (her boy icin):
  A) yeni nonce, max_tokens=1   -> wall_cold  ~= prefill (1 token decode dahil)
  B) ayni nonce tekrar, max_tokens=200 -> sicak on-ek (prefix cache) + decode; igne cevabi burada
  C) yeni nonce, max_tokens=200 -> soguk tam cevap; igne dogrulama
"""
import json, os, time, urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:18090/v1")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b-q4km")
SIZES = [int(x) for x in os.environ.get("SIZES", "4096,16384").split(",")]
OUT = os.environ.get("OUT", "/root/bench/q4-uzun.json")
TAG = os.environ.get("TAG", "?")
RUN = os.environ.get("RUN", str(int(time.time())))


def govde(hedef_token, nonce):
    satir = ("Satir {i}: bu dolgu metni yalniz baglam doldurmak icin var; "
             "icinde anlam aranmaz, sayilar siralidir ve tekrar etmez. ")
    hedef_karakter = int(hedef_token * 3.12)
    parcalar, i, n = [], 1, 0
    parcalar.append(f"Kosum kimligi {nonce}. ")
    while n < hedef_karakter:
        p = satir.format(i=i)
        parcalar.append(p); n += len(p); i += 1
    yari = len(parcalar) // 2
    parcalar.insert(yari, f"\nONEMLI: ayrilmis kod {nonce}. Bu kod yalniz burada gecer.\n")
    parcalar.append("\nSoru: Metinde gecen ayrilmis kod nedir? Yalniz kodu yaz.")
    return "".join(parcalar)


def cagri(prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time(); first = None; chunks = []; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=1800) as f:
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
                d = ch.get("delta") or {}
                txt = d.get("content") or d.get("reasoning_content") or ""
                if txt:
                    if first is None:
                        first = time.time()
                    chunks.append(txt)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.time()
    return {"text": "".join(chunks), "usage": usage, "t0": t0, "first": first,
            "t_end": t_end, "wall": round(t_end - t0, 3),
            "ttft": round(first - t0, 3) if first else None, "finish": finish}


def ana():
    res = {"tag": TAG, "base": BASE, "model": MODEL, "run": RUN,
           "tarih": time.strftime("%Y-%m-%d %H:%M:%S"), "boyutlar": {}}
    for size in SIZES:
        nonce = f"{TAG}-{size}-{RUN}"
        prompt = govde(size, nonce)
        rA = cagri(prompt, 1)
        rB = cagri(prompt, 200)
        nonceC = f"{TAG}-{size}-{RUN}-C"
        promptC = govde(size, nonceC)
        rC = cagri(promptC, 200)
        p_tok = (rA["usage"] or {}).get("prompt_tokens")
        cB = (rB["usage"] or {}).get("completion_tokens")
        pC = (rC["usage"] or {}).get("prompt_tokens")
        cC = (rC["usage"] or {}).get("completion_tokens")
        prefill_s = round(p_tok / rA["wall"], 1) if p_tok else None
        decodeB = round(cB / rB["wall"], 1) if cB and rB["wall"] else None
        decodeC = round(cC / rC["wall"], 1) if cC and rC["wall"] else None
        res["boyutlar"][str(size)] = {
            "prompt_tokens": p_tok,
            "A_cold_1tok": {"wall": rA["wall"], "ttft": rA["ttft"], "usage": rA["usage"], "finish": rA["finish"]},
            "prefill_tok_s": prefill_s,
            "B_sicak_200": {"wall": rB["wall"], "ttft": rB["ttft"], "comp": cB, "decode_tok_s": decodeB,
                            "text": rB["text"][:200], "finish": rB["finish"]},
            "C_soguk_200": {"wall": rC["wall"], "ttft": rC["ttft"], "prompt_tokens": pC, "comp": cC,
                            "decode_tok_s": decodeC, "text": rC["text"][:200], "finish": rC["finish"]},
            "igne_B": ("DOGRU" if nonce in rB["text"] else "YOK"),
            "igne_C": ("DOGRU" if nonceC in rC["text"] else "YOK"),
        }
        b = res["boyutlar"][str(size)]
        print(f"[{TAG}] size={size} prompt_tok={p_tok} prefill={prefill_s} tok/s (A wall {rA['wall']}s) "
              f"| B warm wall={rB['wall']}s comp={cB} dec={decodeB} | C cold wall={rC['wall']}s comp={cC} dec={decodeC} "
              f"| igne B={b['igne_B']} C={b['igne_C']}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("yazildi:", OUT)


if __name__ == "__main__":
    ana()
