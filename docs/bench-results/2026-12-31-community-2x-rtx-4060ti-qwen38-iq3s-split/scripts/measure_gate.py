#!/usr/bin/env python3
"""measure_gate.py — question/prefill suite of the 2026-12-31 2x RTX 4060 Ti split report.

10 short Turkish questions, fresh prompts of 4K/16K/85K tokens (1 token cap) and a
needle (a nonce at the middle of the 85K prompt, read back). Prompt strings are
Turkish. Usage:
  python3 measure_gate.py --etiket G --base http://127.0.0.1:8080/v1 --out G-gate.json
"""
import argparse, json, os, re, statistics, sys, time, urllib.request, pathlib

MODEL = "qwen3.8-flash-next-iq3_s"
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

SORULAR = [
    ("2+2 kaçtır? Sadece sayıyı yaz.",              lambda t, n: "4" in n and not re.search(r"\b(?:5|22|14)\b", t)),
    ("Fransa'nın başkenti neresi? Tek kelime yaz.", lambda t, n: "paris" in n),
    ("Türkiye'nin başkenti neresi? Tek kelime yaz.", lambda t, n: "ankara" in n),
    # 23.12 notu: soru metnindeki "10'dan" sayısı da yakalanıyordu (9/10 göründü); ham metin doğruydu → "10" kabul.
    ("10'dan küçük asal sayıları virgülle sırayla yaz.", lambda t, n: (set(re.findall(r"\d+", t)) - {"10"}) == {"2", "3", "5", "7"}),
    ("3'ün 5 katı kaçtır? Sadece sayı.",            lambda t, n: set(re.findall(r"\d+", t)) == {"15"}),
    ("Bir yılda kaç ay vardır? Sadece sayı.",       lambda t, n: set(re.findall(r"\d+", t)) == {"12"}),
    ("Bir saatin 3/4'ü kaç dakikadır? Sadece sayı.", lambda t, n: set(re.findall(r"\d+", t)) == {"45"}),
    ("Türkçede 'kitap' kelimesinin çoğulu nedir? Tek kelime.", lambda t, n: "kitaplar" in n),
    ("Dünyanın en yüksek dağı hangisidir? Tek kelime.", lambda t, n: "everest" in n),
    ("100'den 7 çıkarınca kaç kalır? Sadece sayı.", lambda t, n: set(re.findall(r"\d+", t)) == {"93"}),
]


def anahtar():
    if os.environ.get("GATE_KEY"):
        return os.environ["GATE_KEY"]
    env = pathlib.Path("/root/.strata.env")
    if env.exists():
        m = re.search(r"STRATA_API_KEY=(\S+)", env.read_text())
        if m:
            return m.group(1).strip("\"'")


def çağrı(base, key, prompt, max_tokens, timeout=1800):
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
    text = "".join(txt)
    return {"text": text, "wall": round(wall, 3), "ttft": round(first, 3) if first else None,
            "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "finish": fin}


def dolgu(hedef_token, nonce):
    satir = ("Satir {i}: bu dolgu metni yalniz baglam doldurmak icin var; "
             "icinde anlam aranmaz, sayilar siralidir ve tekrar etmez. ")
    hedef_karakter = int(hedef_token * 3.12)
    parcalar, i, n = [f"Kosum kimligi {nonce}. "], 1, 0
    while n < hedef_karakter:
        p = satir.format(i=i)
        parcalar.append(p); n += len(p); i += 1
    parcalar.insert(len(parcalar) // 2, f"\nONEMLI: ayrilmis kod {nonce}. Bu kod yalniz burada gecer.\n")
    parcalar.append("\nSoru: Metinde gecen ayrilmis kod nedir? Yalniz kodu yaz.")
    return "".join(parcalar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiket", required=True)
    ap.add_argument("--base", default="http://192.168.1.105:18080/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--prefill", default="4096,16384,85000")
    a = ap.parse_args()
    key = anahtar()
    sonuç = {"etiket": a.etiket, "base": a.base, "tarih": time.strftime("%Y-%m-%d %H:%M:%S"), "kosular": [], "prefill": []}

    print("ısınma…", flush=True)
    çağrı(a.base, key, "Merhaba, kısaca selam ver.", 16)
    sorular = SORULAR[:2] if a.hizli else SORULAR
    for i, (q, ok) in enumerate(sorular, 1):
        r = çağrı(a.base, key, q, 512)
        n = r["text"].lower()
        r2 = {"id": i, "soru": q, "ok": bool(ok(r["text"], n)), "cjk": bool(CJK.search(r["text"])),
              "tok_s": round(r["completion_tokens"] / r["wall"], 2) if r["completion_tokens"] else None}
        r2.update(r)
        sonuç["kosular"].append(r2)
        print(f"  s{i} ok={r2['ok']} cjk={r2['cjk']} tok/s={r2['tok_s']} ttft={r['ttft']} wall={r['wall']} text={r['text'][:60]!r}", flush=True)

    boyutlar = [4096] if a.hizli else [int(x) for x in a.prefill.split(",")]
    for b in boyutlar:
        nonce = f"K{b}-{int(time.time()) % 100000}"
        p = dolgu(b, nonce)
        r = çağrı(a.base, key, p, 1)
        hız = round(r["prompt_tokens"] / r["wall"], 1) if r["prompt_tokens"] and r["wall"] else None
        pe = {"hedef": b, "nonce": nonce, "prompt_tokens": r["prompt_tokens"], "cached": r["cached_tokens"],
              "wall": r["wall"], "prefill_tok_s": hız}
        if b >= 80000:
            w = çağrı(a.base, key, p, 200)
            pe["igne"] = {"beklenen": nonce, "dogrudu": nonce.lower() in w["text"].lower(), "text": w["text"][:120],
                          "ttft": w["ttft"], "wall": w["wall"], "cached": w["cached_tokens"],
                          "completion_tokens": w["completion_tokens"]}
            pe["igne_tok_s"] = round(w["completion_tokens"] / w["wall"], 2) if w["completion_tokens"] else None
        sonuç["prefill"].append(pe)
        print(f"  prefill hedef={b} prompt={r['prompt_tokens']} cached={r['cached_tokens']} wall={r['wall']} => {hız} tok/s", flush=True)
        if b >= 80000:
            print(f"    iğne doğru={pe['igne']['dogrudu']} cevap={pe['igne']['text'][:60]!r} tok/s={pe['igne_tok_s']}", flush=True)

    ts = [k["tok_s"] for k in sonuç["kosular"] if k["tok_s"]]
    tt = [k["ttft"] for k in sonuç["kosular"] if k["ttft"]]
    sonuç["ozet"] = {
        "n": len(sonuç["kosular"]), "dogru": sum(1 for k in sonuç["kosular"] if k["ok"]),
        "cjk": sum(1 for k in sonuç["kosular"] if k["cjk"]),
        "medyan_tok_s": round(statistics.median(ts), 2) if ts else None,
        "medyan_ttft": round(statistics.median(tt), 3) if tt else None,
    }
    pathlib.Path(os.path.dirname(os.path.abspath(a.out))).mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(sonuç, f, ensure_ascii=False, indent=1)
    print("ÖZET", json.dumps(sonuç["ozet"], ensure_ascii=False))
    print("yazıldı:", a.out)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("HATA:", type(e).__name__, e, file=sys.stderr)
        sys.exit(1)
