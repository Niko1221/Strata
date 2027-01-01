#!/usr/bin/env python3
"""107 Control penceresi bataryasi: 10 kisa soru + arac cagrisi + gorsel + ozet.
Kullanim: python3 gate107.py --etiket A --out /root/gate107-A.json
          [--base http://127.0.0.1:18080/v1] [--model qwen4-35b-a3b-q4km] [--gorsel 0]
"""
import argparse, base64, json, re, statistics, struct, time, urllib.request, zlib

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

SORULAR = [
    ("2 + 2 kactir? Yalniz sayiyi yaz.", lambda t, r: t.strip() == "4"),
    ("Fransa'nin baskenti neresidir? Tek kelime.", lambda t, r: "paris" in t.lower()),
    ("Turkiye Cumhuriyeti'nin baskenti neresidir? Tek kelime.", lambda t, r: "ankara" in t.lower()),
    ("12'den kucuk asal sayilari virgulle sirayla yaz.", lambda t, r: set(re.findall(r"\d+", t)) - {"12"} == {"2", "3", "5", "7", "11"}),
    ("12'nin karesi kactir? Yalniz sayiyi yaz.", lambda t, r: "144" in re.findall(r"\d+", t.replace(".", ""))),
    ("Fotosentezi iki cumleyle, Turkce acikla.",
     lambda t, r: all(k in t.lower() for k in ("fotosentez", "bitki")) and ("oksijen" in t.lower()) and ("isik" in t.lower() or "gunes" in t.lower() or "güneş" in t.lower() or "ışık" in t.lower())),
    ("Su bilgiyi JSON olarak yaz: adi Ali, yasi 30. Yalniz JSON.", lambda t, r: json_ok(t)),
    ("1'den 10'a kadar sayilari yazdiran kisa bir Python kodu yaz. Yalniz kod.",
     lambda t, r: bool(re.search(r"range\(\s*1\s*,\s*1[01]\s*\)", t)) and "print" in t),
    ("7 ile 11'in carpimi kactir? Yalniz sayiyi yaz.", lambda t, r: "77" in re.findall(r"\d+", t)),
    ("Kisa bir Turkce paragraf yaz: 11 GB VRAM'li bir kartta 35B'lik bir dil modeli calistirmann iki zorlugunu anlat.",
     lambda t, r: len(t) > 80 and ("bellek" in t.lower() or "vram" in t.lower()) and any(k in t.lower() for k in ("hız", "gecikme", "token", "sığdır", "kuantal", "bağlam", "context"))),
]


def json_ok(t):
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return False
    try:
        d = json.loads(m.group(0))
    except Exception:
        return False
    vals = {str(k).lower(): v for k, v in d.items()}
    return (vals.get("ad") or vals.get("adi") or vals.get("name")) == "Ali" and str(vals.get("yas") or vals.get("yasi") or vals.get("yaş") or vals.get("age")) == "30"


def cagri(base, model, messages, max_tokens, tools=None, timeout=600):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
        body.pop("chat_template_kwargs", None)
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time(); first = None; parcalar = []; usage = {}; finish = None; arac = None
    with urllib.request.urlopen(req, timeout=timeout) as f:
        for raw in f:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            veri = s[5:].strip()
            if veri == "[DONE]":
                break
            d = json.loads(veri)
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if first is None:
                        first = time.time() - t0
                    parcalar.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    arac = arac if isinstance(arac, dict) else {}
                    a = arac.setdefault(i, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        a["id"] = tc["id"]
                    f0 = tc.get("function") or {}
                    if f0.get("name"):
                        a["function"]["name"] += f0["name"]
                    if f0.get("arguments"):
                        a["function"]["arguments"] += f0["arguments"]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    wall = time.time() - t0
    ct = usage.get("completion_tokens") or 0
    return {"text": "".join(parcalar), "ttft": round(first or wall, 3), "wall": round(wall, 3),
            "completion_tokens": ct, "tok_s": round(ct / wall, 2) if wall > 0 and ct else None,
            "finish": finish, "tool_calls": list(arac.values()) if isinstance(arac, dict) else None, "usage": usage}


def kucuk_png(kirmizi=True):
    w = h = 8
    satir = b"\x00" + bytes([220, 30, 30] * w if kirmizi else [30, 30, 220] * w)
    raw = satir * h

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiket", default="?")
    ap.add_argument("--base", default="http://127.0.0.1:18080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-q4km")
    ap.add_argument("--out", default="/root/gate107.json")
    ap.add_argument("--gorsel", type=int, default=1)
    a = ap.parse_args()

    sonuc = {"etiket": a.etiket, "base": a.base, "model": a.model, "tarih": time.strftime("%Y-%m-%d %H:%M:%S"), "kosular": []}
    for i, (soru, kontrol) in enumerate(SORULAR, 1):
        c = cagri(a.base, a.model, [{"role": "user", "content": soru}], 512)
        c.update({"id": i, "ok": bool(kontrol(c["text"], c)), "cjk": bool(CJK.search(c["text"]))})
        sonuc["kosular"].append(c)
        print(f"{i:2d} ok={c['ok']} {c['wall']:6.2f}s ct={c['completion_tokens']:4d} {c['tok_s']} tok/s | {c['text'][:70]!r}", flush=True)

    # arac cagrisi
    araclar = [{"type": "function", "function": {"name": "get_weather", "description": "Bir sehrin hava durumunu dondurur.",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    try:
        t = cagri(a.base, a.model, [{"role": "user", "content": "Istanbul'da hava nasil? get_weather aracini kullan."}], 256, tools=araclar)
        args = ""
        ad = None
        if t.get("tool_calls"):
            f0 = t["tool_calls"][0].get("function") or {}
            ad = f0.get("name"); args = f0.get("arguments") or ""
        t["ok"] = (t.get("finish") == "tool_calls") and ad == "get_weather" and ("stanbul" in args)
        t["arac_adi"] = ad; t["arac_args"] = args
    except Exception as e:
        t = {"ok": False, "hata": f"{type(e).__name__}: {e}"}
    sonuc["arac"] = t
    print("ARAC ok=", t.get("ok"), t.get("arac_adi"), (t.get("arac_args") or t.get("hata", ""))[:90], flush=True)

    if a.gorsel:
        try:
            b64 = base64.b64encode(kucuk_png(True)).decode()
            msg = [{"role": "user", "content": [{"type": "text", "text": "Bu gorselin baskin rengi nedir? Tek kelime."},
                                                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]
            v = cagri(a.base, a.model, msg, 256)
            v["ok"] = any(k in v["text"].lower() for k in ("kirmizi", "kırmızı", "red"))
        except Exception as e:
            v = {"ok": False, "hata": f"{type(e).__name__}: {e}"}
        sonuc["gorsel"] = v
        print("GORSEL ok=", v.get("ok"), (v.get("text") or v.get("hata", ""))[:70], flush=True)

    k = sonuc["kosular"]
    sonuc["ozet"] = {"dogru": sum(1 for x in k if x["ok"]), "toplam": len(k),
                     "cjk": sum(1 for x in k if x["cjk"]),
                     "medyan_tok_s": round(statistics.median([x["tok_s"] for x in k if x["tok_s"] and x["completion_tokens"] >= 32]), 2),
                     "medyan_tok_s_tum": round(statistics.median([x["tok_s"] for x in k if x["tok_s"]]), 2),
                     "tok_s_uzun_kosu": [x["tok_s"] for x in k if x["completion_tokens"] >= 32],
                     "medyan_wall": round(statistics.median([x["wall"] for x in k]), 3),
                     "toplam_completion_tokens": sum(x["completion_tokens"] for x in k),
                     "medyan_ct": statistics.median([x["completion_tokens"] for x in k]),
                     "arac_ok": bool(sonuc.get("arac", {}).get("ok")),
                     "gorsel_ok": sonuc.get("gorsel", {}).get("ok") if a.gorsel else None}
    json.dump(sonuc, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("OZET", json.dumps(sonuc["ozet"], ensure_ascii=False), "->", a.out)


if __name__ == "__main__":
    main()
