#!/usr/bin/env python3
"""Picture requests against `strata-q4-lite --serve --vision` (the Ling line protocol with `image=<path>` keys).  Needs `tokenizers` and the model's tokenizer.json (the tokenizer-hf folder).

  python3 q4_vision_client.py --tok tokenizer.json --image pic.png [--image pic2.png] [--ask "Describe the picture."] [--tokens-out FILE] -- /path/strata-q4-lite --serve --model X.strata --ple-gguf P.gguf
         --vision Vision.strata --max-ctx 8192

Checks (GATE-Q4-VISION lines): INFO says images=1; the picture request answers (IMG lines, T lines, DONE, no ERR) and prints the text; the same request again gives the same greedy tokens; a text request after it
gives the same tokens as the text request before it (the picture's M-RoPE table and cells do not leak); a request with a placeholder and no image= key is answered ERR image and the engine stays up.
--tokens-out writes the greedy token ids of every request (one JSON line each) for the comparison with another engine on the same ids.
"""
import argparse, json, subprocess, sys, threading, time, queue


class Eng:
    def __init__(self, argv, log):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "wb"), text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def line(self, timeout=1800):
        return self.q.get(timeout=timeout)

    def start(self):
        info = ""
        while True:
            l = self.line()
            if l is None:
                raise RuntimeError("engine ended before READY")
            if l.startswith("INFO"):
                info = l
            if l.startswith("READY"):
                return info

    def gen(self, ids, n, keys=""):
        t0 = time.time()
        self.send("GEN %d %s%s" % (n, (keys + " ") if keys else "", ",".join(map(str, ids))))
        toks, info, first = [], {"img": []}, None
        while True:
            l = self.line()
            if l is None:
                raise RuntimeError("engine ended")
            w = l.split()
            if w[0] == "T":
                if first is None:
                    first = time.time() - t0
                toks.append(int(w[1]))
            elif w[0] == "STAT":
                info["stat"] = dict(p.split("=", 1) for p in w[1:] if "=" in p)
            elif w[0] == "IMG":
                info["img"].append(int(w[2]))
            elif w[0] == "DONE":
                info["done"] = w[1:]
                info["ttft_s"] = first
                return toks, info
            elif w[0] == "ERR":
                info["err"] = l
                return toks, info


def vram():
    """MiB of the card in use (nvidia-smi; None where there is none)"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()
        return int(out[0])
    except Exception:
        pass
    try:   # AMD: rocm-smi prints "VRAM Total Used Memory (B): N"
        txt = subprocess.run(["rocm-smi", "--showmeminfo", "vram"], capture_output=True, text=True, timeout=30).stdout
        for ln in txt.splitlines():
            if "Used Memory" in ln:
                return int(ln.split(":")[-1].strip()) // (1024 * 1024)
    except Exception:
        pass
    return None


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", help="tokenizer.json (needs the tokenizers package)")
    ap.add_argument("--ids-json", help="prepared prompt ids instead of a tokenizer: {\"<prompt text>\": [ids]} for the prompts this client sends (see --dump-prompts); outputs stay ids")
    ap.add_argument("--dump-prompts", help="with --tok: write the ids of the prompts this client sends to this JSON file and exit (no engine)")
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--ask", default="Describe the picture in one sentence.")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--sve", action="append", default=[], help="strata-vision records of the same pictures (the reference reader's rows through the same engine path)")
    ap.add_argument("--expect-off", action="store_true", help="the picture reader must be OFF (a bad Vision file): INFO images=0, text works, a picture request is answered ERR image")
    ap.add_argument("--tokens-out")
    ap.add_argument("--log", default="vision_serve_stderr.log")
    a = ap.parse_args(argv[:i])
    if a.ids_json:
        prepared = json.load(open(a.ids_json))
        enc = lambda s: prepared[s]
        dec = lambda ids: "ids " + ",".join(map(str, ids[:40]))
    else:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tok)
        enc = lambda s: tk.encode(s, add_special_tokens=False).ids
        dec = lambda ids: tk.decode(ids)
    pic = "<|vision_start|><|image_pad|><|vision_end|>"
    def prompt(text, n_img):
        return "<|im_start|>user\n" + pic * n_img + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if a.dump_prompts:
        d = {}
        for t, n in (("What is the capital of France? Answer in one word.", 0), (a.ask, len(a.image))):
            s = prompt(t, n)
            d[s] = enc(s)
        json.dump(d, open(a.dump_prompts, "w"))
        print("wrote", a.dump_prompts)
        return
    eng = Eng(argv[i + 1:], a.log)
    info = eng.start()
    v0 = vram()
    print("VRAM after READY: %s MiB" % v0)
    ok = True
    def gate(name, good, detail=""):
        nonlocal ok
        ok = ok and good
        print("GATE-Q4-VISION %s: %s %s" % (name, "PASS" if good else "FAIL", detail))
    if a.expect_off:
        gate("INFO images=0", " images=0" in info, info[:160])
        text_ids = enc(prompt("What is the capital of France? Answer in one word.", 0))
        t1, i1 = eng.gen(text_ids, 16)
        gate("text still works", len(t1) > 0 and "err" not in i1, repr(dec(t1)))
        e, ie = eng.gen(enc(prompt(a.ask, len(a.image))), 4, " ".join("image=" + p for p in a.image))
        gate("picture request answers ERR image", "err" in ie and ie["err"].startswith("ERR image"), ie.get("err", ""))
        eng.send("QUIT")
        print("GATE-Q4-VISION %s" % ("ALL PASS" if ok else "FAILED"))
        sys.exit(0 if ok else 1)
    gate("INFO images=1", " images=1" in info, info[:160])
    out = []
    text_ids = enc(prompt("What is the capital of France? Answer in one word.", 0))
    t1, i1 = eng.gen(text_ids, 16)
    print("text:", repr(dec(t1)), i1.get("done"))
    out.append({"kind": "text1", "ids": t1})
    pic_ids = enc(prompt(a.ask, len(a.image)))
    keys = " ".join("image=" + p.replace("%", "%25").replace(" ", "%20") for p in a.image)
    p1, ip1 = eng.gen(pic_ids, a.n, keys)
    v1 = vram()
    print("VRAM after the first picture: %s MiB (added %s)" % (v1, (v1 - v0) if v0 is not None and v1 is not None else "?"))
    print("picture:", repr(dec(p1)), ip1.get("done"), "img tokens", ip1["img"], "ttft %.2f s" % (ip1.get("ttft_s") or -1))
    out.append({"kind": "picture1", "ids": p1, "prompt_tokens": int(ip1["done"][1]) if "done" in ip1 else None})
    gate("picture answers", "err" not in ip1 and len(p1) > 0, ip1.get("err", ""))
    p2, ip2 = eng.gen(pic_ids, a.n, keys)
    print("picture again: ttft %.2f s" % (ip2.get("ttft_s") or -1))
    gate("picture repeatable", p1 == p2)
    if a.sve:
        skeys = " ".join("image=" + p.replace("%", "%25").replace(" ", "%20") for p in a.sve)
        sv, isv = eng.gen(pic_ids, a.n, skeys)
        same = 0
        while same < min(len(sv), len(p1)) and sv[same] == p1[same]:
            same += 1
        print("reference rows:", repr(dec(sv)), "greedy tokens equal for the first %d of %d" % (same, len(p1)))
        out.append({"kind": "reference_rows", "ids": sv})
        gate("reference rows give the same tokens", sv == p1 or same >= 0.9 * len(p1), "first %d of %d equal" % (same, len(p1)))
    t2, i2 = eng.gen(text_ids, 16)
    out.append({"kind": "text2", "ids": t2})
    gate("text unchanged after a picture", t1 == t2, "" if t1 == t2 else "%s vs %s" % (t1, t2))
    e, ie = eng.gen(pic_ids, 4)
    gate("placeholder without image= is refused", "err" in ie and ie["err"].startswith("ERR image"), ie.get("err", ""))
    t3, i3 = eng.gen(text_ids, 16)
    gate("engine alive after the refusal", t3 == t1)
    eng.send("QUIT")
    if a.tokens_out:
        with open(a.tokens_out, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
    print("GATE-Q4-VISION %s" % ("ALL PASS" if ok else "FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
