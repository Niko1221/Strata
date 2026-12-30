"""Compare two Strata set-ups on one machine: python bench.py OUT.json ROUNDS PYTHON NAME=SERVER_DIR=CONFIG.json NAME=SERVER_DIR=CONFIG.json
The order of the two is swapped every round. Every round starts each server afresh, warms it up, then measures:
reading   new text of about 1.2K, 4.8K, 8K and 32K tokens, twice each, 8 tokens out, thinking off
writing   six fixed questions, up to 300 tokens out, thinking on, the server's default sampling with a fixed seed
All requests stream. prompt/ttft and (out-1)/(time after the first token) are measured by this client; "engine" is the engine's own timing block."""
import json, random, subprocess, sys, time, urllib.request
from pathlib import Path
W = "depot crates ledger inspector copper linen barley harbour wagon tally manifest".split()
Q = {"advice": "I sleep badly before early shifts and drink a lot of coffee to cope. Give me a realistic two-week plan to fix this.",
     "cpp": "This C++ audio callback sometimes clicks: void process(float* out, int n) { std::lock_guard<std::mutex> g(m); for (int i = 0; i < n; ++i) out[i] = voices.empty() ? 0.f : voices[0].next() * gain; } The UI thread changes gain and voices under the same mutex. Find the causes and rewrite it safely.",
     "japanese": "イラストの「厚塗り」と「アニメ塗り」の違いを調べています。Explain both in English for an intermediate digital illustrator, translate the key Japanese terms (下塗り, 乗算, 環境光, 境界ぼかし), and give a practice plan for soft skin shading.",
     "debug": "My Python script reads a 3 GB log with open(path).readlines(), groups lines by request id in a dict and runs out of memory. Rewrite it to stream, keep only what is needed, and explain how to test it.",
     "choose": "I have an RTX 3090 and an RTX 5070 in one PC and want to run a language model and paint in a graphics app at the same time. Advise me on how to split the work, with trade-offs.",
     "sql": "Tables orders(id, customer_id, created_at, total) and refunds(order_id, amount, created_at). Write a PostgreSQL query for monthly net revenue per customer cohort, and explain the edge cases."}
def doc(seed, toks):
    r = random.Random(seed); return "\n".join(f"Line {i}: " + " ".join(r.choice(W) for _ in range(9)) + f" {r.randint(0, 99999)}." for i in range(int(toks / 23.4)))
def ask(port, model, text, n, **kw):
    b = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": n, "stream": True, "stream_options": {"include_usage": True}, **kw}
    t0 = time.time(); first = None; u = {}; tm = None
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600) as f:
        for raw in f:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s[5:].strip() == "[DONE]": continue
            e = json.loads(s[5:]); u = e.get("usage") or u; tm = e.get("timings") or tm
            for c in e.get("choices") or []:
                d = c.get("delta") or {}
                if first is None and (d.get("content") or d.get("reasoning_content")): first = time.time()
    t1 = time.time(); first = first or t1; p, o = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    return {"prompt": p, "reused": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "out": o, "ttft_s": round(first - t0, 3), "total_s": round(t1 - t0, 3),
            "read_tok_s": round(p / (first - t0), 1), "write_tok_s": round((o - 1) / (t1 - first), 1) if o > 1 and t1 > first else None, "engine": tm}
def smi():
    q = "index,memory.used,power.limit,temperature.gpu,utilization.gpu,pcie.link.gen.current,pcie.link.width.current"
    return subprocess.run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
def main():
    out, rounds, py = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; arms = [a.split("=", 2) for a in sys.argv[4:]]; R = {"started": time.strftime("%Y-%m-%d %H:%M"), "runs": []}
    off = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}
    for k in range(rounds):
        for name, tree, conf in (arms if k % 2 == 0 else arms[::-1]):
            c = json.loads(Path(conf).read_text("utf-8")); port, model = c["port"], c["model_name"]; run = {"round": k + 1, "name": name, "at": time.strftime("%H:%M:%S"), "gpu_idle": smi(), "requests": [], "error": None}
            log = open(out.parent / f"{name}-{k + 1}.server.log", "w"); t0 = time.time()
            p = subprocess.Popen([py, "-m", "serve.server", "--engine", "strata", "--config", conf, "--port", str(port)], cwd=tree, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    if p.poll() is not None or time.time() - t0 > 400: raise RuntimeError("server did not start")
                    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3).read(); break
                    except OSError: time.sleep(1)
                run["load_s"] = round(time.time() - t0)
                ask(port, model, "Say hello and name three rivers.", 300, seed=1, reasoning_effort="high"); ask(port, model, doc(77, 6000), 8, **off)
                for i, n in enumerate((1200, 4804, 8192, 32768) * 2): run["requests"].append({"test": f"read {n}", **ask(port, model, doc(9000 + 100 * k + i, n) + "\n\nName the main topic in one word.", 8, **off)})
                for i, (q, text) in enumerate(Q.items()): run["requests"].append({"test": "write", "question": q, **ask(port, model, text, 300, seed=700 + i, reasoning_effort="high")})
                run["gpu_end"] = smi()
            except Exception as e: run["error"] = repr(e)[:300]
            finally: subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True); p.wait(60); time.sleep(4)
            el = Path(c["log"]); (out.parent / f"{name}-{k + 1}.engine.log").write_bytes(el.read_bytes() if el.exists() else b"")
            R["runs"].append(run); out.write_text(json.dumps(R, indent=1), encoding="utf-8")
            print(run["at"], k + 1, name, run["error"] or {t: [x["write_tok_s" if t == "write" else "read_tok_s"] for x in run["requests"] if x["test"] == t] for t in dict.fromkeys(x["test"] for x in run["requests"])}, flush=True)
if __name__ == "__main__": main()
