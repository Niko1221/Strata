# usage: bench.py <block> <engine log>. Same seeds in every block, temperature 0; one JSON line per request.
import hashlib, json, os, random, re, sys, urllib.request
block, elog = sys.argv[1], sys.argv[2]
words = "river stone copper window garden engine lantern bridge harbor meadow signal anchor forest ledger violet ember".split()
def prompt(seed, n):
    r = random.Random(seed)
    lines = [f"Entry {seed}-{i}: {' '.join(r.choice(words) for _ in range(8))} {r.randrange(10**6)}." for i in range(n)]
    return "\n".join(lines) + "\n\nSummarize the log above in two sentences."
def one(content, max_tokens):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["STRATA_KEY"]})
    return json.load(urllib.request.urlopen(req, timeout=900))
one("Say hello.", 16); one(prompt(1, 150), 8)   # warm-up, not recorded
for size, lines, reps in (("4k", 150, 3), ("19k", 700, 3), ("65k", 2400, 1)):
    for rep in range(reps):
        off = os.path.getsize(elog)
        d = one(prompt(lines * 10 + rep, lines), 128)
        with open(elog, "rb") as f:
            f.seek(off); new = f.read().decode(errors="replace")
        pauses = [int(x) for x in re.findall(r"graphics driver paused the GPU for (\d+) ms(?= during)", new)]
        t = d["timings"]
        text = json.dumps(d["choices"][0]["message"], sort_keys=True)
        print(json.dumps({"block": block, "size": size, "rep": rep, "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n"),
                          "prompt_tok_s": round(t["prompt_per_second"], 1), "answer_n": t["predicted_n"],
                          "answer_tok_s": round(t["predicted_per_second"], 1), "gpu_pause_ms": sum(pauses),
                          "answer_sha": hashlib.sha256(text.encode()).hexdigest()[:12]}), flush=True)
