import json, random, time, urllib.request

random.seed(42)
VOCAB = "data model expert router attention layer kernel quantize cache memory token batch pipeline server latency throughput gpu cpu tensor matrix".split()
URL = "http://127.0.0.1:8082/v1/chat/completions"


def make_filler(target_chars=1_200_000):
    parts = []
    n = 0
    while n < target_chars:
        s = " ".join(random.choice(VOCAB) for _ in range(12)) + ". "
        parts.append(s)
        n += len(s) + 1
    return " ".join(parts)


def ask(prompt, max_tokens, tag):
    payload = json.dumps(
        {
            "model": "strata",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
        }
    ).encode()
    req = urllib.request.Request(
        URL, data=payload, headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3000) as r:
        data = json.loads(r.read())
    wall = time.time() - t0
    usage = data.get("usage", {})
    t = data.get("timings", {})
    msg = data["choices"][0]["message"]
    out = {
        "tag": tag,
        "wall_s": round(wall, 1),
        "prompt_tokens": usage.get("prompt_tokens", t.get("prompt_n")),
        "completion_tokens": usage.get("completion_tokens", t.get("predicted_n")),
        "finish_reason": data["choices"][0].get("finish_reason"),
        "answer": (msg.get("content") or "").strip()[:160],
        "prompt_per_second": t.get("prompt_per_second"),
        "predicted_per_second": t.get("predicted_per_second"),
        "prompt_ms": t.get("prompt_ms"),
        "predicted_ms": t.get("predicted_ms"),
        "draft_n": t.get("draft_n"),
        "draft_n_accepted": t.get("draft_n_accepted"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
    }
    print(json.dumps(out), flush=True)


def run_with_retry(prompt, max_tokens, tag):
    deadline = time.time() + 5400
    while time.time() < deadline:
        try:
            ask(prompt, max_tokens, tag)
            return
        except Exception as e:
            print(f"{tag} error: {e}; retrying in 15s", flush=True)
            time.sleep(15)
    print(f"{tag}: deadline exceeded", flush=True)


filler = make_filler()
print(f"filler chars: {len(filler)}", flush=True)

# A: speed/comparability at 200k+ depth (fresh prompt, no cache hit)
prompt_a = (
    "Read the following reference notes carefully, then answer with exactly: OK. NOTES:\n"
    + filler
)
run_with_retry(prompt_a, 512, "200k-speed")

# B: needle recall at depth
CODE = "ZULU-7741"
needle = f"The secret code for this session is {CODE}. "
pos = len(filler) // 2
prompt_b = (
    "Read the following reference notes carefully. Somewhere in the notes "
    "there is a secret code. Answer with exactly the secret code, nothing else. NOTES:\n"
    + filler[:pos]
    + needle
    + filler[pos:]
)
run_with_retry(prompt_b, 512, "200k-needle")

# C: sustained decode at depth (long-form output, ~500+ tokens)
prompt_c = (
    "Using the following reference notes as inspiration, write a detailed "
    "technical document of at least 400 words. NOTES:\n" + filler
)
run_with_retry(prompt_c, 700, "200k-decode")

print("done", flush=True)
