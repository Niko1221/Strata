import json, random, time, urllib.request
URL = "http://127.0.0.1:8080/v1/chat/completions"
def ask(label, content, max_tokens, extra=None):
    body = {"model": "qwen4-35b-a3b-ultra", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "stream": False}
    if extra: body.update(extra)
    t = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as r: d = json.load(r)
    except Exception as e:
        print(f"== {label}: ERROR {e!r}"); return
    dt = time.time() - t
    msg = d["choices"][0]["message"]
    print(f"== {label}: wall {dt:.1f}s")
    print("   usage:", json.dumps(d.get("usage")))
    print("   timings:", json.dumps(d.get("timings")))
    print("   reasoning chars:", len(msg.get("reasoning_content") or ""), "| answer:", (msg.get("content") or "")[:200].replace("\n", " "))
rng = random.Random(time.time_ns())
W = "alpha river stone cloud ember maple orbit quartz lantern meadow copper violet harbor signal thistle canyon marble falcon ripple summit velvet anchor breeze cinder dune echo fable glacier hollow island jasper kettle lagoon mirror nectar opal prairie quill reef saddle timber umbra valley willow yarrow zephyr".split()
def long_text(n): return " ".join(rng.choice(W) + str(rng.randrange(1000)) for _ in range(n))
Q = "Explain what a hash map is in three sentences."
ask("short, thinking default", Q, 400)
ask("short, thinking off", Q, 400, {"enable_thinking": False})
ask("long ~fresh, thinking default", "tag " + str(rng.randrange(10**9)) + "\n" + long_text(9000) + "\n\nReply with the single word OK.", 64)
ask("long ~fresh, thinking off", "tag " + str(rng.randrange(10**9)) + "\n" + long_text(9000) + "\n\nReply with the single word OK.", 64, {"enable_thinking": False})
