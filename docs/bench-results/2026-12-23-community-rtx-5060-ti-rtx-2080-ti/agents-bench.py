"""Total speed when agents keep working for a fixed time. Usage: python bench-both.py MAIN AUX [seconds]
MAIN agents use port 8080, AUX agents use port 8082 (the RTX 2080 Ti worker in mode "both")."""
import json, subprocess, sys, threading, time, urllib.request
main, aux = int(sys.argv[1]), int(sys.argv[2]); T = float(sys.argv[3]) if len(sys.argv) > 3 else 40
done, util, stop, t0 = [], [], threading.Event(), time.time()
def agent(i, port):
    k = 0
    while time.time() - t0 < T:
        rules = "\n".join(f"Agent {i} round {k} rule {j}: worker {j%7} may edit module_{j}.py and must keep function f_{j}(x) stable." for j in range(200)); k += 1
        b = {"model": "qwen4", "messages": [{"role": "user", "content": rules + "\nWrite a Python class implementing an LRU cache with tests."}], "max_tokens": 600, "temperature": 0.2, "ignore_eos": True, "cache_prompt": False}
        r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(r, timeout=300)); done.append((port, time.time() - t0, d["usage"]["completion_tokens"], (d.get("timings") or {}).get("predicted_per_second") or 0))
def watch():
    while not stop.is_set():
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        if time.time() - t0 < T: util.append([[float(x) for x in l.split(",")] for l in o.splitlines()])
        stop.wait(0.5)
w = threading.Thread(target=watch); w.start()
th = [threading.Thread(target=agent, args=(i, 8080 if i < main else 8082)) for i in range(main + aux)]; [x.start() for x in th]; [x.join() for x in th]
stop.set(); w.join(); total = 0; ports = {}
for port, n in ((8080, main), (8082, aux)):
    d = [x for x in done if x[0] == port]
    if d:
        v = sum(x[2] for x in d) / max(x[1] for x in d); total += v; ports[port] = {"agents": n, "tok_s": round(v, 1), "writing": round(sum(x[3] for x in d) / len(d), 1)}
        print(f"  port {port}: {n} agents, {len(d)} answers, {v:.1f} tok/s incl. prompts, {sum(x[3] for x in d)/len(d):.1f} tok/s per agent while writing")
print(f"MAIN={main} AUX={aux}: {total:.1f} tok/s total | " + " | ".join(f"GPU{i}: {sum(u[i][0] for u in util)/len(util):.0f}% {sum(u[i][1] for u in util)/len(util):.0f} W, max {max(u[i][1] for u in util):.0f} W {max(u[i][2] for u in util):.0f} C" for i in range(len(util[0]))))
if len(sys.argv) > 4:
    m = lambda i, k, f: round(f(u[i][k] for u in util), 1); avg = lambda g: (lambda x: sum(x) / len(x))(list(g))
    json.dump({"total": round(total, 1), "ports": ports, "gpus": [{"util": m(i, 0, avg), "power": m(i, 1, avg), "power_max": m(i, 1, max), "temp_max": m(i, 2, max)} for i in range(len(util[0]))]}, open(sys.argv[4], "w"))
