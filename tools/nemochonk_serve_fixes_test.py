#!/usr/bin/env python3
# serve_fixes_test.py <ncx> <pack> <prompts.json>: ncx serve line protocol checks of the review fixes
#  1 bad token ids -> ERR bad_token (no engine crash, next request still works)
#  2 STOP targets the GEN it follows: GEN A(long) + STOP + GEN B queued back to back -> A "stopped", B is NOT cancelled and runs to its length
#  3 QUIT exits 0 without crash/hang
import json, subprocess, sys, time, threading, queue

ncx, pack, prompts = sys.argv[1:4]
P = json.load(open(prompts))
ids = ",".join(str(t) for t in P[0]["ids"][:40])
p = subprocess.Popen([ncx, "serve", "--model", pack, "--ctx", "4096"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
out = queue.Queue()
threading.Thread(target=lambda: [out.put(l.rstrip("\n")) for l in p.stdout] or out.put(None), daemon=True).start()


def send(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def until(prefix, to=120):
    lines = []
    t0 = time.time()
    while time.time() - t0 < to:
        try:
            l = out.get(timeout=1)
        except queue.Empty:
            continue
        if l is None:
            raise SystemExit("engine exited early: %s" % lines[-3:])
        lines.append(l)
        if l.startswith(prefix):
            return l, lines
    raise SystemExit("timeout waiting for %s" % prefix)


until("READY")
ok = True


def check(name, cond, info=""):
    global ok
    ok = ok and cond
    print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, info))


send("GEN 8 262144,5,6")
l, _ = until("ERR")
check("id == VOCAB -> ERR bad_token", l == "ERR bad_token", l)
send("GEN 8 -3,5,6")
l, _ = until("ERR")
check("negative id -> ERR bad_token", l == "ERR bad_token", l)
send("GEN 8 99999999999,5")
l, _ = until("ERR")
check("huge id -> ERR bad_token", l == "ERR bad_token", l)
send("GEN 6 " + ids)
l, _ = until("DONE")
check("valid request after the errors still runs", l.split()[1] == "6", l)

send("GEN 400 " + ids)
send("STOP")
send("GEN 5 " + ids)
a, _ = until("DONE")
b, _ = until("DONE")
check("STOP cancels the GEN it follows", a.split()[5] == "stopped", a)
check("a GEN queued after the STOP is not cancelled", b.split()[1] == "5" and b.split()[5] != "stopped", b)

send("GEN 3 " + ids)
until("DONE")
send("QUIT")
try:
    rc = p.wait(timeout=30)
except subprocess.TimeoutExpired:
    rc = None
check("QUIT exits cleanly", rc == 0, "rc=%s" % rc)
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
