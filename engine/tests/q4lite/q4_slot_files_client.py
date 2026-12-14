#!/usr/bin/env python3
"""Slot files of `strata-q4-lite --serve` (SAVE / RESTORE, BSAVE / BRESTORE) against a real engine and model.  No tokenizer: prompts are token ids.

  python3 q4_slot_files_client.py --dir /tmp/slots --slots 2 -- /path/strata-q4-lite --model X.strata --ple-gguf P.gguf --max-ctx 32768 --kv int8

Checks, with greedy answers: a conversation written out, overwritten and read back goes on token for token like the one that stayed; in a batch slot, in slot 0 (with
the drafter when --mtp or --draft-model is given), in the other slot, while another slot is decoding (both answers unchanged), and after an engine restart.  Damaged files and wrong
slots are refused (SERR) and the engine goes on.  Prints one line per check and RESULT OK | FAILED (exit code 0 | 1).
"""
import argparse, os, queue, random, struct, subprocess, sys, threading


class Eng:
    def __init__(self, argv, log):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, encoding="utf-8")
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.info = self.until("INFO")
        self.until("READY")

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def line(self):
        l = self.q.get(timeout=600)
        if l is None:
            raise SystemExit("RESULT FAILED: the engine ended")
        return l

    def until(self, *heads):
        while True:
            l = self.line()
            if l.split(" ", 1)[0] in heads:
                return l

    def file(self, cmd):
        self.send(cmd)
        return self.until("SAVED", "RESTORED", "SERR", "ERR")

    def gen(self, ids, n=48, slot=None, keep=None):
        """Greedy -> (tokens, reused).  slot: a batch slot (BGEN), None: the single request (GEN).  keep: other slots' BT tokens seen meanwhile."""
        head = "GEN %d" % n if slot is None else "BGEN %d %d" % (slot, n)
        self.send("%s temperature=0 %s" % (head, ",".join(map(str, ids))))
        out, reused = [], 0
        while True:
            f = self.line().split()
            if f[0] == "T":
                out.append(int(f[1]))
            elif f[0] == "BT":
                (out if slot is not None and int(f[1]) == slot else keep).append(int(f[2]))
            elif f[0] == "RESUME":
                reused = int(f[1])
            elif f[0] == "ERR":
                raise SystemExit("RESULT FAILED: " + " ".join(f))
            elif (f[0] == "DONE" and slot is None) or (f[0] == "BDONE" and slot is not None and int(f[1]) == slot):
                return out, reused

    def quit(self):
        self.send("QUIT")
        self.p.wait(120)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--dir", required=True, help="where the slot files go (about 130 MB each at 6000 tokens)")
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=6000)
    ap.add_argument("--quick", action="store_true", help="only the round trip and the restart (another --kv)")
    ap.add_argument("engine", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = [x for i, x in enumerate(a.engine) if i or x != "--"]
    argv = cmd[:1] + ["--serve"] + cmd[1:] + (["--parallel", str(a.slots)] if a.slots > 1 else [])
    os.makedirs(a.dir, exist_ok=True)
    log = open(os.path.join(a.dir, "engine.log"), "w")
    path = lambda name: os.path.abspath(os.path.join(a.dir, name))
    bad = []

    def check(what, ok, more=""):
        print(("ok     " if ok else "FAILED ") + what + (": " + str(more) if more != "" else ""), flush=True)
        if not ok:
            bad.append(what)

    rng = random.Random(7)
    words = [rng.randrange(1000, 60000) for _ in range(400)]
    text = lambda n: [words[rng.randrange(400)] for _ in range(n)]
    talk, turn, other = text(a.tokens), text(300), text(a.tokens // 2)
    batch = a.slots > 1
    save = lambda k, f: ("BSAVE %d %s" % (k, path(f))) if batch else "SAVE " + path(f)
    load = lambda k, f: ("BRESTORE %d %s" % (k, path(f))) if batch else "RESTORE " + path(f)

    e = Eng(argv, log)
    check("INFO says slot_files=1", "slot_files=1" in e.info)
    ref = {}
    for k in ([a.slots - 1] if batch else []) + [0]:
        slot = k if k else None                                          # slot 0: the single request (with the drafter)
        for length in range(48, 64):                                     # a DFlash2 answer cut inside a window leaves tokens `turn` does not go on from: another length
            first, _ = e.gen(talk, length, slot=slot)
            r = e.file(save(k, "s%d.slot" % k))
            nxt = talk + first + turn
            want, kept = e.gen(nxt, slot=slot)
            if kept or not r.startswith("SAVED"):
                break
        check("slot %d saved" % k, r.startswith("SAVED"), r)
        e.gen(other, slot=slot)
        r = e.file(load(k, "s%d.slot" % k))
        check("slot %d restored" % k, r.startswith("RESTORED"), r)
        got, reused = e.gen(nxt, slot=slot)
        check("slot %d goes on token for token" % k, got == want and reused == kept >= len(talk), "reused %d of %d" % (reused, len(nxt)))
        ref[k] = (nxt, want, kept)
    # an answer that ends inside an accepted draft window: the engine holds tokens after the last one sent, and they belong to the file
    ended = []
    for n in range(33, 45):
        out, _ = e.gen(other, n)
        r = e.file(save(0, "end.slot"))
        ended.append("%d:%s" % (n, "ok" if r.startswith("SAVED") and len(out) == n else r))
    check("an answer of any length can be saved", all(x.endswith(":ok") for x in ended), " ".join(x for x in ended if not x.endswith(":ok")))
    if batch and not a.quick:
        k = a.slots - 1
        r = e.file(load(0, "s%d.slot" % k))
        got, reused = e.gen(ref[k][0])
        check("slot %d's file goes on in slot 0" % k, r.startswith("RESTORED") and got[:16] == ref[k][1][:16] and reused == ref[k][2], "reused %d" % reused)
        # another slot decodes meanwhile: the save and the restore happen between its steps and change neither answer
        alone, _ = e.gen(other, 200, slot=k)
        e.send("BGEN %d 200 temperature=0 %s" % (k, ",".join(map(str, other))))
        beside = [int(e.until("T").split()[1])]
        e.until("BADM")
        done = []

        def step(want_heads):
            while True:
                f = e.line().split()
                if f[0] == "BT":
                    beside.append(int(f[2]))
                elif f[0] == "BDONE":
                    done.append(f)
                elif f[0] in want_heads:
                    return " ".join(f)

        e.send(load(0, "s0.slot"))
        r1 = step(("RESTORED", "SERR"))
        e.send(save(0, "again.slot"))
        r2 = step(("SAVED", "SERR"))
        e.send(save(k, "busy.slot"))
        r3 = step(("SAVED", "SERR"))
        check("the other slot was still decoding", not done, "%d tokens so far" % len(beside))
        check("a busy slot is refused", r3.startswith("SERR invalid") and not os.path.exists(path("busy.slot")), r3)
        while not done:
            f = e.line().split()
            if f[0] == "BT":
                beside.append(int(f[2]))
            elif f[0] == "BDONE":
                done.append(f)
        check("restore and save beside a decoding slot", r1.startswith("RESTORED") and r2.startswith("SAVED"), r1 + " | " + r2)
        check("the decoding slot's answer is unchanged", beside == alone, "%d tokens" % len(beside))
        same = open(path("again.slot"), "rb").read() == open(path("s0.slot"), "rb").read()
        check("a restored slot written out again gives the same file", same)
        got, reused = e.gen(ref[0][0])
        check("the slot restored meanwhile goes on token for token", got == ref[0][1] and reused == ref[0][2], "reused %d" % reused)
        for c in ("BSAVE %d %s" % (a.slots + 3, path("x.slot")), "BSAVE -1 " + path("x.slot"), "BSAVE 0"):
            r = e.file(c)
            check("refused: " + " ".join(c.split()[:2]), r.startswith("SERR invalid"), r)
    if not a.quick:
        good = open(path("s0.slot"), "rb").read()
        sig = struct.unpack_from("<I", good, 12)[0]
        at_n = 16 + sig
        n = struct.unpack_from("<i", good, at_n)[0]
        at_reg = at_n + 4 + 4 * n + 8 + 8
        put = lambda at, fmt, v: good[:at] + struct.pack(fmt, v) + good[at + struct.calcsize(fmt):]
        for name, data in {"empty": b"", "cut in half": good[:len(good) // 2], "no end mark": good[:-8], "another magic": b"X" + good[1:],
                           "another version": put(8, "<I", 99), "a huge signature": put(12, "<I", 0xffffffff), "another model": good[:20] + b"Z" + good[21:],
                           "no tokens": put(at_n, "<i", 0), "a huge token count": put(at_n, "<i", 0x7fffffff), "a negative token": put(at_n + 4, "<i", -5),
                           "a huge part count": put(at_reg, "<I", 0xffffffff), "a part of another size": put(at_reg + 4, "<Q", 1 << 60)}.items():
            with open(path("bad.slot"), "wb") as f:
                f.write(data)
            r = e.file(load(0, "bad.slot"))
            check("refused: " + name, r.startswith("SERR"), r[:110])
        r = e.file(load(0, "missing.slot"))
        check("refused: a missing file", r.startswith("SERR invalid"), r[:110])
        r = e.file(save(0, "none.slot"))
        check("refused: an empty slot", r.startswith("SERR invalid"), r[:110])
        got, reused = e.gen(ref[0][0])
        check("after the refusals the engine reads the prompt again, same answer", reused == 0 and got[:16] == ref[0][1][:16])
        r = e.file(save(0, os.path.join("nowhere", "x.slot")))
        check("refused: a folder that does not exist", r.startswith("SERR storage"), r[:110])
        check("no temporary file is left", not [f for f in os.listdir(a.dir) if f.endswith(".part")])
    e.quit()
    e = Eng(argv, log)
    r = e.file(load(0, "s0.slot"))
    got, reused = e.gen(ref[0][0])
    check("after a restart the file goes on token for token", r.startswith("RESTORED") and got == ref[0][1] and reused == ref[0][2], "reused %d" % reused)
    e.quit()
    print("RESULT", "FAILED: %d" % len(bad) if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
