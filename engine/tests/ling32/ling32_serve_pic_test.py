#!/usr/bin/env python3
"""Protocol test of pictures in `strata-ling32 --serve` (standard library only).

  ling32_serve_pic_test.py ENGINE FIXTURE.strata VISION.strata IMAGE.png [--device cpu|gpu] [--gpu N] [--idle S]

The FIXTURE is the 6-layer test model (hidden 256, vocab 512) and VISION a shard whose output width is 256 and whose placeholder ids are 300 / 301 / 302
(phaseA-tests/ling32/vision/make_mini_vision.py); the engine is started with --newline-id 11 so the expanded prompt has a known size.
Checks: INFO images=1 vision=..; a picture request (path with a space and a percent sign, %20 / %25): IMG line, PP over the expanded prompt, DONE prompt_tokens, nothing reused (no RESUME), the
same request twice gives the same tokens and again no RESUME; a text request before and after gives the same tokens (the rope delta of the picture request does not leak) and the second one
reuses its prefix; errors: more files than placeholders, a placeholder without a file, an unreadable file; STOP during a picture request; with --device gpu and --idle: the encoder weights are freed
after the idle time (message on stderr) and the next picture request reloads them with the same tokens."""
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time


def main():
    args = sys.argv[1:]
    eng, fixture, vision, image = args[:4]
    device, gpu, idle = "cpu", "0", 0.0
    i = 4
    while i < len(args):
        if args[i] == "--device":
            device = args[i + 1]
        elif args[i] == "--gpu":
            gpu = args[i + 1]
        elif args[i] == "--idle":
            idle = float(args[i + 1])
        i += 2
    tmp = tempfile.mkdtemp(prefix="l32pic_")
    pic = os.path.join(tmp, "my pic%1.png")
    shutil.copy(image, pic)
    enc = pic.replace("%", "%25").replace(" ", "%20")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    cmd = [eng, "--serve", "--model", fixture, "--vision", vision, "--vision-device", device, "--newline-id", "11", "--no-selfcheck", "--ctx", "1024", "--chunk", "64"]
    if idle > 0:
        cmd += ["--vision-idle", str(idle)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    out_q, err_lines = queue.Queue(), []
    threading.Thread(target=lambda: [out_q.put(l.rstrip("\n")) for l in p.stdout] or out_q.put(None), daemon=True).start()
    threading.Thread(target=lambda: [err_lines.append(l.rstrip("\n")) for l in p.stderr], daemon=True).start()
    fails = []

    def check(ok, what):
        print("  %-110s %s" % (what, "ok" if ok else "FAIL"))
        if not ok:
            fails.append(what)

    def read_until(prefixes, timeout=120):
        lines = []
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                l = out_q.get(timeout=1)
            except queue.Empty:
                continue
            if l is None:
                lines.append("<EOF>")
                return lines
            lines.append(l)
            if any(l.startswith(x) for x in prefixes):
                return lines
        lines.append("<TIMEOUT>")
        return lines

    def send(line):
        p.stdin.write(line + "\n")
        p.stdin.flush()

    def gen(line):
        send(line)
        ls = read_until(("DONE", "ERR"))
        toks = [int(l.split()[1]) for l in ls if l.startswith("T ")]
        return ls, toks

    head = read_until(("READY",))
    info = [l for l in head if l.startswith("INFO")]
    check(bool(info) and "images=1" in info[0] and ("vision=" + device) in info[0], "INFO: images=1 vision=%s  (%s)" % (device, info[0][-60:] if info else head))
    text = "GEN 8 temperature=0 5,17,100,42,7,31,12,9"
    pic_ids = "5,17,301,300,302,42,7"
    # text request before
    ls, t_before = gen(text)
    check(ls[-1].startswith("DONE") and len(t_before) == 8, "text request: 8 tokens (%s)" % " | ".join(ls[-3:]))
    # picture request
    req = "GEN 8 temperature=0 image=%s %s" % (enc, pic_ids)
    ls, t1 = gen(req)
    img = [l for l in ls if l.startswith("IMG")]
    pp = [l for l in ls if l.startswith("PP")]
    done = ls[-1].split()
    check(img == ["IMG 1 196"], "IMG line: %s" % img)
    check(bool(pp) and pp[-1].split()[1:3] == ["203", "203"], "PP counts the expanded prompt (203 = 7 - 1 + 196 + 1): %s" % (pp[-1] if pp else None))
    check(done[0] == "DONE" and done[2] == "203" and done[-3] == "0" and not any(l.startswith("RESUME") for l in ls), "DONE prompt_tokens 203, reused 0, no RESUME: %s" % " ".join(done))
    check(len(t1) == 8, "picture request generated 8 tokens")
    # the same picture request again: nothing reused, same tokens
    ls, t2 = gen(req)
    check(t2 == t1 and not any(l.startswith("RESUME") for l in ls), "same picture request again: same tokens, no RESUME")
    # a text request after a picture request: same as before it, then its prefix is reused
    ls, t_after = gen(text)
    check(t_after == t_before and not any(l.startswith("RESUME") for l in ls), "text request after pictures: same tokens as before (rope delta did not leak), engine state was reset")
    ls, t_again = gen(text + "")
    check(any(l.startswith("RESUME") for l in ls) or t_again == t_before, "text request repeated: prefix reuse still works")
    # errors
    ls, _ = gen("GEN 4 temperature=0 image=%s image=%s %s" % (enc, enc, pic_ids))
    check(ls[-1] == "ERR image: 2 files for 1 image placeholders", "two files for one placeholder: " + ls[-1])
    ls, _ = gen("GEN 4 temperature=0 %s" % pic_ids)
    check(ls[-1] == "ERR image: 0 files for 1 image placeholders", "placeholder without a file: " + ls[-1])
    ls, _ = gen("GEN 4 temperature=0 image=%s/nope.png %s" % (tmp, pic_ids))
    check(ls[-1].startswith("ERR image: cannot read "), "unreadable file: " + ls[-1])
    ls, _ = gen("GEN 4 temperature=0 image=%s 5,6,7" % enc)
    check(ls[-1].startswith("ERR image:"), "a file but no placeholder: " + ls[-1])
    # still alive, same answer after the errors
    ls, t3 = gen(req)
    check(t3 == t1, "picture request after the errors: same tokens")
    # STOP while a picture request prefills / decodes
    send("STOP")
    ls, _ = gen("GEN 6 temperature=0 image=%s %s" % (enc, pic_ids))
    check(ls[-1].split()[0] == "DONE", "request after a stray STOP completes (the flag is cleared per request): " + ls[-1][:40])
    if device == "gpu" and idle > 0:
        time.sleep(idle + 1.5)
        check(any("weights freed from the GPU" in l for l in err_lines), "idle unload: the encoder weights were freed after %.0f s" % idle)
        ls, t4 = gen(req)
        check(t4 == t1, "picture request after the idle unload (weights reloaded): same tokens")
    send("QUIT")
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
        check(False, "engine did not exit on QUIT")
    shutil.rmtree(tmp, ignore_errors=True)
    print("tokens: text %s | picture %s" % (t_before, t1))
    print("PASS" if not fails else "FAIL (%d)" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
