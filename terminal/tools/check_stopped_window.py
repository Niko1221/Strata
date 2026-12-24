#!/usr/bin/env python3
"""Gate check: a chat goes on after a STOP as if it had never been stopped.

A STOP that arrives while a window runs makes the serve engine drop that window.  Each case asks for a reply, sends STOP at some point
inside a window, and goes on from exactly the n tokens that came.  The reference asks for n tokens and goes on from there, so the next
logits must be the same bytes.  The reference runs twice; where it does not repeat the case is not judged.

It needs drafts (--mtp: a one-token window is never dropped) and every expert in VRAM (experts that move between CPU and GPU change the
logits too).  It looks at the first token after the stop: the PLE history shows there, the sparse attention's index does not.

  check_stopped_window.py --exe build/strata --pack-tokenizer PACK/tokenizer -- <engine args without --serve>
Exit 0 = pass, 1 = fail, 77 = it cannot judge, 2 = the engine did not start or ended.
"""
import argparse
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_lookup_window_serve import prompt_ids  # noqa: E402

PROMPT = ("<|im_start|>user\nWrite a long, detailed explanation of how a bicycle stays upright. Use at least 800 words.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")


class Engine:
    def __init__(self, exe, args, folder, start_timeout=900):
        self.dump, self.n, self.offered = os.path.join(folder, "logits"), 0, 0
        self.p = subprocess.Popen([exe, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                  env={**os.environ, "STRATA_DUMP_FIRST_LOGITS": self.dump})
        self.q = queue.Queue()
        threading.Thread(target=self.pump, daemon=True).start()
        try:
            while not self.line(start_timeout).startswith("READY"):
                pass
        except BaseException:
            self.p.kill()
            raise

    def pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put("ERR the engine ended")

    def line(self, timeout):
        x = self.q.get(timeout=timeout)
        if x.startswith("ERR"):
            raise RuntimeError(x)
        return x

    def send(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def gen(self, ids, n, stop=0, pause=0.0):
        """Up to n tokens; with `stop`, STOP is sent `pause` seconds after that many.  Returns (tokens, the first window's logits, was it stopped)."""
        self.send(f"GEN {n} " + ",".join(map(str, ids)))
        out = []
        while not (x := self.line(600)).startswith("DONE"):
            if x.startswith("T "):
                out.append(int(x.split()[1]))
                if len(out) == stop:
                    time.sleep(pause)
                    self.send("STOP")
        self.offered += int(x.split()[7])   # drafts
        path = Path(f"{self.dump}.{self.n}")
        self.n += 1
        logits = path.read_bytes()
        path.unlink()
        return out, logits, " cancel " in x

    def close(self):
        try:
            self.send("QUIT")
            self.p.wait(30)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.p.kill()


def check(gen, ids, cases, seed=5):
    """Returns (cases judged, cases whose next logits differ after a STOP)."""
    rnd, judged, bad = random.Random(seed), 0, 0
    gen(ids, 1)   # every reply below starts from the cached prompt
    start = time.monotonic()
    tokens = gen(ids, 100)[0]
    window = 3 * (time.monotonic() - start) / max(1, len(tokens))   # about 3 tokens a window
    for _ in range(cases):
        part, _, stopped = gen(ids, 400, rnd.randint(5, 200), rnd.uniform(0, window))
        after = gen(ids + part, 1)[1]
        plain = []
        for _ in range(2):
            again = gen(ids, len(part))[0]
            plain.append((again, gen(ids + again, 1)[1]))
        if stopped and plain[0][0] == part and plain[0] == plain[1]:
            judged += 1
            bad += after != plain[0][1]
    return judged, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--pack-tokenizer", required=True, help="the pack's tokenizer folder (vocab.json, merges.txt, token_type.json)")
    ap.add_argument("--cases", type=int, default=50)
    ap.add_argument("engine_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    args = a.engine_args[1:] if a.engine_args[:1] == ["--"] else a.engine_args
    with tempfile.TemporaryDirectory() as folder:
        try:
            e = Engine(a.exe, args, folder)
            try:
                judged, bad = check(e.gen, prompt_ids(Path(a.pack_tokenizer), PROMPT), a.cases)
            finally:
                e.close()
        except (OSError, RuntimeError, queue.Empty) as x:
            print(f"STOPPED WINDOW CHECK: ERROR: {x or 'no answer from the engine'}")
            return 2
    few = e.offered == 0 or judged < max(1, (a.cases + 1) // 2)
    print(f"STOPPED WINDOW CHECK: {'CANNOT JUDGE' if few else 'FAIL' if bad else 'PASS'}: the next logits differ in {bad} of {judged} judged cases "
          f"({a.cases} run, {e.offered} drafts)")
    return 77 if few else 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
