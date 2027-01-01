"""Exercise a Glimmer --serve process with two slots. Requires no Python packages.

    python busy_stop.py ./strata-glimmer --model MODEL.gguf --serve --parallel 2
"""
import queue
import subprocess
import sys
import threading
import time


def run(command):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
        lines = queue.Queue()

        def pump():
            for line in proc.stdout:
                lines.put(line.strip())
            lines.put(None)

        def send(line):
            print(line, file=proc.stdin, flush=True)

        def wait(prefix, timeout=60):
            deadline = time.monotonic() + timeout
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    line = lines.get(timeout=remaining)
                except queue.Empty:
                    break
                if line is None:
                    raise RuntimeError("engine exited waiting for " + prefix)
                if line.startswith(prefix):
                    return line
                if line.startswith(("ERR ", "BDONE ", "BADM ", "RID ")):
                    raise AssertionError(f"waiting for {prefix}, got {line}")
            raise TimeoutError(f"timed out waiting for {prefix}")

        def admit(slot, rid=None):
            tag = "" if rid is None else f" rid={rid}"
            send(f"BGEN {slot} 256 ignore_eos=1{tag} 11,12")
            if rid is not None:
                wait(f"RID {rid} {slot}")
            wait(f"BADM {slot} 1")

        def refuse():
            send("BGEN 0 8 21,22")
            wait("ERR BGEN: slot 0 busy")

        def finish(slot, expected):
            line = wait(f"BDONE {slot} ")
            if line.split()[3] != expected:
                raise AssertionError(f"expected {expected}, got {line}")
            print(line)

        threading.Thread(target=pump, daemon=True).start()
        try:
            wait("READY ", timeout=300)
            admit(0)
            admit(1)
            refuse()
            refuse()
            send("BSTOP 0")
            finish(0, "cancel")
            print(wait("BT 1 "))
            send("BSTOP 1")
            finish(1, "cancel")

            # A rejected legacy caller cannot acquire a tagged owner's stop target.
            admit(0, rid=1)
            refuse()
            send("BSTOP 0")
            finish(0, "length")

            # Reusing the slot after completion should still allow ordinary stops.
            admit(0, rid=2)
            send("BSTOP 0")
            finish(0, "cancel")
            send("QUIT")
            if proc.wait(timeout=30):
                raise RuntimeError("engine did not shut down cleanly")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    run(sys.argv[1:])
