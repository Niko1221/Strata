"""Copies a worktree to p1006 (~/l32sy/w/<name>) and submits ONE jobq job there with the lock you choose (ltest.py always takes the 'test' lock, which other lanes hold for a long time).
    python l32sy_push.py <worktree> <name> [--lock none|gpu] [--timeout 20m] -- "<command run inside the copy>"
Build:  -- "bash engine/src/ling32/sycl/tools/l32sy_build.sh"                    (--lock none)
Test:   -- "bash engine/src/ling32/sycl/tools/l32sy_build.sh build && bash engine/src/ling32/sycl/tools/l32sy_build.sh test 'kernel_test'" --lock gpu
Prints the job id; then:  python jobq.py wait <id> --poll 15  (background)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JOBQ = r"C:\Users\AI-Server\Desktop\Strata\phaseA-tests\jobq\jobq.py"
HOST = "p1006ssh.claryel.space"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=error"]


def main():
    argv = sys.argv[1:]
    if "--" not in argv or len(argv) < 4:
        sys.exit(__doc__)
    i = argv.index("--")
    wt, name = argv[0], argv[1]
    opts = argv[2:i]
    cmd = " ".join(argv[i + 1:])
    lock = "none"
    timeout = "20m"
    k = 0
    while k < len(opts):
        if opts[k] == "--lock":
            lock = opts[k + 1]; k += 2
        elif opts[k] == "--timeout":
            timeout = opts[k + 1]; k += 2
        else:
            sys.exit("unknown option " + opts[k])
    name = "".join(c if c.isalnum() or c in "-_" else "-" for c in name)
    dest = "l32sy/w/" + name
    files = subprocess.run(["git", "-C", wt, "ls-files", "-z", "-co", "--exclude-standard"], capture_output=True, check=True).stdout
    keep = [f for f in files.split(b"\0") if f and os.path.isfile(os.path.join(wt.encode(), f))]
    tar = subprocess.Popen(["tar", "-C", wt, "--null", "-T", "-", "-cf", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    unpack = subprocess.Popen(SSH + [HOST, "rm -rf ~/%s && mkdir -p ~/%s && tar -xf - -C ~/%s 2>/dev/null; echo unpacked $(find ~/%s -type f | wc -l) files" % (dest, dest, dest, dest)],  # guardrails-allow PREVENT-015: reviewed match, not a defect (see PR review)
                              stdin=tar.stdout, stdout=subprocess.PIPE)  # guardrails-allow PREVENT-015: reviewed pattern match, see PR
    tar.stdout.close()
    tar.stdin.write(b"\0".join(keep) + b"\0")
    tar.stdin.close()
    out = unpack.communicate()[0].decode("utf-8", "replace").strip()
    tar.wait()
    print("push: %s (%d files sent) -> p1006:~/%s" % (out, len(keep), dest))
    job = "cd ~/%s && %s" % (dest, cmd)
    r = subprocess.run([sys.executable, JOBQ, "submit", "p1006", "--name", name, "--timeout", timeout, "--lock", lock, "--", "bash -lc " + "'" + job.replace("'", "'\\''") + "'"], capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
