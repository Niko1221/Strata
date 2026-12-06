#!/usr/bin/env python3
"""Owner-PC driver for build_appimage.sh on a rented (or any) Linux build host. Standard library only; it calls ssh and scp.

    drive_builder.py up    --host root@IP --port N --inputs DIR [--src-tgz F] [--terminal-archive F]
    drive_builder.py start --host root@IP --port N --commit C --tree-hash T [--git-url URL] [--src-tgz F] [--terminal-archive F] [-- extra build_appimage.sh args]
    drive_builder.py poll  --host root@IP --port N [--every 30]
    drive_builder.py fetch --host root@IP --port N --out DIR
    drive_builder.py all   ...   (up, start, poll, fetch)

`up` copies this folder (the kit) and the non-public inputs (inputs.manifest.json says which: the Harness stage archive and the AppImage
runtime, see pack_inputs.sh) as plain files with retries. A file that is already on the builder with the same sha256 is not sent again (the
owner-PC uplink to a rented box is about 0.7 MB/s). `start` runs build_appimage.sh detached (setsid) and returns; `poll` prints the status
lines as they appear and ends with BUILD-APPIMAGE-DONE / BUILD-APPIMAGE-FAIL (exit 0 / 1); a dropped connection only delays it. `fetch` copies the
AppImage, REPORT.txt, the file list and the logs back.

The ssh key is ~/.ssh/strata_cloud_ed25519 (override with STRATA_BUILDER_KEY). Nothing here reads or prints a key.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent
REMOTE_KIT = "/root/appimage-kit"
REMOTE_STATE_DEFAULT = "/root/appimage-build"
CHUNK = 8 << 20
BANNER = ("Have fun", "AI agents", "Welcome", "vast.ai")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Builder:
    def __init__(self, host, port, state):
        key = os.environ.get("STRATA_BUILDER_KEY", str(Path.home() / ".ssh" / "strata_cloud_ed25519"))
        self.host, self.port, self.state = host, str(port), state
        self.opts = ["-i", key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                     "-o", "ServerAliveInterval=15", "-o", "StrictHostKeyChecking=accept-new"]

    def ssh(self, command, check=True, timeout=300):
        r = subprocess.run(["ssh", *self.opts, "-p", self.port, self.host, command], capture_output=True, text=True, timeout=timeout)
        out = "\n".join(l for l in r.stdout.splitlines() if not any(b in l for b in BANNER))
        if check and r.returncode != 0:
            raise RuntimeError("ssh failed (%d): %s %s" % (r.returncode, out[-300:], r.stderr[-300:]))
        return r.returncode, out

    def scp_to(self, local, remote, tries=5):
        for i in range(1, tries + 1):
            r = subprocess.run(["scp", "-q", *self.opts, "-P", self.port, str(local), "%s:%s" % (self.host, remote)], capture_output=True, text=True)
            if r.returncode == 0:
                return
            print("scp retry %d for %s: %s" % (i, local, r.stderr.strip()[-200:]))
            time.sleep(5)
        raise RuntimeError("scp failed: %s" % local)

    def scp_from(self, remote, local, recursive=False, tries=5):
        for i in range(1, tries + 1):
            cmd = ["scp", "-q", *self.opts, "-P", self.port] + (["-r"] if recursive else []) + ["%s:%s" % (self.host, remote), str(local)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                return
            print("scp retry %d for %s: %s" % (i, remote, r.stderr.strip()[-200:]))
            time.sleep(5)
        raise RuntimeError("scp failed: %s" % remote)

    def send_chunked(self, local, remote):
        """A big file as numbered chunks, each its own scp: a host that resets connections costs one chunk, not the file. A chunk whose remote size is
        right is not sent again, so a repeated call resumes."""
        import tempfile
        size = local.stat().st_size
        rdir = remote + ".parts"
        self.ssh("mkdir -p %s" % shlex.quote(rdir))
        rc, out = self.ssh("cd %s && stat -c '%%n %%s' p* 2>/dev/null" % shlex.quote(rdir), check=False)
        have = {l.split()[0]: int(l.split()[1]) for l in out.splitlines() if len(l.split()) == 2}
        n = (size + CHUNK - 1) // CHUNK
        with open(local, "rb") as f, tempfile.TemporaryDirectory() as td:
            for i in range(n):
                name = "p%04d" % i
                want = min(CHUNK, size - i * CHUNK)
                if have.get(name) == want:
                    continue
                f.seek(i * CHUNK)
                part = Path(td) / name
                part.write_bytes(f.read(want))
                self.scp_to(part, "%s/%s" % (rdir, name))
                print("  chunk %d/%d of %s" % (i + 1, n, local.name), flush=True)
        self.ssh("cd %s && cat p* > %s && cd / && rm -rf %s" % (shlex.quote(rdir), shlex.quote(remote), shlex.quote(rdir)))

    def send_if_new(self, local, remote):
        """Copy local -> remote unless the remote file already has the same sha256."""
        local = Path(local)
        want = sha256(local)
        rc, out = self.ssh("sha256sum %s 2>/dev/null | cut -d' ' -f1" % shlex.quote(remote), check=False)
        if rc == 0 and out.strip() == want:
            print("already on the builder: %s" % local.name)
            return
        t0 = time.time()
        if local.stat().st_size > CHUNK:
            self.send_chunked(local, remote)
        else:
            self.scp_to(local, remote)
        print("sent %s (%.1f MB in %.0f s)" % (local.name, local.stat().st_size / 1e6, time.time() - t0))
        rc, out = self.ssh("sha256sum %s | cut -d' ' -f1" % shlex.quote(remote))
        if out.strip() != want:
            raise RuntimeError("sha256 differs after upload: %s" % local.name)


def cmd_up(b, a):
    b.ssh("mkdir -p %s %s/upload" % (REMOTE_KIT, b.state))
    # the kit goes as ONE file: every scp costs a connection set-up of several seconds through a rental proxy
    import tarfile, tempfile
    with tempfile.TemporaryDirectory() as td:
        tgz = Path(td) / "kit.tgz"
        with tarfile.open(tgz, "w:gz") as tf:
            for f in sorted(KIT.iterdir()):
                if f.is_file() and not f.name.startswith("test_"):
                    ti = tf.gettarinfo(str(f), arcname=f.name)
                    ti.mode = 0o755 if f.suffix == ".sh" else 0o644
                    ti.uid = ti.gid = 0
                    ti.uname = ti.gname = "root"
                    with open(f, "rb") as fh:
                        tf.addfile(ti, fh)
            # gate_src.py has one copy, tools/packaging/release/gate_src.py; the builder runs it from the kit folder
            gs = KIT.parent / "release" / "gate_src.py"
            ti = tf.gettarinfo(str(gs), arcname="gate_src.py")
            ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = 0o644, 0, 0, "root", "root"
            with open(gs, "rb") as fh:
                tf.addfile(ti, fh)
        b.scp_to(tgz, "%s/kit.tgz" % REMOTE_KIT)
    b.ssh("cd %s && tar xzf kit.tgz && rm kit.tgz && chmod +x *.sh" % REMOTE_KIT)
    m = json.loads((KIT / "inputs.manifest.json").read_text(encoding="utf-8"))
    inputs = Path(a.inputs)
    for key in ("harness", "runtime"):
        name = m[key]["file"]
        if not m[key].get("url"):
            f = inputs / name
            if not f.is_file():
                raise SystemExit("missing input %s (pack_inputs.sh makes it)" % f)
            b.send_if_new(f, "%s/upload/%s" % (b.state, name))
    if a.src_tgz:
        b.send_if_new(a.src_tgz, "%s/upload/%s" % (b.state, Path(a.src_tgz).name))
    if a.terminal_archive:
        b.send_if_new(a.terminal_archive, "%s/upload/%s" % (b.state, Path(a.terminal_archive).name))
    print("UP-OK")


def cmd_start(b, a):
    rc, out = b.ssh("pgrep -f '[b]uild_appimage.sh' | head -3", check=False)
    if out.strip():
        raise SystemExit("a build_appimage.sh is already running on the builder (pids %s): not starting another" % out.split())
    args = ["--commit", a.commit, "--tree-hash", a.tree_hash, "--state", b.state]
    if a.git_url:
        args += ["--git-url", a.git_url]
    if a.src_tgz:
        args += ["--src-tgz", "%s/upload/%s" % (b.state, Path(a.src_tgz).name)]
    if a.terminal_archive:
        args += ["--terminal-archive", "%s/upload/%s" % (b.state, Path(a.terminal_archive).name)]
    args += a.extra
    cmd = "mkdir -p %s && setsid -f bash %s/build_appimage.sh %s < /dev/null > %s/driver.out 2>&1; sleep 2; echo started" % (
        b.state, REMOTE_KIT, " ".join(shlex.quote(x) for x in args), b.state)
    print(b.ssh(cmd)[1])


def cmd_poll(b, a):
    seen = 0
    while True:
        try:
            rc, out = b.ssh("cat %s/status 2>/dev/null" % b.state, check=False, timeout=60)
        except Exception as e:  # a dropped connection only delays
            print("poll: %s" % e)
            time.sleep(a.every)
            continue
        lines = out.splitlines() if rc == 0 else []
        for l in lines[seen:]:
            print(l, flush=True)
        seen = len(lines)
        if any(l.startswith("BUILD-APPIMAGE-DONE") for l in lines[-3:]):
            return 0
        if any(l.startswith("BUILD-APPIMAGE-FAIL") for l in lines[-3:]):
            return 1
        time.sleep(a.every)


def cmd_fetch(b, a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b.scp_from("%s/out" % b.state, out, recursive=True)
    b.scp_from("%s/log" % b.state, out, recursive=True)
    b.scp_from("%s/status" % b.state, out / "status.txt")
    print("fetched into %s" % out)
    for f in sorted((out / "out").glob("*.AppImage")):
        print("sha256 %s  %d  %s" % (sha256(f), f.stat().st_size, f.name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["up", "start", "poll", "fetch", "all"])
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", default="22")
    ap.add_argument("--state", default=REMOTE_STATE_DEFAULT)
    ap.add_argument("--inputs")
    ap.add_argument("--src-tgz")
    ap.add_argument("--terminal-archive")
    ap.add_argument("--commit")
    ap.add_argument("--tree-hash")
    ap.add_argument("--git-url")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--out")
    ap.add_argument("extra", nargs="*", help="after --: more build_appimage.sh options")
    a = ap.parse_args()
    b = Builder(a.host, a.port, a.state)
    c = a.command
    if c in ("up", "all"):
        if not a.inputs:
            raise SystemExit("--inputs DIR needed")
        cmd_up(b, a)
    if c in ("start", "all"):
        if not (a.commit and a.tree_hash):
            raise SystemExit("--commit and --tree-hash needed")
        cmd_start(b, a)
    rc = 0
    if c in ("poll", "all"):
        rc = cmd_poll(b, a)
    if c in ("fetch", "all"):
        if not a.out:
            raise SystemExit("--out DIR needed")
        cmd_fetch(b, a)
    return rc


if __name__ == "__main__":
    sys.exit(main())
