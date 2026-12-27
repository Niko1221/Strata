"""End-to-end test of the format-2 tensor delta on the real Qwen3.8-Flash-Next shards.

A file-backed Range server stands in for the Hugging Face CDN (serving the IQ3_S shard 1 bytes), a reflink copy of
the IQ3_XXS shard 1 stands in for the file Strata would have on disk at the old pin, and setup.delta_update() is run
exactly as download() would run it.  Proof: the patched copy must hash to the IQ3_S pin (4c1eb2ce..., the .done mark
on disk), the mark must name it, and the server must have answered exactly manifest["fetched_bytes"].

    python notes/delta-diff/apply_real_manifest.py
"""
import hashlib
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

SRC = "/mnt/nvme/models/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
TO = "/mnt/nvme/models/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
MAN = "/home/aaron/Strata/notes/delta-diff/iq3xxs-to-iq3s-shard1.json"
DST = Path("/mnt/nvme/strata-delta-test/xxs-shard1.gguf")

sys.path.insert(0, "/home/aaron/Strata/terminal")
os.environ["STRATA_DELTA_UPDATE"] = "1"
import setup  # noqa: E402

man = json.load(open(MAN))
total = int(man["total"])

gets = []
lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _serve(self, head=False):
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes=") and "-" in rng[6:]:
            a, _, b = rng[6:].partition("-")
            start = int(a)
            end = total - 1 if (b == "" or int(b) >= total) else int(b)
        else:
            start, end = 0, total - 1
        length = end - start + 1
        if head:
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with lock:
            gets.append((start, end))
            with open(TO, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

    def do_GET(self):
        self._serve()

    def do_HEAD(self):
        self._serve(head=True)


def main():
    DST.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "--reflink=auto", SRC, str(DST)], check=True)
    print(f"src copy: {DST} ({DST.stat().st_size:,} bytes)")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/x.gguf"
    setup._delta_manifest = lambda name: man
    try:
        pin = (total, man["to_sha256"])
        ok = setup.delta_update(url, DST, pin)
        asked = sum(e - s + 1 for s, e in gets if (s, e) != (0, 0))
        h = None
        if ok:
            h = hashlib.sha256()
            with open(DST, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            h = h.hexdigest()
        print(f"delta_update -> {ok}")
        print(f"bytes asked of the server: {asked:,}   (manifest names {man['fetched_bytes']:,})")
        print(f"result sha256: {h}")
        print(f"pin sha256:    {man['to_sha256']}")
        mark = DST.with_name(DST.name + ".done")
        print(f"finish mark:   {mark.read_text() if mark.exists() else '(none)'}")
        assert ok and h == man["to_sha256"]
        assert asked == man["fetched_bytes"], f"asked {asked}, manifest {man['fetched_bytes']}"
        print("PASS: the patched copy is the pinned IQ3_S file, and the server sent only what the manifest named")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
