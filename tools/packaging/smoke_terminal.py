#!/usr/bin/env python3
"""Smoke-test a terminal archive in a clean environment.

    python packaging/smoke_terminal.py release/artifacts/strata-terminal-0.1.45-windows-x86_64.zip [--json out.json]

The archive is extracted into a fresh folder whose name has a space in it (so a moved or awkward path is part of
the test), and every command runs with a PATH that holds no Python (Windows: System32 only; POSIX: a folder with
dirname/readlink/cat and nothing else), no PYTHON* variables, a private user profile, and a dead HTTP proxy so that
anything reaching for the internet fails loudly. It then checks, through the bundled launcher:

    strata --version              must name the interpreter inside the extracted folder
    strata complete --shell X     X has & | < > ^ " % and spaces in it: it must reach Python unchanged
    strata scan not-a-model.gguf  bin/strata-gguf must answer for the Python code ("not a GGUF file")
    machine.cpu(), nvidia(), amd() bin/strata-machine must name the processor and list the graphics cards (none here) for setup
    fetch.sha256(setup.py)        bin/strata-fetch must hash a file for the Python code (setup checks its downloads there)
    fetch.single(...)             bin/strata-fetch must download a file from this computer (setup's and the updater's downloads)
    fetch.request(...)            bin/strata-fetch must ask this computer for a file's length, under the network rule (setup's and the updater's small requests)
    strata-prepare qwen4-trunk    bin/strata-prepare must write the trunk view of a tiny qwen4exp file (setup's preparation of the Qwen4 GGUF builds)
    strata-prepare iq-pack        bin/strata-prepare must write the pack of a tiny model: its index, expert table and tokenizer (setup's step 6)
    strata-prepare tokenizer --hf bin/strata-prepare must write a pack's tokenizer from Hugging Face's tokenizer files (setup's Qwen4 builds)
    strata-prepare mtp-pack       bin/strata-prepare must pack the fetched tensors of a tiny draft layer and write its runtime (setup's MTP step)
    strata-prepare pack-index     bin/strata-prepare must write the index of a one-tensor canonical pack (setup's step 6 on the canonical route)
    strata-prepare qwen4-pack-fix bin/strata-prepare must write the expert table of a tiny .strata (setup's preparation of the Qwen4 .strata tiers)
    strata-prepare dflash2-pack   bin/strata-prepare must pack a tiny DFlash2 checkpoint (the drafter's download is packed this way)
    gguf_preflight.directory(...) bin/strata-gguf must list that GGUF's tensors for setup (its check that a shard is whole, the n-gram table's shard)
    gpu_fit.options(...)          bin/strata-fit must answer the fit rules (the model list, a start short of VRAM, the Qwen3.6 context; one session)
    strata-prepare metal-repack   bin/strata-prepare must repack a tiny GGUF for the Metal engine, its n-gram table left out (the Mac install of Unsloth's sets)
    strata-prepare strata-pack    bin/strata-prepare must build and verify the canonical pack of that GGUF (the Q2_0 AVX-512 route, without experts)
    strata-prepare mtp-fetch      bin/strata-prepare must check a draft layer's tensors against their pinned SHA-256 (setup's check of an install; no network)
    strata-prepare inspect        bin/strata-prepare must tell what that GGUF is from its header (setup's --inspect)
    strata doctor                 read-only inventory
    strata profile list           saved profiles (none in a clean profile)
    strata serve --engine mock    the server on the scripted engine: /health, /v1/models and a chat answer
    strata status --json          bin/strata reads that server's telemetry itself (no Python, no proxy for this computer)
    strata connect --output json  bin/strata lists the apps it sets up
    strata install               must refuse (no installer in the archive) with exit 5, not fetch anything

The script is one foreground run: the mock server it starts is a child that is stopped (whole tree) before it exits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def extract(archive: Path, dest: Path) -> Path:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest)
    roots = [p for p in dest.iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise SystemExit(f"expected one folder in the archive, found {[p.name for p in roots]}")
    return roots[0]


def clean_env(sandbox: Path) -> dict:
    home = sandbox / "home"
    home.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        system32 = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32")
        env = {"PATH": system32, "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
               "SystemDrive": os.environ.get("SystemDrive", "C:"), "COMSPEC": os.environ.get("COMSPEC", ""),
               "TEMP": str(sandbox / "tmp"), "TMP": str(sandbox / "tmp"), "USERPROFILE": str(home),
               "APPDATA": str(home / "AppData" / "Roaming"), "LOCALAPPDATA": str(home / "AppData" / "Local"),
               "HOMEDRIVE": "C:", "HOMEPATH": str(home)[2:], "PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    else:
        minimal = sandbox / "minbin"
        minimal.mkdir(parents=True, exist_ok=True)
        for tool in ("dirname", "readlink", "cat", "uname", "basename"):
            found = shutil.which(tool)
            if found and not (minimal / tool).exists():
                (minimal / tool).symlink_to(found)
        env = {"PATH": str(minimal), "HOME": str(home), "TMPDIR": str(sandbox / "tmp"),
               "XDG_CONFIG_HOME": str(home / ".config"), "LANG": "C.UTF-8"}
    (sandbox / "tmp").mkdir(parents=True, exist_ok=True)
    # anything that reaches for the internet fails loudly; the loopback server is unaffected
    env.update({"HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
                "NO_PROXY": "127.0.0.1,localhost", "PIP_NO_INDEX": "1"})
    return env


#: An argument a shell must not change on its way to Python: cmd.exe re-read these characters in the old strata.cmd launcher.
AWKWARD_ARGUMENT = 'a & b | c < d > e ^ f "g" %PATH%'


def launcher(root: Path) -> list[str]:
    return [str(root / "bin" / ("strata.exe" if os.name == "nt" else "strata"))]


def run(cmd: list[str], env: dict, cwd: Path, timeout: int = 120) -> dict:
    t = time.time()
    r = subprocess.run(cmd, env=env, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    return {"cmd": " ".join(cmd), "rc": r.returncode, "seconds": round(time.time() - t, 2),
            "stdout": r.stdout, "stderr": r.stderr}


def inside_archive(root: Path, text: str) -> bool:
    """The interpreter the launcher reported is the one in the extracted folder (8.3 and long forms of a path both)."""
    tail = (root.name + os.sep + ("python" + os.sep + "python.exe" if os.name == "nt" else "python/bin/python3")).lower()
    return tail in text.lower().replace("/", os.sep)


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()


def http(url: str, body: dict | None = None, timeout: float = 20) -> tuple[int, str]:
    # the dead proxy is for the child processes; this client talks to loopback directly
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    ap.add_argument("--json", help="write the full results here")
    ap.add_argument("--keep", action="store_true", help="keep the extracted folder")
    a = ap.parse_args()
    archive = Path(a.archive).resolve()
    sandbox = Path(tempfile.mkdtemp(prefix="strata smoke "))
    results: dict = {"archive": archive.name, "sandbox_has_space": " " in str(sandbox), "checks": {}}
    ok = True
    proc = None
    try:
        root = extract(archive, sandbox / "extract")
        env = clean_env(sandbox)
        results["root"] = str(root)
        strata = launcher(root)

        # no other Python can be found from this environment
        if os.name == "nt":
            found = {"rc": 1, "stdout": "", "stderr": ""}
            for name in ("python", "py", "python3"):
                w = subprocess.run(["where", name], env=env, capture_output=True, text=True)
                if w.returncode == 0 and w.stdout.strip():
                    found = {"rc": 0, "stdout": w.stdout, "stderr": ""}
        else:
            found = {"rc": 1, "stdout": "", "stderr": ""}
            for name in ("python", "python3", "py"):
                if shutil.which(name, path=env["PATH"]):
                    found = {"rc": 0, "stdout": name, "stderr": ""}
        results["other_python_on_path"] = found["rc"] == 0 and bool(found["stdout"].strip())
        ok &= not results["other_python_on_path"]

        def check(name: str, cond: bool, **info) -> None:
            nonlocal ok
            results["checks"][name] = {"ok": bool(cond), **info}
            ok &= bool(cond)
            print(("PASS " if cond else "FAIL ") + name)

        r = run([*strata, "--version"], env, root)
        inside = inside_archive(root, r["stdout"])
        check("version", r["rc"] == 0 and r["stdout"].startswith("strata ") and inside,
              rc=r["rc"], output=r["stdout"].strip(), interpreter_inside_archive=inside)

        # argparse names the refused value: it shows what reached Python
        r = run([*strata, "complete", "--shell", AWKWARD_ARGUMENT], env, root)
        check("arguments reach Python unchanged", r["rc"] == 2 and f"invalid choice: '{AWKWARD_ARGUMENT}'" in r["stderr"],
              rc=r["rc"], stderr=r["stderr"].strip()[-300:])

        not_gguf = sandbox / "not-a-model.gguf"
        not_gguf.write_bytes(b"not a model")
        r = run([*strata, "scan", str(not_gguf), "--output", "json"], env, root)
        check("bin/strata-gguf reads GGUF headers", r["rc"] == 0 and "not a GGUF file" in r["stdout"],
              rc=r["rc"], output=r["stdout"].strip()[-300:])

        python = root / ("python/python.exe" if os.name == "nt" else "python/bin/python3")
        r = run([str(python), "-c", "from strata_control import machine as m; print(m.cpu()['name'], len(m.nvidia()), len(m.amd()))"], env, root)
        check("bin/strata-machine names the processor and lists the graphics cards", r["rc"] == 0 and bool(r["stdout"].strip()),
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        r = run([str(python), "-c", "from strata_control import fetch; print(fetch.sha256('setup.py')[0])"], env, root)
        expected = hashlib.sha256((root / "setup.py").read_bytes()).hexdigest()
        check("bin/strata-fetch hashes a file", r["rc"] == 0 and r["stdout"].strip() == expected,
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        fetch_one = ("import functools, hashlib, http.server, pathlib, threading\n"
                     "from strata_control import fetch\n"
                     "handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory='.')\n"
                     "server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)\n"
                     "threading.Thread(target=server.serve_forever, daemon=True).start()\n"
                     "part = pathlib.Path(%r)\n"
                     "url = f'http://127.0.0.1:{server.server_address[1]}/setup.py'\n"
                     "ended = fetch.single(url, part, pathlib.Path('setup.py').stat().st_size, user_agent='strata-smoke')\n"
                     "print(ended['outcome'], hashlib.sha256(part.read_bytes()).hexdigest())\n"
                     "print(fetch.request(url, head=True).headers.get('Content-Length'))\n" % str(sandbox / "setup.py.part"))
        r = run([str(python), "-c", fetch_one], env, root)
        check("bin/strata-fetch downloads a file", r["rc"] == 0 and r["stdout"].split()[:2] == ["done", expected],
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        check("bin/strata-fetch asks for a file's length", r["rc"] == 0 and r["stdout"].split()[2:] == [str((root / "setup.py").stat().st_size)],
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # a two-block qwen4exp file (one trunk block and the MTP block): the trunk view keeps the trunk's plain tensor and leaves the MTP block out
        tiny = ("import sys, numpy as np\nsys.path.insert(0, 'tools')\nimport strata_gguf as g\n"
                "w = g.GGUFWriter(sys.argv[1], arch='qwen4exp')\n"
                "for k, v in (('block_count', 2), ('nextn_predict_layers', 1), ('embedding_length', 4), ('ssm.state_size', 2), ('ssm.group_count', 2),\n"
                "             ('ssm.inner_size', 8), ('hyper_connection.count', 2), ('hyper_connection.low_rank', 4)):\n"
                "    w.add_key_value('qwen4exp.' + k, v, g.GGUFValueType.UINT32)\n"
                "w.add_tensor('blk.0.plain.weight', np.zeros((3, 4), np.float32))\nw.add_tensor('blk.1.mtp.weight', np.zeros(4, np.float32))\n"
                "w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()\n")
        model, trunk = sandbox / "tiny-qwen4.gguf", sandbox / "tiny-trunk.gguf"
        r = run([str(python), "-c", tiny, str(model)], env, root)
        prepare = root / "bin" / ("strata-prepare.exe" if os.name == "nt" else "strata-prepare")
        r = run([str(prepare), "qwen4-trunk", "--gguf", str(model), "--out", str(trunk)], env, root) if r["rc"] == 0 else r
        check("bin/strata-prepare writes a trunk view", r["rc"] == 0 and "1 tensors, trunk 1 (+1 MTP left out), 8 splits" in r["stdout"] and trunk.is_file(),
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # a one-layer model with a tokenizer: the pack's index, its expert table and its tokenizer/
        tiny = ("import sys, numpy as np\nsys.path.insert(0, 'tools')\nimport strata_gguf as g\nV = g.GGUFValueType\n"
                "w = g.GGUFWriter(sys.argv[1], arch='qwen35moe')\nw.add_key_value('tokenizer.ggml.model', 'gpt2', V.STRING)\n"
                "w.add_key_value('tokenizer.ggml.tokens', ['a', 'b', 'ab'], V.ARRAY, V.STRING)\n"
                "w.add_key_value('tokenizer.ggml.merges', ['a b'], V.ARRAY, V.STRING)\n"
                "w.add_tensor('blk.0.ffn_gate_inp.weight', np.zeros((2, 32), np.float32))\n"
                "for r in ('gate', 'up', 'down'):\n    w.add_tensor('blk.0.ffn_%s_exps.weight' % r, np.zeros((2, 2, 32), np.float32))\n"
                "w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()\n")
        model, pack = sandbox / "tiny-moe.gguf", sandbox / "tiny-pack"
        r = run([str(python), "-c", tiny, str(model)], env, root)
        r = run([str(prepare), "iq-pack", "--gguf", str(model), "--out", str(pack)], env, root) if r["rc"] == 0 else r
        check("bin/strata-prepare writes a pack", r["rc"] == 0 and "tokenizer/: vocab 3, merges 1" in r["stdout"]
              and (pack / "native_experts.txt").is_file() and (pack / "tokenizer" / "vocab.json").is_file(),
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        hf = sandbox / "tiny-tokenizer-hf"
        hf.mkdir()
        (hf / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 3, "content": "<|im_end|>", "special": True}],
                                                      "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]}}), encoding="utf-8")
        (hf / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
        r = run([str(prepare), "tokenizer", "--hf", str(hf), "--pre", "qwen35", "--out", str(sandbox / "tiny-hf-pack")], env, root)
        check("bin/strata-prepare writes a tokenizer from Hugging Face's files", r["rc"] == 0
              and "tokenizer/: vocab 4, merges 1, pre qwen35, specials {'tokenizer.ggml.eos_token_id': 3}" in r["stdout"]
              and (sandbox / "tiny-hf-pack" / "tokenizer" / "merges.txt").read_text(encoding="utf-8") == "a b",
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # the fetched tensors of a draft layer (two experts and a norm, raw BF16): its GGUF with Q8_0 experts, then its runtime
        fetched, model, rt = sandbox / "tiny-mtp", sandbox / "tiny-mtp.gguf", sandbox / "tiny-rt"
        fetched.mkdir()
        listing = []
        for name, shape in (("mtp.layers.0.mlp.experts.gate_up_proj", [2, 64, 32]), ("mtp.layers.0.mlp.experts.down_proj", [2, 32, 32]),
                            ("mtp.layers.0.input_layernorm.weight", [32])):
            (fetched / name).write_bytes(b"".join(struct.pack("<f", (i % 7 - 3) / 8)[2:] for i in range(math.prod(shape))))
            listing.append({"name": name, "shape": shape, "file": name, "sha256": ""})
        (fetched / "mtp-manifest.json").write_text(json.dumps(listing), encoding="utf-8")
        r = run([str(prepare), "mtp-pack", "--src", str(fetched), "--experts", "q8_0", "--out", str(model)], env, root)
        r = run([str(prepare), "mtp-rt", "--gguf", str(model), "--out", str(rt)], env, root) if r["rc"] == 0 else r
        check("bin/strata-prepare packs a draft layer and writes its runtime",
              r["rc"] == 0 and "experts.bin 6528 B [native Q8_0/Q8_0], dense.bin 128 B, 1 tensors" in r["stdout"] and (rt / "experts.txt").is_file(),
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # a canonical pack of one F32 tensor: its index
        canonical = sandbox / "tiny-canonical"
        canonical.mkdir()
        (canonical / "manifest.json").write_text(json.dumps({"tensors": {"x.weight": {"file": "dense.bin", "shape": [4, 2], "elements": 8, "source_type": "F32",
                                                                                      "values": {"offset": 0, "bytes": 32}}}}), encoding="utf-8")
        r = run([str(prepare), "pack-index", "--pack", str(canonical)], env, root)
        check("bin/strata-prepare writes a pack index", r["rc"] == 0 and "1 tensors, engine pool 64 B" in r["stdout"] and (canonical / "index.txt").is_file(),
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # a .strata whose section 3 lists one layer of two experts: native_experts.txt v6 for the main engine
        tiny_strata = sandbox / "tiny.strata"
        head = bytearray(4096)
        head[:8] = b"STRATA\x00\x01"
        struct.pack_into("<H", head, 14, 4)
        for sid in range(4):
            struct.pack_into("<QQ", head, 0x20 + sid * 64, 4096 if sid == 3 else 0, 64 if sid == 3 else 0)
            struct.pack_into("<I", head, 0x20 + sid * 64 + 48, sid)
        tiny_strata.write_bytes(bytes(head) + b"".join(struct.pack("<HBBHHQIIII", e, 4, 3, 0, 0, 64 * e, 4096, 2048, 0, 0) for e in range(2)))
        q4s_pack = sandbox / "tiny-q4s"
        r = run([str(prepare), "qwen4-pack-fix", str(q4s_pack), "--q4s", "--strata", str(tiny_strata), "--n-expert", "2"], env, root)
        table = (q4s_pack / "native_experts.txt").read_text(encoding="utf-8") if (q4s_pack / "native_experts.txt").is_file() else ""
        check("bin/strata-prepare writes the expert table of a .strata", r["rc"] == 0 and "v6 Q4S 1 layers x 2 experts (2 entries)" in r["stdout"] and "sk 0 1 4 3 2048 4096 0" in table,
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # a DFlash2 checkpoint with no layers: the trunk's matrices, norms and the selector, all zero BF16
        drafter = sandbox / "tiny-dflash2"
        drafter.mkdir()
        shapes = {"fc.weight": [32, 96], "hidden_norm.weight": [32], "norm.weight": [32], "candidate_selector.hidden_projection.weight": [32, 32],
                  "candidate_selector.predecessor_codebook": [4, 32], "candidate_selector.successor_codebook": [4, 32]}
        header, at = {}, 0
        for name, shape in shapes.items():
            size = 2 * math.prod(shape)
            header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + size]}
            at += size
        head = json.dumps(header).encode()
        (drafter / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + bytes(at))
        (drafter / "config.json").write_text(json.dumps({"num_hidden_layers": 0, "hidden_size": 32, "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 32,
                                                         "intermediate_size": 32, "sliding_window": 128, "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-6,
                                                         "vocab_size": 4, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 3,
                                                                                            "selector_rank": 32, "selector_top_k": 2, "target_layer_ids": [1]}}), encoding="utf-8")
        r = run([str(prepare), "dflash2-pack", str(drafter / "model.safetensors"), str(drafter / "config.json"), str(drafter / "drafter.pack"), "--q4_0"], env, root)
        check("bin/strata-prepare packs a DFlash2 drafter", r["rc"] == 0 and "6 tensors, 0.0 MB" in r["stdout"] and (drafter / "drafter.pack").stat().st_size == 7680,
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        # a one-file GGUF of two F32 tensors, one of them the n-gram table: the repack keeps the other and names the table's file
        def text(value: str) -> bytes:
            return struct.pack("<Q", len(value)) + value.encode()
        head = struct.pack("<4sIQQ", b"GGUF", 3, 2, 1) + text("general.architecture") + struct.pack("<I", 8) + text("qwen35moe")
        for name, offset in (("token_embd.weight", 0), ("per_layer_token_embd.weight", 32)):
            head += text(name) + struct.pack("<IQIQ", 1, 4, 0, offset)
        head += bytes(-len(head) % 32)
        tiny_gguf = sandbox / "tiny-mac.gguf"
        tiny_gguf.write_bytes(head + struct.pack("<4f", 1, 2, 3, 4) + bytes(16) + struct.pack("<4f", 5, 6, 7, 8))
        listing = ("import sys\nsys.path.insert(0, '.')\nfrom strata_control import gguf_preflight\nd = gguf_preflight.directory(sys.argv[1])\n"
                   "print(d.metadata['general.architecture'], [(t.name, t.type_name, t.offset, t.bytes) for t in d.tensors])\n")
        r = run([str(python), "-c", listing, str(tiny_gguf)], env, root)
        check("bin/strata-gguf lists a GGUF's tensors", r["rc"] == 0
              and "qwen35moe [('token_embd.weight', 'F32', 0, 16), ('per_layer_token_embd.weight', 'F32', 32, 16)]" in r["stdout"],
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        fitting = ("import sys\nsys.path.insert(0, '.')\nfrom strata_control import fit_label, gpu_fit, own_path_fit, vram_fit\n"
                   "cards = [{'index': 0, 'name': 'NVIDIA GeForce RTX 4090', 'vendor': 'nvidia', 'vram_gb': 24.0},\n"
                   "         {'index': 1, 'name': 'NVIDIA GeForce RTX 3090', 'vendor': 'nvidia', 'vram_gb': 24.0}]\n"
                   "q36 = own_path_fit.inputs(own_path_fit.FAMILY_NAME, 'UD-Q4_K_XL')\n"
                   "print(gpu_fit.options(80.0, 64.0, cards)['recommended'], fit_label.label(63.0, 31.0, 32.0),\n"
                   "      vram_fit.plan('Gyro-M', 8.0, 32768).prefill, own_path_fit.recommended(q36, 11.94, own_path_fit.MENU))\n")
        r = run([str(python), "-c", fitting], env, root)
        check("bin/strata-fit answers the fit rules", r["rc"] == 0 and r["stdout"].strip() == "split fits 512 32768",
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        r = run([str(prepare), "metal-repack", "--shard1", str(tiny_gguf), "--out", str(sandbox / "tiny-metal.gguf"), "--verify"], env, root)
        check("bin/strata-prepare repacks a GGUF for the Metal engine", r["rc"] == 0 and "1 tensors (1 dense, 0 expert)" in r["stdout"]
              and "verify: 1 tensors, SHA-256 identical" in r["stdout"] and "n-gram table: " in r["stdout"] and (sandbox / "tiny-metal.gguf").stat().st_size == 32768,
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        canonical_pack = sandbox / "tiny-canonical-pack"
        r = run([str(prepare), "strata-pack", "build", "--gguf", str(tiny_gguf), "--out", str(canonical_pack), "--layers", "0", "--skip-hash"], env, root)
        if r["rc"] == 0:
            r = run([str(prepare), "strata-pack", "verify", "--gguf", str(tiny_gguf), "--out", str(canonical_pack), "--expert-every", "0"], env, root)
        check("bin/strata-prepare builds and verifies a canonical pack", r["rc"] == 0 and "verify: 2 tensors, 8 elements, 0 bad" in r["stdout"],
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        r = run([str(prepare), "inspect", str(tiny_gguf)], env, root)
        check("bin/strata-prepare tells what a GGUF is", r["rc"] == 0 and "n-gram/per-layer embeddings        0.00B     0.00   32.00  F32 100%" in r["stdout"]
              and "Strata: Qwen3.6-35B-A3B (architecture 'qwen35moe')" in r["stdout"],
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])
        fetched = sandbox / "tiny-mtp-fetch"
        (fetched / "tensors").mkdir(parents=True)
        r = run([str(prepare), "mtp-fetch", "verify", "--out", str(fetched)], env, root)
        check("bin/strata-prepare checks a draft layer's tensors against their pins", r["rc"] == 3 and r["stderr"].count("MTP tensor missing or corrupt: mtp.") == 31,
              rc=r["rc"], output=r["stdout"].strip()[-300:], stderr=r["stderr"].strip()[-300:])

        r = run([*strata, "doctor"], env, root)
        check("doctor", r["rc"] == 0, rc=r["rc"], output=r["stdout"].strip()[:600])

        r = run([*strata, "profile", "list"], env, root)
        check("profile list", r["rc"] == 0, rc=r["rc"], output=r["stdout"].strip()[:300])

        r = run([*strata, "install"], env, root)
        # since 0.2.4 the Terminal carries setup.py: with no keyboard it stops at the first question, in plain words and with a non-zero code
        # (an older Terminal without the installer answers rc 5 "no installer")
        stopped = r["rc"] not in (0, None) and ("no installer" in r["stderr"] or "setup stopped" in (r["stdout"] + r["stderr"]).lower())
        check("install stops without a keyboard (or without an installer)", stopped, rc=r["rc"], stderr=r["stderr"].strip()[:300],
              output=r["stdout"].strip()[-300:])

        # serve on the mock engine: a fake run config (the mock never loads it), a free port, a chat answer
        cfg_dir = sandbox / "cfg"
        cfg_dir.mkdir()
        (cfg_dir / "engine.exe").write_bytes(b"not an engine")
        (cfg_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        cfg = cfg_dir / "strata-mock.json"
        cfg.write_text(json.dumps({"exe": str(cfg_dir / "engine.exe"), "tokenizer": str(cfg_dir / "tokenizer.json"),
                                   "args": [], "model_name": "mock"}), encoding="utf-8")
        port = free_port()
        log = sandbox / "serve.log"
        with log.open("wb") as lf:
            proc = subprocess.Popen([*strata, "serve", "--profile", str(cfg), "--engine", "mock",
                                     "--port", str(port), "--host", "127.0.0.1"],
                                    env=env, cwd=str(root), stdout=lf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
        health = None
        deadline = time.time() + 60
        while time.time() < deadline and proc.poll() is None:
            try:
                status, body = http(f"http://127.0.0.1:{port}/health", timeout=3)
                if status == 200:
                    health = body
                    break
            except OSError:
                time.sleep(0.5)
        check("serve: /health", health is not None, port=port, body=(health or "")[:200],
              exited=proc.poll(), log=log.read_text(errors="replace")[-600:] if health is None else "")
        if health is not None:
            status, models = http(f"http://127.0.0.1:{port}/v1/models")
            check("serve: /v1/models", status == 200, body=models[:200])
            status, chat = http(f"http://127.0.0.1:{port}/v1/chat/completions",
                                {"model": "mock", "messages": [{"role": "user", "content": "hello"}],
                                 "max_tokens": 16})
            text = ""
            try:
                msg = json.loads(chat)["choices"][0]["message"]
                text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            except (ValueError, KeyError, IndexError, TypeError):
                pass
            check("serve: chat answer", status == 200 and bool(text.strip()), answer=text[:200], body=chat[:400])
            r = run([*strata, "status", "--url", f"http://127.0.0.1:{port}", "--json"], env, root)
            try:
                read = json.loads(r["stdout"]).get("ok") is True
            except ValueError:
                read = False
            check("status: bin/strata reads the telemetry", r["rc"] == 0 and read, rc=r["rc"], output=r["stdout"].strip()[:300],
                  stderr=r["stderr"].strip()[-300:])
            r = run([*strata, "connect", "--output", "json"], env, root)
            try:
                apps = len(json.loads(r["stdout"]).get("harnesses") or [])
            except ValueError:
                apps = 0
            check("connect: bin/strata lists the apps", r["rc"] == 0 and apps >= 8, rc=r["rc"], output=r["stdout"].strip()[:300])
    finally:
        if proc is not None:
            kill_tree(proc)
        if not a.keep:
            shutil.rmtree(sandbox, ignore_errors=True)
    results["ok"] = ok
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SMOKE " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
