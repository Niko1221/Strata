"""Model folders: find model files in folders on this computer, on the server or on another machine on the network,
browse folders, and copy a model to the server's model storage when it is not there yet."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import config
from .remote import NO_WINDOW, Remote

LIBRARY = config.HOME / "library.json"

# One script that runs the same way here and on a remote machine (python3 -c SCRIPT MODE PATH): it lists the
# folders under PATH ("browse") or every model-related file under PATH with its size ("scan"). Output: one JSON line.
WALKER = r'''
import json, os, sys, string
mode, path = (ARGS if "ARGS" in globals() else sys.argv[1:3])
path = os.path.expanduser(path or "~")
out = {"path": os.path.abspath(path)}
if mode == "roots":
    roots = [("Home", os.path.expanduser("~"))]
    if sys.platform == "darwin" and os.path.isdir("/Volumes"):
        roots += [(n, "/Volumes/" + n) for n in sorted(os.listdir("/Volumes")) if not n.startswith(".")]
    elif os.name == "nt":
        roots += [(d + ":", d + ":\\") for d in string.ascii_uppercase if os.path.exists(d + ":\\")]
    else:
        roots += [(p, p) for p in ("/mnt", "/media", "/srv", "/data", "/models") if os.path.isdir(p)]
        roots.append(("/", "/"))
    out["roots"] = roots
elif not os.path.isdir(path):
    out["error"] = "no such folder"
elif mode == "browse":
    dirs, models = [], 0
    try:
        for e in sorted(os.scandir(path), key=lambda e: e.name.lower()):
            if e.name.startswith("."):
                continue
            if e.is_dir(follow_symlinks=True):
                dirs.append(e.name)
            elif e.name.endswith((".gguf", ".strata", ".safetensors")):
                models += 1
    except OSError as err:
        out["error"] = str(err)
    out.update(parent=os.path.dirname(out["path"]), dirs=dirs, model_files=models, sep=os.sep)
else:
    files, base = [], out["path"]
    for root, dnames, fnames in os.walk(base, followlinks=True):
        dnames[:] = [d for d in dnames if not d.startswith(".")]
        if root[len(base):].count(os.sep) >= 5:
            dnames[:] = []
        for f in fnames:
            if f.endswith((".gguf", ".strata", ".safetensors")) or f == "config.json":
                p = os.path.join(root, f)
                try:
                    files.append([os.path.relpath(p, base).replace(os.sep, "/"), os.path.getsize(p)])
                except OSError:
                    pass
        if len(files) > 20000:
            break
    out["files"] = files
if "ARGS" in globals():
    RESULT = out
else:
    print(json.dumps(out))
'''


class ModelError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ locations
def location(cfg: dict, prof: dict, where: str) -> Remote | None:
    """None means "this computer"; otherwise a Remote for the server or a named machine."""
    if where == "this":
        return None
    if where == "server":
        return Remote(prof.get("ssh"))
    if where.startswith("machine:"):
        m = (cfg.get("machines") or {}).get(where[8:])
        if not m:
            raise ModelError(f"no machine named {where[8:]!r} in the settings")
        return Remote(m)
    raise ModelError(f"unknown location {where!r}")


def walker(cfg: dict, prof: dict, where: str, mode: str, path: str, timeout: float = 180) -> dict:
    rem = location(cfg, prof, where)
    if rem is None or rem.local:
        scope = {"ARGS": [mode, path], "__name__": "rigbench_walker"}
        exec(WALKER, scope)  # noqa: S102 - our own constant script
        return scope["RESULT"]
    else:
        rc, out, err = rem.run(f"python3 -c {shlex.quote(WALKER)} {mode} {shlex.quote(path)}", timeout=timeout,
                               login=False)
    line = out.strip().splitlines()[-1] if out.strip() else ""
    try:
        return json.loads(line)
    except ValueError:
        raise ModelError((err or out or "no answer").strip()[-300:] or f"exit code {rc}") from None


# ------------------------------------------------------------------------------------------------ models
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
QUANT = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ\d_[A-Z0-9_]+|Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|FP8|NVFP4|MXFP4|AWQ|GPTQ|INT[48]))"
                   r"(?=[-_.]|$)")


def quant_of(name: str) -> str:
    m = QUANT.search(re.sub(r"\.(gguf|strata)$", "", name))
    return m.group(1).upper() if m else ""


def group(files: list[list]) -> list[dict]:
    """Turn a flat file list into models: GGUF (shards joined, vision projectors attached), .strata, and
    Hugging Face folders (config.json + safetensors)."""
    by_dir: dict[str, list] = {}
    for rel, size in files:
        d, _, f = rel.rpartition("/")
        by_dir.setdefault(d, []).append((f, size))
    models = []
    for d, entries in by_dir.items():
        names = {f for f, _ in entries}
        if "config.json" in names and any(f.endswith(".safetensors") for f in names):
            size = sum(s for f, s in entries if f.endswith(".safetensors"))
            label = d.rpartition("/")[2] or "model"
            models.append({"name": label, "format": "Safetensors", "rel": d, "dir": d, "items": ["."], "size": size,
                           "parts": sum(f.endswith(".safetensors") for f in names), "quant": quant_of(label)})
            continue
        mmproj = [(f, s) for f, s in entries if f.endswith(".gguf") and "mmproj" in f.lower()]
        shards: dict[str, list] = {}
        for f, s in entries:
            if f.endswith(".strata"):
                models.append({"name": f[:-7], "format": "Strata", "rel": f"{d}/{f}".strip("/"), "dir": d,
                               "items": [f], "size": s, "parts": 1, "quant": quant_of(f)})
            elif f.endswith(".gguf") and "mmproj" not in f.lower():
                m = SHARD.search(f)
                shards.setdefault(f[:m.start()] if m else f[:-5], []).append((f, s))
        for base, parts in shards.items():
            parts.sort()
            items = [f for f, _ in parts] + [f for f, _ in mmproj]
            models.append({"name": base, "format": "GGUF", "rel": f"{d}/{parts[0][0]}".strip("/"), "dir": d,
                           "items": items, "size": sum(s for _, s in parts) + sum(s for _, s in mmproj),
                           "parts": len(parts), "quant": quant_of(base), "vision": bool(mmproj)})
    return sorted(models, key=lambda m: m["name"].lower())


def source_id(src: dict) -> str:
    return hashlib.sha1(f"{src.get('where')}|{src.get('path')}".encode()).hexdigest()[:10]


def model_id(sid: str, rel: str) -> str:
    return sid + "-" + hashlib.sha1(rel.encode()).hexdigest()[:10]


def folder_name(model: dict) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model["name"]).strip("-.")[:100] or "model"


def load_library() -> dict:
    try:
        return json.loads(LIBRARY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_library(lib: dict) -> None:
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    LIBRARY.write_text(json.dumps(lib, indent=1), encoding="utf-8")


def scan(cfg: dict, prof: dict, src: dict) -> dict:
    sid = source_id(src)
    entry = {"scanned": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": [], "error": None}
    try:
        res = walker(cfg, prof, src["where"], "scan", src["path"])
        if res.get("error"):
            entry["error"] = res["error"]
        entry["root"] = res.get("path")
        for m in group(res.get("files") or []):
            m["id"] = model_id(sid, m["rel"])
            entry["models"].append(m)
    except (ModelError, OSError, subprocess.SubprocessError) as e:
        entry["error"] = str(e)
    lib = load_library()
    lib[sid] = entry
    save_library(lib)
    return entry


def library(prof: dict) -> list[dict]:
    """Every model found in this profile's sources, each tagged with where it lives."""
    lib, out = load_library(), []
    for src in prof.get("model_sources") or []:
        sid = source_id(src)
        for m in (lib.get(sid) or {}).get("models", []):
            out.append({**m, "source": src.get("name"), "where": src["where"], "root": lib[sid].get("root")})
    return out


def find(prof: dict, mid: str) -> dict:
    for m in library(prof):
        if m["id"] == mid:
            return m
    raise ModelError("that model is not in the library any more; scan its folder again")


def join(root: str, *parts: str) -> str:
    sep = "\\" if (":" in root[:3] and "\\" in root) else "/"
    return sep.join([root.rstrip("/\\")] + [p.strip("/") for p in parts if p and p != "."])


# ------------------------------------------------------------------------------------------------ server storage
def q_path(path: str) -> str:
    """Quote a path for the remote shell but keep a leading ~ working."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def store_path(server: Remote, prof: dict) -> str:
    store = prof.get("model_store") or "~/models"
    rc, out, err = server.run(f"mkdir -p {q_path(store)} && cd {q_path(store)} && pwd", timeout=30, login=False)
    if rc != 0 or not out.strip():
        raise ModelError(f"cannot use the model folder {store} on the server: {err.strip()[-200:]}")
    return out.strip().splitlines()[-1]


def on_server(cfg: dict, prof: dict, models: list[dict]) -> dict:
    """model id -> path on the server, for models that are already there (in a server folder, or copied before)."""
    found = {m["id"]: join(m["root"], m["rel"]) for m in models if m["where"] == "server"}
    others = [m for m in models if m["where"] != "server"]
    if not others:
        return found
    server = Remote(prof.get("ssh"))
    store = prof.get("model_store") or "~/models"
    names = " ".join(shlex.quote(folder_name(m)) for m in others)
    rc, out, _ = server.run(f"cd {q_path(store)} 2>/dev/null && for f in {names}; do [ -d \"$f\" ] && "
                            f"printf '%s\\t%s\\t%s\\n' \"$f\" \"$(du -sbL \"$f\" | cut -f1)\" \"$PWD\"; done",
                            timeout=30, login=False)
    sizes = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[1].isdigit():
            sizes[parts[0]] = (int(parts[1]), parts[2])
    for m in others:
        hit = sizes.get(folder_name(m))
        if hit and hit[0] >= m["size"]:
            found[m["id"]] = server_model_path(hit[1], m)
    return found


def server_model_path(store: str, m: dict) -> str:
    """Where the engine should be pointed: the folder for safetensors, the first file otherwise."""
    folder = f"{store}/{folder_name(m)}"
    return folder if m["format"] == "Safetensors" else f"{folder}/{m['items'][0]}"


def copy_to_server(cfg: dict, prof: dict, m: dict, log=print, progress=None, stop_flag=None) -> str:
    """Stream the model's files (tar over SSH) into <model storage>/<name> on the server. A partial copy lives in
    .<name>.partial and is renamed only when it is complete."""
    server = Remote(prof.get("ssh"))
    store = store_path(server, prof)
    name = folder_name(m)
    final, partial = f"{store}/{name}", f"{store}/.{name}.partial"
    rc, out, _ = server.run(f"df -Pk {shlex.quote(store)} | tail -1", timeout=30, login=False)
    try:
        free = int(out.split()[3]) * 1024
        if free < m["size"] + (2 << 30):
            raise ModelError(f"not enough space in {store}: {free / 2**30:.1f} GiB free, "
                             f"{m['size'] / 2**30:.1f} GiB needed plus 2 GiB spare")
    except (IndexError, ValueError):
        pass
    server.run(f"rm -rf {shlex.quote(partial)} && mkdir -p {shlex.quote(partial)}", timeout=60, login=False)
    src_dir = join(m["root"], m["dir"]) if m["format"] != "Safetensors" else join(m["root"], m["rel"])
    items = m["items"]
    src = location(cfg, prof, m["where"])
    if src is None or src.local:
        src_argv = ["tar", "-C", src_dir, "-cf", "-"] + items
    else:
        src_argv = src.argv(f"tar -C {shlex.quote(src_dir)} -cf - " + " ".join(shlex.quote(i) for i in items),
                            login=False)
    dst_argv = server.argv(f"tar -C {shlex.quote(partial)} -xf -", login=False)
    log(f"copying {m['name']} ({m['size'] / 2**30:.1f} GiB) from {m['source']} to {final}")
    p_src = subprocess.Popen(src_argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             creationflags=NO_WINDOW, env=src.env if src is not None else None)
    p_dst = subprocess.Popen(dst_argv, stdin=p_src.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             creationflags=NO_WINDOW, env=server.env)
    p_src.stdout.close()
    t0, last_log = time.time(), 0.0
    cancelled = False
    while p_dst.poll() is None:
        time.sleep(2)
        if stop_flag is not None and stop_flag.is_set():
            cancelled = True
            for p in (p_src, p_dst):
                p.kill()
            break
        _, o, _ = server.run(f"du -sb {shlex.quote(partial)} 2>/dev/null | cut -f1", timeout=20, login=False)
        try:
            done = int(o.strip().splitlines()[-1])
        except (IndexError, ValueError):
            continue
        rate = done / max(time.time() - t0, 0.1)
        if progress:
            progress({"label": f"Copying {m['name']}", "done": done, "total": m["size"], "rate": rate})
        if time.time() - last_log > 15:
            last_log = time.time()
            log(f"  {done / 2**30:.1f} of {m['size'] / 2**30:.1f} GiB, {rate / 2**20:.0f} MiB/s")
    p_src.wait()
    err = (p_src.stderr.read() + p_dst.stderr.read()).decode("utf-8", "replace").strip()
    if cancelled or p_src.returncode or p_dst.returncode:
        server.run(f"rm -rf {shlex.quote(partial)}", timeout=120, login=False)
        if progress:
            progress(None)
        raise ModelError("copy stopped" if cancelled else f"copy failed: {err[-300:]}")
    rc, _, e = server.run(f"rm -rf {shlex.quote(final)} && mv {shlex.quote(partial)} {shlex.quote(final)}",
                          timeout=120, login=False)
    if rc:
        raise ModelError(f"could not finish the copy: {e.strip()[-200:]}")
    if progress:
        progress(None)
    secs = time.time() - t0
    log(f"copied in {secs:.0f} s ({m['size'] / max(secs, 0.1) / 2**20:.0f} MiB/s)")
    return server_model_path(store, m)
