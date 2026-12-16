"""Hugging Face model and harness-adapter browser: the Python reference for `strata hub`.

The native Rust front end (`terminal/crates/strata-cli/src/hub.rs`) is used when it is built; a source checkout or an
installed Terminal without that binary uses this implementation through `strata_cli.native_cli.hub`.  Both commands have the
same options, output and download rules.  Listing and downloading never claims that the Strata engine can run a model: the
launch path still checks the architecture.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://huggingface.co"
USER_AGENT = "strata-cli/0.1"

try:                                                    # the same OS certificate store as the rest of Strata (strata_control/tls.py)
    from strata_control import tls
    tls.install()
except Exception:                                        # noqa: BLE001 - a thin checkout: Python's own store stays
    pass
MODEL_SUFFIXES = (".safetensors", ".bin", ".json", ".jinja", ".txt", ".model", ".tiktoken", ".py", ".pt")


class HubError(RuntimeError):
    """A message for the person, already in the style of the Rust command."""


def endpoint() -> str:
    return os.environ.get("STRATA_HF_ENDPOINT", ENDPOINT).rstrip("/")


def _get_json(url: str):
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as e:
        raise HubError(f"Hugging Face answered HTTP {e.code} for {url}: {e.reason}") from None
    except (OSError, ValueError) as e:
        raise HubError(f"could not reach {url}: {e}") from None
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeError, ValueError) as e:
        raise HubError(f"Hugging Face returned something that is not JSON: {e}") from None


def _tree_url(repo: str, revision: str) -> str:
    return (f"{endpoint()}/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}"
            "?recursive=true&expand=true")


def _models_url(opts: dict) -> str:
    pairs = [("limit", str(opts["limit"])), ("sort", "downloads"), ("direction", "-1")]
    pairs += [("author", org) for org in opts["org"]]
    pairs += [("filter", tag) for tag in opts["tag"]]
    if opts["gguf"]:
        pairs.append(("filter", "gguf"))
    if opts["abliterated"]:
        pairs.append(("filter", "abliterated"))
    if opts.get("search"):
        pairs.append(("search", opts["search"]))
    return f"{endpoint()}/api/models?{urllib.parse.urlencode(pairs)}"


def _list_help() -> str:
    return (
        "strata hub list [--org ORG]... [--tag TAG]... [--search TEXT] [--gguf] [--abliterated] [--limit N] [--json]\n\n"
        "Lists Hugging Face repositories.  --org openbmb lists OpenBMB's models, --org AtomicChat Atomic Chat's, and\n"
        "--tag harness-adapter the harness adapters (add --tag pi, --tag opencode, --tag omp or --tag codex to pick one).\n"
        "--abliterated adds the abliterated tag; --gguf keeps only repositories with GGUF files."
    )


def _download_help() -> str:
    return (
        "strata hub download REPO [--file GLOB]... [--merged] [--dest DIR] [--revision REV] [--dry-run] [--json]\n\n"
        "Downloads the model files of a repository (GGUF weights, or safetensors/configs, plus adapter files).  --file can be\n"
        "repeated to pick files (a pattern is matched against the path and the file name, e.g. --file '*.gguf' --file 'adapter/*').\n"
        "Without --file every .gguf is chosen; if there is none, the safetensors/config/tokenizer model files are.  Each file is\n"
        "written beside a .part while it comes, resumed on the next run, and checked against the repository's size and SHA-256.\n"
        "--merged keeps LoRA adapter files out (a name with 'lora', or a file under adapter/) and keeps the other selected\n"
        "GGUF files.  Use it with --file to pick one quantization of a harness adapter's merged GGUF variant.  The default folder\n"
        "is $STRATA_HUB_DIR or ./strata-hub/, under the repository's name."
    )


def _hub_help() -> str:
    return (
        "strata hub - browse and download models and harness adapters from Hugging Face\n\n"
        "usage:\n"
        "  strata hub list [--org ORG]... [--tag TAG]... [--search TEXT] [--gguf] [--abliterated] [--limit N] [--json]\n"
        "  strata hub files REPO [--revision REV] [--json]\n"
        "  strata hub download REPO [--file GLOB]... [--merged] [--dest DIR] [--revision REV] [--dry-run] [--json]\n"
        "  strata hub use PATH [extra launch arguments]\n\n"
        "examples:\n"
        "  strata hub list --org openbmb --gguf\n"
        "  strata hub list --org AtomicChat --gguf --tag harness-adapter\n"
        "  strata hub list --tag harness-adapter --tag pi\n"
        "  strata hub list --tag abliterated --search MiniCPM5\n"
        "  strata hub files openbmb/MiniCPM5-15B-A2.5B-GGUF\n"
        "  strata hub download openbmb/MiniCPM5-15B-A2.5B-GGUF --file '*Q4_K_M.gguf'\n"
        "  strata hub download harness-hub/Inkling-2-Mini-pi-adapted-GGUF --merged --file '*Q8_0.gguf'\n"
        "  strata hub use strata-hub/MiniCPM5-15B-A2.5B-GGUF\n\n"
        "A model the Strata engine cannot run is still listed and downloadable; `hub use` reports that when it starts\n"
        "the launch, and a harness adapter's LoRA files are fetched for a runtime that can apply them (merged GGUF\n"
        "variants are ordinary model files; --merged leaves the LoRA files out).  No network call is made until a hub\n"
        "command runs."
    )


def _flag_value(args: list[str], i: int, flag: str) -> tuple[str, int]:
    if i + 1 >= len(args):
        raise HubError(f"{flag} needs a value")
    return args[i + 1], i + 2


def _list(args: list[str]) -> int:
    opts = {"org": [], "tag": [], "search": None, "limit": 20, "gguf": False, "abliterated": False, "json": False}
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--org", "--author"):
            value, i = _flag_value(args, i, arg)
            opts["org"].append(value)
        elif arg in ("--tag", "--filter"):
            value, i = _flag_value(args, i, arg)
            opts["tag"].append(value)
        elif arg == "--search":
            opts["search"], i = _flag_value(args, i, arg)
        elif arg == "--limit":
            value, i = _flag_value(args, i, arg)
            try:
                opts["limit"] = max(1, min(1000, int(value)))
            except ValueError:
                raise HubError(f"--limit must be a number, not {value}") from None
        elif arg == "--gguf":
            opts["gguf"] = True
            i += 1
        elif arg == "--abliterated":
            opts["abliterated"] = True
            i += 1
        elif arg == "--json":
            opts["json"] = True
            i += 1
        elif arg in ("-h", "--help"):
            print(_list_help())
            return 0
        else:
            raise HubError(f"unknown option for `strata hub list`: {arg}")
    data = _get_json(_models_url(opts))
    if not isinstance(data, list):
        raise HubError("unexpected model list")
    if opts["json"]:
        print(json.dumps([{k: m.get(k) for k in ("id", "downloads", "likes", "tags", "gated", "pipeline_tag")} for m in data],
                         indent=2, ensure_ascii=False))
        return 0
    if not data:
        print("No models matched.")
        return 0
    print(f"{'repository':<58} {'downloads':>10} {'likes':>6}  tags")
    for model in data:
        tags = [t for t in model.get("tags") or [] if not t.startswith(("license:", "dataset:", "base_model:"))][:5]
        print(f"{str(model.get('id', '')):<58} {int(model.get('downloads') or 0):>10} {int(model.get('likes') or 0):>6}  {', '.join(tags)}")
    return 0


def _files(repo: str, revision: str) -> list[dict]:
    data = _get_json(_tree_url(repo, revision))
    if not isinstance(data, list):
        raise HubError("unexpected file list")
    return [f for f in data if isinstance(f, dict) and f.get("type") != "directory"]


def _files_command(args: list[str]) -> int:
    repo, revision, as_json = None, "main", False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-h", "--help"):
            print("strata hub files REPO [--revision REV] [--json]\n\nLists the files of a Hugging Face repository with size and SHA-256 (LFS files).")
            return 0
        if arg == "--revision":
            revision, i = _flag_value(args, i, arg)
        elif arg == "--json":
            as_json = True
            i += 1
        elif arg.startswith("--"):
            raise HubError(f"unknown option for `strata hub files`: {arg}")
        else:
            if repo is not None:
                raise HubError("hub files takes one repository")
            repo = arg
            i += 1
    if repo is None:
        raise HubError("hub files needs a repository, for example openbmb/MiniCPM5-15B-A2.5B-GGUF")
    files = _files(repo, revision)
    if as_json:
        print(json.dumps(files, indent=2, ensure_ascii=False))
    else:
        print(f"{'file':<52} {'bytes':>12}  sha256")
        for f in files:
            lfs = f.get("lfs") or {}
            print(f"{str(f.get('path', '')):<52} {int(f.get('size') or 0):>12}  {lfs.get('oid', '') if lfs else ''}")
    return 0


def _size_of(f: dict):
    lfs = f.get("lfs") or {}
    return lfs.get("size") if lfs else f.get("size")


def _select(files: list[dict], patterns: list[str]) -> list[dict]:
    if patterns:
        return [f for f in files if any(fnmatch.fnmatchcase(str(f.get("path", "")), p) or
                                        fnmatch.fnmatchcase(str(f.get("path", "")).rsplit("/", 1)[-1], p) for p in patterns)]
    if any(str(f.get("path", "")).lower().endswith(".gguf") for f in files):
        found = []
        for f in files:
            low = str(f.get("path", "")).lower()
            if low.endswith(".gguf") or low.endswith("adapter_model.safetensors") or low == "adapter_config.json" or low.startswith("adapter/"):
                found.append(f)
        return found
    return [f for f in files if str(f.get("path", "")).lower().endswith(MODEL_SUFFIXES)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_join(root: Path, relative: str) -> Path:
    if os.path.isabs(relative) or any(part in ("", ".", "..") for part in Path(relative).parts):
        raise HubError(f"refusing the repository path {relative!r} (it leaves the destination folder)")
    return root / relative


def _part_path(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def _already_complete(target: Path, f: dict) -> bool:
    size = _size_of(f)
    if size is None or not target.is_file() or target.stat().st_size != size:
        return False
    lfs = f.get("lfs") or {}
    return _sha256(target).lower() == str(lfs.get("oid", "")).lower() if lfs else True


def _fetch(url: str, target: Path, f: dict, quiet: bool) -> bool:
    if _already_complete(target, f):
        if not quiet:
            print(f"  already here: {target}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    part = _part_path(target)
    have = part.stat().st_size if part.is_file() else 0
    size = _size_of(f)
    if size is not None and have > size:
        part.unlink(missing_ok=True)
        have = 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=180)
    except urllib.error.HTTPError as e:
        raise HubError(f"HTTP {e.code} while downloading {url}: {e.reason}") from None
    except (OSError, ValueError) as e:
        raise HubError(f"could not download {url}: {e}") from None
    mode = "ab" if have and response.status == 206 else "wb"
    if mode == "wb":
        have = 0
    total = have
    last = time.monotonic()
    with part.open(mode) as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
            total += len(block)
            if not quiet and time.monotonic() - last >= 2:
                if size:
                    print(f"  {total / 1e9:.1f} / {size / 1e9:.1f} GB", file=sys.stderr)
                else:
                    print(f"  {total / 1e9:.1f} GB", file=sys.stderr)
                last = time.monotonic()
    got = part.stat().st_size
    if size is not None and got != size:
        raise HubError(f"{f.get('path')} delivered {got} of {size} bytes; the partial file is kept and the next run resumes it")
    lfs = f.get("lfs") or {}
    if lfs:
        actual = _sha256(part)
        if actual.lower() != str(lfs.get("oid", "")).lower():
            part.unlink(missing_ok=True)
            raise HubError(f"{f.get('path')} does not match the repository's SHA-256; the download was deleted")
    os.replace(part, target)
    if not quiet:
        print(f"  saved: {target}")
    return True


def _is_lora_adapter(path: str) -> bool:
    """A LoRA adapter file, not an ordinary model weight: a lora name or a file under an adapter/ directory."""
    parts = [part.lower() for part in path.replace("\\", "/").split("/") if part]
    if not parts:
        return False
    if any("lora" in part for part in parts):
        return True
    if any(part in ("adapter", "adapters") for part in parts[:-1]):
        return True
    return "adapter" in parts[-1]


def _download(args: list[str]) -> int:
    repo, revision, dest, patterns, as_json, dry, merged = None, "main", None, [], False, False, False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("-h", "--help"):
            print(_download_help())
            return 0
        if arg == "--revision":
            revision, i = _flag_value(args, i, arg)
        elif arg in ("--dest", "--output-dir"):
            value, i = _flag_value(args, i, arg)
            dest = Path(value)
        elif arg == "--file":
            value, i = _flag_value(args, i, arg)
            patterns.append(value)
        elif arg == "--merged":
            merged = True
            i += 1
        elif arg == "--json":
            as_json = True
            i += 1
        elif arg == "--dry-run":
            dry = True
            i += 1
        elif arg.startswith("--"):
            raise HubError(f"unknown option for `strata hub download`: {arg}")
        else:
            if repo is not None:
                raise HubError("hub download takes one repository")
            repo = arg
            i += 1
    if repo is None:
        raise HubError("hub download needs a repository")
    files = _select(_files(repo, revision), patterns)
    if merged:
        files = [f for f in files if not _is_lora_adapter(str(f.get("path", "")))]
        if not files:
            raise HubError(f"no merged model GGUF of {repo} matched (only LoRA/adapter files were selected); "
                           f"`strata hub files {repo}` lists them and `--file` can pick one")
    if not files:
        raise HubError(f"no file of {repo} matched; `strata hub files {repo}` lists them")
    total = sum(int(_size_of(f) or 0) for f in files)
    folder = dest or (Path(os.environ.get("STRATA_HUB_DIR", "strata-hub")) / repo.rsplit("/", 1)[-1])
    if dry:
        if as_json:
            print(json.dumps({"repo": repo, "revision": revision, "dest": str(folder), "bytes": total,
                              "files": [f.get("path") for f in files]}, indent=2, ensure_ascii=False))
        else:
            print(f"Would download {len(files)} file(s), {total / 1e9:.2f} GB, to {folder}")
            for f in files:
                print(f"  {str(f.get('path')):<56} {int(f.get('size') or 0):>12}")
        return 0
    if not as_json:
        print(f"Downloading {len(files)} file(s), {total / 1e9:.2f} GB, to {folder}")
    done = []
    for number, f in enumerate(files, 1):
        target = _safe_join(folder, str(f.get("path", "")))
        url = f"{endpoint()}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(str(f.get('path', '')), safe='/')}"
        if not as_json:
            print(f"[{number}/{len(files)}] {f.get('path')} ({int(f.get('size') or 0) / 1e9:.2f} GB)")
        fetched = _fetch(url, target, f, as_json)
        done.append({"path": f.get("path"), "bytes": f.get("size"), "sha256": (f.get("lfs") or {}).get("oid"),
                     "file": str(target), "downloaded": fetched})
    if as_json:
        print(json.dumps(done, indent=2, ensure_ascii=False))
    else:
        print(f"Done. Use it with: strata hub use {folder}")
    return 0


def _use(args: list[str]) -> int:
    if not args:
        raise HubError("hub use needs a folder or model file, for example: strata hub use strata-hub/MiniCPM5-15B-A2.5B-GGUF")
    path = args[0]
    if not Path(path).exists():
        raise HubError(f"{path} does not exist")
    from strata_cli import cli
    return cli.main(["launch", "--model-path", path, *args[1:]])


def run(args: list[str]) -> int:
    if not args:
        print(_hub_help())
        return 0
    command, rest = args[0], args[1:]
    try:
        if command in ("-h", "--help", "help"):
            print(_hub_help())
            return 0
        if command in ("list", "search"):
            return _list(rest)
        if command in ("files", "show"):
            return _files_command(rest)
        if command in ("download", "get"):
            return _download(rest)
        if command == "use":
            return _use(rest)
        raise HubError(f"unknown hub command {command}; try `strata hub --help`")
    except HubError as e:
        print(f"strata hub: {e}", file=sys.stderr)
        return 2
