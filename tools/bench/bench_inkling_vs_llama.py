#!/usr/bin/env python3
"""Strata vs llama.cpp (CPU) vs llama.cpp (Vulkan): one model file, one workload, one machine.

    python tools/bench/bench_inkling_vs_llama.py run --machine CFG.json --out DIR [--rounds N] [--arms a,b]
                                                      [--cells short,4k,16k] [--temps 0] [--max-tokens 256]
    python tools/bench/bench_inkling_vs_llama.py summary --out DIR
    python tools/bench/bench_inkling_vs_llama.py quality --machine CFG.json --out DIR

Every arm reads the same GGUF file, with the same context, the same prompt texts, the same sampler, the same output
cap and one request at a time.  Each round starts every arm fresh (the model is too big to keep two loaded) and the
arm order rotates, so a warm page cache or a hot card does not decide the result.  The rates are the engines' own
timings (prompt and decode tok/s); the latencies are the client's clock.  The card's memory use is read while the
engine runs.  Raw rows: <out>/raw/<arm>.jsonl, the tables: <out>/summary.md, everything: <out>/results.json.

--timeout is the server's silence limit during a request, not a limit on the whole request: a streaming server sends
a chunk every few seconds, so a slow request keeps going as long as it keeps talking.  A request that is cut off
that way is a failed row, and the summary counts it and names it.

The machine file:

    {
      "strata_cfg": "terminal/strata-inkling-2-mini-gsq-rco-iq3_s.json",
      "python": "terminal/.venv/bin/python",
      "llama_server": {"cpu": "nix run .#llama-cpu --", "vulkan": "nix run .#llama-vulkan --"},
      "llama_base_args": ["-np", "1", "--no-webui", "--jinja", "-fa", "auto", "--special"],
      "llama_args": {"cpu": ["-ngl", "0"], "vulkan": []},
      "context": 32768,
      "threads": 12,
      "api_key": "",
      "arms": [
        {"name": "strata", "kind": "strata"},
        {"name": "llama-cpu", "kind": "llama", "variant": "cpu"},
        {"name": "llama-vulkan", "kind": "llama", "variant": "vulkan"}
      ]
    }

A relative path is relative to the repository.  The model file is not in the machine file: the harness reads the
file the Strata run config names (`--native`) and gives that same file to every arm.  A "gguf" key is a second name
for the same file; when it names another one, the run is refused.

An arm of kind "strata" starts the Terminal's server with the run config (a copy of it, with the arm's
"config_override" applied: its keys are put in the config, and "remove_args" takes those options out of the copy).
An arm of kind "llama" starts llama.cpp with the base arguments and the variant's own.

Every arm reads the same prompt text.  The Strata arm asks its server a question and the server renders the model's
template; the llama.cpp arms are given that same rendered text as a raw completion (llama.cpp's Inkling chat parser
drops the answer when the prompt already opened the text turn, which is what Strata's server does).  The rendering
is done with the Strata server's own renderer, so the text is the same by construction.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TERMINAL = REPO / "terminal"
sys.path.insert(0, str(TERMINAL / "tools"))
sys.path.insert(0, str(TERMINAL))
from ab_engine import PROMPTS, long_prompt  # noqa: E402  the same short questions and word list the other benches use

DEFAULT_PORT = 8191
CELLS = {"short": 0, "4k": 4096, "16k": 16384}
SHORT_MAX_TOKENS = 100
VRAM_SLACK_MIB = 256          # how much of the card may still be busy before the next arm starts
QUALITY_PROMPTS = (
    "Write a short story about a lighthouse keeper.",
    "Write a Python function that parses a CSV file into a list of dicts, with tests.",
)


# ---- small helpers --------------------------------------------------------------------------------------------

def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data) -> None:
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def http_json(url, body=None, timeout=3600, headers=None):
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def strip_flag(args, flag: str) -> list[str]:
    """`args` without the option `flag` and the value after it."""
    out: list[str] = []
    index = 0
    while index < len(args):
        if str(args[index]) == flag:
            index += 2 if index + 1 < len(args) and not str(args[index + 1]).startswith("--") else 1
            continue
        out.append(args[index])
        index += 1
    return out


def key_of(value) -> str:
    """The API key a config or a machine file names; "" when there is none ("none" means none)."""
    if value is None or isinstance(value, (list, tuple)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "none" else text


def server_command(value) -> list[str]:
    """The command that starts a llama.cpp server: a path to the binary, or a whole command ("nix run .#llama-cpu --")."""
    text = str(value)
    return [text] if Path(text).exists() else shlex.split(text)


def normalise_machine(machine: dict) -> dict:
    """The machine file's paths: a relative one is relative to the repository, so the file works wherever the
    repository is checked out."""
    out = dict(machine)
    for key in ("gguf", "strata_cfg", "python", "serve"):
        value = out.get(key)
        if value and not Path(str(value)).is_absolute():
            out[key] = str(REPO / str(value))
    return out


# ---- the prompt both arms see --------------------------------------------------------------------------------------

# Inkling-2-Mini's own chat_template.jinja ends at <|end_message|>: the model then opens its own turn, which at the
# thinking level 0 is a thinking turn (the answer comes after it, or the reply is empty).  Strata's server ends the
# prompt with an explicit visible-text turn (serve/inkling_dialect.py: finish_prompt), so the llama.cpp arms are
# given that same prompt text: the harness renders it with the server's own renderer and sends it as a raw
# completion (llama.cpp's Inkling chat parser wants the model to open its own turn, and drops the answer when the
# prompt already opened the text turn).


def check_paths(machine: dict, arms: list[dict]) -> None:
    """The files the run needs must be there, and the machine file must say which arms it wants."""
    for arm in arms:
        if arm.get("kind") != "strata":
            continue
        config = Path(str(machine["strata_cfg"]))
        if not config.is_file():
            raise SystemExit(f"[bench] the Strata run config is not there: {config}. "
                             f"Run the setup (./setup.sh --backend hip) first, or fix \"strata_cfg\" in the machine file.")


def model_of_config(cfg: dict) -> str | None:
    """The model file a run config names (`--native`, the way the Strata engine reads a GGUF)."""
    args = [str(a) for a in (cfg.get("args") or [])]
    for flag in ("--native", "--model"):
        if flag in args:
            at = args.index(flag)
            if at + 1 < len(args):
                return args[at + 1]
    return None


def context_of_config(cfg: dict) -> int | None:
    """The context a run config asks the engine for (`--max-context`)."""
    args = [str(a) for a in (cfg.get("args") or [])]
    if "--max-context" in args:
        at = args.index("--max-context")
        if at + 1 < len(args):
            try:
                return int(args[at + 1])
            except ValueError:
                return None
    return None


# ---- the card and the host ------------------------------------------------------------------------------------

def rocm_used_mib(text: str) -> int | None:
    """The used VRAM in MiB from `rocm-smi --showmeminfo vram --csv` (the header names the column and its unit)."""
    rows = [row.strip() for row in text.splitlines() if row.strip()]
    if not rows:
        return None
    header = [name.strip() for name in rows[0].split(",")]
    index = next((i for i, name in enumerate(header) if "used" in name.lower()), None)
    if index is None:
        return None
    for row in (rows[1:] or rows):
        cells = [cell.strip().strip('"') for cell in row.split(",")]
        if len(cells) <= index:
            continue
        try:
            number = float(cells[index])
        except ValueError:
            continue
        return int(number / 2 ** 20) if "(b)" in header[index].lower() else int(number)
    return None


def vram_used_mib() -> tuple[int, str]:
    """The card's used VRAM in MiB, and where the number came from: the amdgpu driver's own counter (Linux, no tool
    needed), then rocm-smi, then nvidia-smi.  (-1, "") when no card can be read."""
    used: list[int] = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        try:
            used.append(int((card / "device" / "mem_info_vram_used").read_text().strip()) // (1024 * 1024))
        except (OSError, ValueError):
            continue
    if used:
        return sum(used), "amdgpu sysfs"
    for command, source, parse in (
            (["rocm-smi", "--showmeminfo", "vram", "--csv"], "rocm-smi", rocm_used_mib),
            (["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], "nvidia-smi", None)):
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode != 0:
            continue
        value = parse(done.stdout) if parse else next((int(n) for n in re.findall(r"\d+", done.stdout)), None)
        if value is not None:
            return value, source
    return -1, ""


def proc_tree_rss_bytes(pid: int) -> int:
    """The resident memory of a process tree, read from /proc (Linux): the process and every process below it."""
    children: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    page = os.sysconf("SC_PAGE_SIZE")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            tail = stat[stat.rfind(")") + 2:].split()      # the fields after the comm field, which may hold spaces
            children.setdefault(int(tail[1]), []).append(int(entry.name))
            rss[int(entry.name)] = int(tail[21]) * page     # field 24: rss, in pages
        except (OSError, ValueError, IndexError):
            continue
    total = 0
    stack = [pid]
    while stack:
        current = stack.pop()
        total += rss.get(current, 0)
        stack.extend(children.get(current, []))
    return total


def system_used_bytes() -> int:
    """The system's used memory in bytes, from /proc/meminfo (Linux): MemTotal - MemAvailable.

    The same definition on every machine, so the numbers from two runs can be compared."""
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            values[key] = int(rest.split()[0]) * 1024
        return values["MemTotal"] - values["MemAvailable"]
    except (OSError, ValueError, KeyError, IndexError):
        return 0


class Sampler(threading.Thread):
    """The card's and the host's memory use while an engine runs."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop_flag = False
        self.vram = 0
        self.vram_source = ""
        self.rss = 0
        self.sys_used = 0

    def run(self) -> None:
        while not self.stop_flag:
            vram, source = vram_used_mib()
            if vram >= 0:
                self.vram = max(self.vram, vram)
                self.vram_source = source
            self.rss = max(self.rss, proc_tree_rss_bytes(self.pid))
            self.sys_used = max(self.sys_used, system_used_bytes())
            time.sleep(1.0)


# ---- one engine's server --------------------------------------------------------------------------------------

class Server:
    """One engine's server: its command, its config, its log, its life."""

    def __init__(self, machine: dict, arm: dict, out: Path, port: int):
        self.machine = machine
        self.arm = arm
        self.out = out
        self.port = port
        self.process = None
        self.log = None
        self.command: list[str] = []
        self.config: dict = {}
        self.load_s = None
        self.sampler = Sampler(0)

    # the Strata arm: the run config, with the arm's override applied
    def strata_config(self) -> dict:
        config = read_json(self.machine["strata_cfg"])
        override = dict(self.arm.get("config_override") or {})
        removed = [str(flag) for flag in (override.pop("remove_args", None) or [])]
        config.update(override)
        for flag in removed:
            config["args"] = strip_flag(config.get("args") or [], flag)
            if isinstance(config.get("user_args"), list):
                config["user_args"] = strip_flag(config["user_args"], flag)
        config["port"] = self.port
        config["log"] = str(self.out / f"engine-{self.arm['name']}.txt")
        return config

    def api_key(self) -> str:
        return key_of(self.config.get("api_key")) or key_of(self.machine.get("api_key"))

    def command_line(self) -> list[str]:
        machine, arm = self.machine, self.arm
        if arm["kind"] == "llama":
            variant = arm.get("variant", "cpu")
            server = server_command(machine["llama_server"][variant])
            base = [*machine.get("llama_base_args", [])]
            extra = [*machine.get("llama_args", {}).get(variant, []), *arm.get("args", [])]
            return [*server, "-m", machine["gguf"], "--host", "127.0.0.1", "--port", str(self.port),
                    "-c", str(machine.get("context", 32768)), "-t", str(machine.get("threads", 0)),
                    *base, *extra]
        self.config = self.strata_config()
        path = self.out / f"strata-cfg-{arm['name']}.json"
        write_json(path, self.config)
        serve = Path(machine.get("serve") or (TERMINAL / "serve"))
        python = machine.get("python") or sys.executable
        return [python, str(serve / "server.py"), "--engine", "strata", "--config", str(path), "--port", str(self.port)]

    def start(self, timeout: float = 5400) -> None:
        self.command = self.command_line()
        self.log = (self.out / f"server-{self.arm['name']}-{int(time.time())}.txt").open("w", encoding="utf-8")
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, PYTHONIOENCODING="utf-8"), start_new_session=True,
                                        cwd=str(TERMINAL if self.arm["kind"] == "strata" else REPO))
        started = time.time()
        self.sampler = Sampler(self.process.pid)
        self.sampler.start()
        while time.time() - started < timeout:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server exited with {self.process.returncode}; see {self.log.name}")
            try:
                answer = http_json(f"http://127.0.0.1:{self.port}/health", timeout=5)
                if answer.get("status", "ok") == "ok" and answer.get("loaded", True):
                    if self.process.poll() is not None:
                        raise RuntimeError(f"the server exited with {self.process.returncode}; see {self.log.name}")
                    break
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f"the server was not ready in {timeout:.0f} s; see {self.log.name}")
        self.load_s = round(time.time() - started, 1)

    def stop(self) -> None:
        self.sampler.stop_flag = True
        if self.process and self.process.poll() is None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                self.process.terminate()
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    self.process.kill()
                self.process.wait(timeout=60)
        if self.log:
            self.log.close()
        time.sleep(3)


# ---- the requests ----------------------------------------------------------------------------------------------

def stream_request(machine: dict, body: dict, path: str = "/v1/chat/completions",
                   timeout: float = 3600, api_key: str = "") -> dict:
    """One streaming request: the engines' own timings and the client's clocks (time to the first token, to the
    first answer, and the whole request).  The chat endpoint puts the text in choice.delta, the completions
    endpoint in choice.text."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(f"http://127.0.0.1:{machine.get('port', DEFAULT_PORT)}{path}",
                                     data=json.dumps(body).encode(), headers=headers)
    started = time.monotonic()
    ttft = None
    first_answer = None
    pieces: list[str] = []
    usage: dict = {}
    timings: dict = {}
    finish = None
    error = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or choice.get("text") or ""
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (content or reasoning) and ttft is None:
                        ttft = time.monotonic() - started
                    if content and first_answer is None:
                        first_answer = time.monotonic() - started
                    if content:
                        pieces.append(content)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as failure:
        error = f"{type(failure).__name__}: {failure}"
    total = time.monotonic() - started
    prompt_n = usage.get("prompt_tokens") or timings.get("prompt_n")
    output_n = usage.get("completion_tokens") or timings.get("predicted_n")
    prompt_s = (timings.get("prompt_ms") or 0) / 1000 or None
    decode_s = (timings.get("predicted_ms") or 0) / 1000 or None
    return {
        "status": "failed" if error else ("truncated" if finish == "length" else "completed"),
        "error": error,
        "finish_reason": finish,
        "prompt_n": prompt_n,
        "cached_n": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n"),
        "output_n": output_n,
        "prompt_ms": timings.get("prompt_ms"),
        "decode_ms": timings.get("predicted_ms"),
        "prompt_tps": timings.get("prompt_per_second"),
        "decode_tps": timings.get("predicted_per_second"),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "first_answer_s": round(first_answer, 3) if first_answer is not None else None,
        "total_s": round(total, 3),
        "prompt_s": round(prompt_s, 3) if prompt_s else None,
        "decode_s": round(decode_s, 3) if decode_s else None,
        "text": "".join(pieces)[:400],
    }


def request_body(prompt: str, max_tokens: int, temperature: float, seed: int, think: bool) -> dict:
    """The request the Strata arm gets: the chat endpoint, with the thinking level named as the template's own word
    ("none" or "low"), because Inkling's chat_template.jinja reads reasoning_effort and ignores enable_thinking:
    llama.cpp would otherwise put the default 0.9 in the prompt and answer with thinking only, while Strata's
    server maps enable_thinking false to the same "none"."""
    body = {"model": "bench", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed, "stream": True, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": think, "reasoning_effort": "low" if think else "none"},
            "stream_options": {"include_usage": True}}
    if temperature > 0:
        body["top_k"] = 20
        body["top_p"] = 0.95
    return body


def completion_body(prompt_text: str, max_tokens: int, temperature: float, seed: int) -> dict:
    """The request a llama.cpp arm gets: the same prompt text, read as a raw completion.  llama.cpp's Inkling chat
    parser wants the model to open its own turn, and drops the answer when the prompt already opened the text turn
    (which is what Strata's server does), so those arms read the prompt the server renders instead of asking it to
    render one.  The stop is the model's own end of turn."""
    body = {"model": "bench", "prompt": prompt_text, "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "stream": True, "cache_prompt": False, "stop": ["<|end_message|>"]}
    if temperature > 0:
        body["top_k"] = 20
        body["top_p"] = 0.95
    return body


def template_path(machine: dict) -> Path:
    """The chat template the Strata server renders with: the one the setup exported with the tokenizer."""
    tokenizer = Path(read_json(machine["strata_cfg"]).get("tokenizer") or "")
    return tokenizer / "chat_template.jinja"


def render_prompt(machine: dict, prompt: str, think: bool) -> str:
    """The prompt the Strata server renders for this question, rendered here with the server's own renderer, so the
    llama.cpp arms read the very same text."""
    from serve import frontend, inkling_dialect
    template = frontend.ChatTemplate(str(template_path(machine)))
    kwargs = {"enable_thinking": think, "reasoning_effort": "low" if think else "none"}
    tk = inkling_dialect.template_kwargs(kwargs)
    thinking = bool(tk["enable_thinking"])
    return inkling_dialect.finish_prompt(
        template.render(inkling_dialect.prepare_messages([{"role": "user", "content": prompt}],
                                                         has_tools=False, thinking=thinking),
                        tools=None, **tk),
        has_tools=False, thinking=thinking)


def arm_request(arm: dict, machine: dict, prompt: str, max_tokens: int, temperature: float, seed: int,
                think: bool, rendered: str | None = None) -> tuple[str, dict]:
    """The endpoint and the body an arm gets: the chat endpoint for Strata, the completions endpoint with the
    rendered prompt for llama.cpp."""
    if arm.get("kind") == "llama":
        text = rendered if rendered is not None else render_prompt(machine, prompt, think)
        return ("/v1/completions", completion_body(text, max_tokens, temperature, seed))
    return ("/v1/chat/completions", request_body(prompt, max_tokens, temperature, seed, think))


class Prompts:
    """The prompt texts, the same for every arm: the short questions, and the word list at the wanted size.  The
    tokens per word are measured once (two tiny requests) so the long cells are about the wanted token count."""

    def __init__(self, tokens_per_word: float | None = None):
        self.tokens_per_word = tokens_per_word or 1.3
        self.calibrated = tokens_per_word is not None

    def calibrate(self, machine: dict, arm: dict, api_key: str = "") -> None:
        samples = []
        for words in (200, 800):
            path, body = arm_request(arm, machine, long_prompt(words), 1, 0.0, 1, False)
            answer = stream_request(machine, body, path, timeout=1800, api_key=api_key)
            if answer.get("prompt_n"):
                samples.append((words, answer["prompt_n"]))
        if len(samples) == 2:
            words, tokens = samples[-1]
            self.tokens_per_word = tokens / words
        self.calibrated = True

    def cell(self, name: str, tag: str) -> list[tuple[str, str]]:
        """(question, prompt) of one cell: the short questions, or the word list at the cell's size.  The tag is the
        same for every arm and every round: the prompt text must not depend on who reads it."""
        if name == "short":
            return [(f"{index}", prompt) for index, prompt in enumerate(PROMPTS)]
        tokens = CELLS[name]
        words = max(50, int(tokens / self.tokens_per_word))
        return [(name, f"[bench {tag}]\n" + long_prompt(words))]


# ---- the run ---------------------------------------------------------------------------------------------------

def cells_of(args) -> list[str]:
    return [name.strip() for name in args.cells.split(",") if name.strip()]


def arms_of(machine: dict, wanted: str) -> list[dict]:
    arms = machine.get("arms") or []
    names = [name.strip() for name in wanted.split(",") if name.strip()]
    return [arm for arm in arms if not names or arm["name"] in names]


def model_file_info(path) -> dict:
    """The model file's path, size and mtime: enough to show that every arm read the same file."""
    try:
        stat = Path(path).stat()
    except OSError:
        return {"path": str(path), "size": None, "mtime": None}
    return {"path": str(Path(path).resolve()), "size": stat.st_size, "mtime": int(stat.st_mtime)}


def strata_engine_info(cfg: dict) -> dict:
    """What the run config's engine says about itself: the version and the card it was built for (BUILD.json beside
    the binary).  Empty when the engine is a component reference (the update feed's package)."""
    exe = str(cfg.get("exe") or "")
    if not exe or exe.startswith("component:"):
        return {}
    build = Path(exe).parent / "BUILD.json"
    try:
        data = json.loads(build.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"exe": exe}
    return {"exe": exe, "version": data.get("version"), "archs": data.get("archs"), "rocm": data.get("rocm")}


def llama_version(server: str) -> str:
    try:
        done = subprocess.run([*server_command(server), "--version"], capture_output=True, text=True, timeout=180,
                              cwd=str(REPO))
    except (OSError, subprocess.SubprocessError):
        return ""
    text = (done.stdout or done.stderr).strip()
    return next((line.strip() for line in text.splitlines() if line.startswith("version:")), text.splitlines()[0] if text else "")


def wait_vram_free(baseline_mib: int, timeout: float = 120.0) -> int:
    """Wait until the card is back to its baseline (the last engine's memory is gone), so the next arm starts on a
    free card.  The VRAM read at the end is returned."""
    deadline = time.time() + timeout
    used, source = vram_used_mib()
    while used >= 0 and used > baseline_mib + VRAM_SLACK_MIB and time.time() < deadline:
        time.sleep(2)
        used, source = vram_used_mib()
    return used


def check_same_model(machine: dict, arms: list[dict]) -> list[dict]:
    """Every engine must read the same model file.  The Strata run config names the file the engine reads (`--native`);
    that is the file every arm uses, so the comparison is on one file by construction.  A "gguf" in the machine file
    is a second name for the same file: when it names another one, the run is refused."""
    notes = []
    named = None
    for arm in arms:
        if arm.get("kind") != "strata":
            continue
        config = read_json(machine["strata_cfg"])
        named = model_of_config(config)
        notes.append({"arm": arm["name"], "model": named, "context": context_of_config(config)})
    wanted = named or machine.get("gguf")
    if not wanted:
        raise SystemExit("[bench] the run config does not name a model file (no --native); the machine file needs \"gguf\".")
    gguf = Path(str(wanted))
    if not gguf.is_file():
        raise SystemExit(f"[bench] the model file is not there: {gguf}")
    given = machine.get("gguf")
    same = not given or Path(str(given)).resolve() == gguf.resolve()
    if not same and not machine.get("allow_different_model"):
        raise SystemExit(f"[bench] the machine file names {given}, but the Strata engine reads {gguf}. "
                         f"Every engine must read the same file; fix \"gguf\" in the machine file "
                         f"(or set \"allow_different_model\": true to run anyway).")
    machine["gguf"] = str(gguf)
    for note in notes:
        note["same_file"] = same
    machine["model_file"] = model_file_info(gguf)
    wanted_context = machine.get("context")
    for note in notes:
        got = note.get("context")
        if wanted_context and got and got != wanted_context:
            raise SystemExit(f"[bench] the arm {note['arm']} runs with a context of {got} tokens, not {wanted_context}. "
                             f"Every arm must run with the same context; fix \"context\" in the machine file.")
    return notes


def write_prompt(out: Path, cell: str, index: str, rendered: str) -> None:
    """The prompt text, as the file: what the Strata server renders from the question and what the llama.cpp arms
    read."""
    folder = out / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{cell}-{index}" if cell != "short" else f"short-{index}"
    (folder / f"{name}.txt").write_text(rendered, encoding="utf-8")


def saved_tokens_per_word(out: Path) -> float | None:
    """The tokens per word an earlier run measured on this model: the long cells' prompts are then the same text in
    every phase, and the slow measurement (two requests) is paid once."""
    results = out / "results.json"
    if not results.exists():
        return None
    try:
        value = read_json(results).get("tokens_per_word")
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return float(value) if value else None


def run(args) -> int:
    machine = normalise_machine(read_json(args.machine))
    machine["port"] = args.port
    out = Path(args.out).resolve()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    arms = arms_of(machine, args.arms)
    cells = cells_of(args)
    temperatures = [float(value) for value in args.temps.split(",") if value.strip()]
    check_paths(machine, arms)
    notes = check_same_model(machine, arms)
    write_json(out / "machine.json", machine)
    prompts = Prompts(saved_tokens_per_word(out))
    commands: dict = {}
    versions: dict = {}
    baseline_vram, vram_source = vram_used_mib()
    baseline_sys = system_used_bytes()
    for arm in arms:
        if arm.get("kind") == "llama":
            versions[arm["name"]] = llama_version(machine["llama_server"][arm.get("variant", "cpu")])
    for round_index in range(args.start_round, args.start_round + args.rounds):
        order = arms[round_index % len(arms):] + arms[:round_index % len(arms)]
        for arm in order:
            server = Server(machine, arm, out, args.port)
            try:
                server.start(timeout=args.ready_timeout)
                commands.setdefault(arm["name"], server.command)
                write_json(out / "commands.json", commands)
                if arm.get("kind") == "strata":
                    versions.setdefault(arm["name"], strata_engine_info(server.config))
                if not prompts.calibrated:
                    prompts.calibrate(machine, arm, server.api_key())
                for cell in cells:
                    for temperature in temperatures:
                        for index, prompt in prompts.cell(cell, f"c{cell} t{temperature}"):
                            cap = SHORT_MAX_TOKENS if cell == "short" else args.max_tokens
                            rendered = render_prompt(machine, prompt, args.think)
                            path, body = arm_request(arm, machine, prompt, cap, temperature, args.seed, args.think,
                                                     rendered)
                            answer = stream_request(machine, body, path,
                                                    timeout=args.timeout, api_key=server.api_key())
                            answer.update(arm=arm["name"], round=round_index, cell=cell, temp=temperature, question=index,
                                          vram_peak_mib=server.sampler.vram, vram_source=server.sampler.vram_source,
                                          rss_peak_bytes=server.sampler.rss, sys_used_bytes=server.sampler.sys_used,
                                          load_s=server.load_s)
                            write_prompt(out, cell, index, rendered)
                            with (out / "raw" / f"{arm['name']}.jsonl").open("a", encoding="utf-8") as stream:
                                stream.write(json.dumps(answer, ensure_ascii=False) + "\n")
                            print(f"{arm['name']} r{round_index} {cell} t{temperature} "
                                  f"prompt {answer['prompt_tps']} tok/s decode {answer['decode_tps']} tok/s "
                                  f"ttft {answer['ttft_s']} s total {answer['total_s']} s "
                                  f"[{answer['status']}]", flush=True)
            except Exception as failure:  # noqa: BLE001 - one arm's failure must not stop the others
                print(f"ERROR {arm['name']} r{round_index}: {failure!r}", flush=True)
                with (out / "raw" / "errors.txt").open("a", encoding="utf-8") as stream:
                    stream.write(f"{arm['name']} r{round_index} {failure!r}\n")
            finally:
                server.stop()
                wait_vram_free(baseline_vram)
    write_json(out / "commands.json", commands)
    write_json(out / "versions.json", versions)
    summarize(out, machine, {"notes": notes, "versions": versions,
                              "tokens_per_word": round(prompts.tokens_per_word, 4),
                              "baseline_vram_mib": baseline_vram, "vram_source": vram_source,
                              "baseline_sys_used_bytes": baseline_sys})
    print(f"\nThe tables are in {out / 'summary.md'}")
    return 0


# ---- the tables ------------------------------------------------------------------------------------------------

def numbers(rows: list[dict], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row.get(key) is not None]


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": round(statistics.fmean(values), 2), "median": round(statistics.median(values), 2),
            "min": round(min(values), 2), "max": round(max(values), 2)}


def read_rows(out: Path) -> list[dict]:
    rows = []
    for path in sorted((out / "raw").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def cell_order(name: str) -> int:
    """The cells in the order they are read: the short questions, then the long prompts."""
    return list(CELLS).index(name) if name in CELLS else len(CELLS)


def summarize(out: Path, machine: dict | None = None, extra: dict | None = None) -> dict:
    rows = read_rows(out)
    cells = sorted({row.get("cell") for row in rows if row.get("cell")}, key=cell_order)
    temps = sorted({row.get("temp") for row in rows if row.get("temp") is not None})
    arms = sorted({row.get("arm") for row in rows if row.get("arm")})
    summaries = []
    for arm in arms:
        for cell in cells:
            for temperature in temps:
                chosen = [row for row in rows if row.get("arm") == arm and row.get("cell") == cell
                          and row.get("temp") == temperature and row.get("status") != "failed"]
                failed = [row for row in rows if row.get("arm") == arm and row.get("cell") == cell
                          and row.get("temp") == temperature and row.get("status") == "failed"]
                if not chosen and not failed:
                    continue
                summaries.append({"arm": arm, "cell": cell, "temp": temperature,
                                  "prompt_tps": stats(numbers(chosen, "prompt_tps")),
                                  "decode_tps": stats(numbers(chosen, "decode_tps")),
                                  "ttft_s": stats(numbers(chosen, "ttft_s")),
                                  "first_answer_s": stats(numbers(chosen, "first_answer_s")),
                                  "total_s": stats(numbers(chosen, "total_s")),
                                  "output_n": stats(numbers(chosen, "output_n")),
                                  "prompt_n": stats(numbers(chosen, "prompt_n")),
                                  "failed": len(failed),
                                  "failed_errors": sorted({str(row.get("error") or "") for row in failed})[:2]})
    sessions = []
    for arm in arms:
        chosen = [row for row in rows if row.get("arm") == arm]
        if not chosen:
            continue
        sessions.append({"arm": arm, "load_s": max(numbers(chosen, "load_s") or [0]),
                         "vram_peak_mib": int(max(numbers(chosen, "vram_peak_mib") or [-1])),
                         "rss_peak_gib": round(max(numbers(chosen, "rss_peak_bytes") or [0]) / 2 ** 30, 2),
                         "sys_used_gib": round(max(numbers(chosen, "sys_used_bytes") or [0]) / 2 ** 30, 2),
                         "requests": len(chosen)})
    result = {"machine": machine or {}, "rows": rows, "summaries": summaries, "sessions": sessions, **(extra or {})}
    write_json(out / "results.json", result)
    (out / "summary.md").write_text(summary_markdown(result), encoding="utf-8")
    return result


def cell_of(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "-"


def summary_markdown(result: dict) -> str:
    lines = ["# Strata vs llama.cpp (CPU) vs llama.cpp (Vulkan)", ""]
    rows = result["rows"]
    machine = result.get("machine") or {}
    if machine:
        model = machine.get("model_file") or {}
        lines += ["## What was run", "",
                  f"- model file: `{machine.get('gguf', '')}`",
                  f"- model file size: {model.get('size', '?')} bytes",
                  f"- Strata run config: `{machine.get('strata_cfg', '')}`",
                  f"- context: {machine.get('context', '')} tokens, one request at a time, "
                  f"threads: {machine.get('threads', '')}",
                  ""]
    if rows:
        lines += ["## Every arm, every cell", "",
                  "| arm | cell | temp | n | failed | prompt tok/s (median) | decode tok/s (mean / median / min / max) | "
                  "TTFT s (median) | first answer s (median) | total s (median) | output tokens (median) |",
                  "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
        for summary in result["summaries"]:
            decode = summary["decode_tps"]
            lines.append("| {arm} | {cell} | {temp} | {n} | {failed} | {prompt} | {mean} / {median} / {low} / {high} | {ttft} | "
                         "{answer} | {total} | {output} |".format(
                             arm=summary["arm"], cell=summary["cell"], temp=summary["temp"], n=summary["decode_tps"]["n"],
                             failed=summary.get("failed", 0),
                             prompt=cell_of(summary["prompt_tps"]["median"]),
                             mean=cell_of(decode["mean"]), median=cell_of(decode["median"]),
                             low=cell_of(decode["min"]), high=cell_of(decode["max"]),
                             ttft=cell_of(summary["ttft_s"]["median"]), answer=cell_of(summary["first_answer_s"]["median"]),
                             total=cell_of(summary["total_s"]["median"]), output=cell_of(summary["output_n"]["median"])))
        broken = [(summary["arm"], summary["cell"], summary.get("failed_errors") or [])
                  for summary in result["summaries"] if summary.get("failed")]
        if broken:
            lines += ["", "The requests that were cut off:", ""]
            for arm, cell, errors in broken:
                for error in errors:
                    lines.append(f"- `{arm}` {cell}: {error[:200]}")
        baseline = result.get("baseline_sys_used_bytes") or 0
        lines += ["", "## The card and the host, per arm", "",
                  "| arm | requests | model load s | peak VRAM MiB | peak RSS GiB | system used GiB | "
                  "system used above the start GiB |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for session in result["sessions"]:
            lines.append("| {arm} | {requests} | {load} | {vram} | {rss} | {sys} | {delta} |".format(
                arm=session["arm"], requests=session["requests"], load=session["load_s"],
                vram=session["vram_peak_mib"], rss=session["rss_peak_gib"], sys=session["sys_used_gib"],
                delta=round(session["sys_used_gib"] - baseline / 2 ** 30, 2) if baseline else "-"))
        lines += ["", "The rates are the engines' own timings; the latencies are the client's clock.  A row with "
                      "n = 0 means the arm did not finish that cell.  The raw rows are in `raw/`."]
    else:
        lines += ["No rows yet: run the `run` mode first."]
    return "\n".join(lines) + "\n"


def quality(args) -> int:
    """The same two questions on every arm, greedy, and how far the answers agree (an observation, not a claim)."""
    machine = normalise_machine(read_json(args.machine))
    machine["port"] = args.port
    out = Path(args.out).resolve()
    (out / "quality").mkdir(parents=True, exist_ok=True)
    arms = arms_of(machine, args.arms)
    check_paths(machine, arms)
    check_same_model(machine, arms)
    answers: dict = {}
    for arm in arms:
        server = Server(machine, arm, out, args.port)
        try:
            server.start(timeout=args.ready_timeout)
            texts = []
            for prompt in QUALITY_PROMPTS:
                path, body = arm_request(arm, machine, prompt, 200, 0.0, 1, False)
                answer = stream_request(machine, body, path, api_key=server.api_key())
                texts.append(answer.get("text") or "")
            answers[arm["name"]] = texts
            (out / "quality" / f"{arm['name']}.txt").write_text("\n\n====\n\n".join(texts), encoding="utf-8")
        except Exception as failure:  # noqa: BLE001 - one arm's failure must not stop the others
            print(f"ERROR {arm['name']}: {failure!r}", flush=True)
        finally:
            server.stop()
            wait_vram_free(vram_used_mib()[0])
    write_json(out / "quality" / "answers.json", answers)
    print(f"\nThe answers are in {out / 'quality'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line: run, summary, quality."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(dest="mode", required=True)
    runner = modes.add_parser("run", help="measure every arm")
    runner.add_argument("--machine", required=True, help="the machine file (paths, flags, arms)")
    runner.add_argument("--out", required=True, help="where the run writes its rows, tables and logs")
    runner.add_argument("--rounds", type=int, default=3, help="how many times every arm runs (default: 3)")
    runner.add_argument("--start-round", type=int, default=0, help="the first round's number (to add rounds later)")
    runner.add_argument("--arms", default="", help="only these arms (comma-separated names; default: all of them)")
    runner.add_argument("--cells", default="short,4k,16k", help="which workloads: short, 4k, 16k")
    runner.add_argument("--temps", default="0", help="the temperatures (comma-separated; default: 0, greedy)")
    runner.add_argument("--max-tokens", type=int, default=256, help="the answer's cap (the short cell uses 100)")
    runner.add_argument("--seed", type=int, default=1, help="the sampler's seed")
    runner.add_argument("--think", action="store_true", help="let the model think (the default is thinking off)")
    runner.add_argument("--port", type=int, default=DEFAULT_PORT, help="the port the servers listen on")
    runner.add_argument("--ready-timeout", type=float, default=5400, help="how long a server may take to load")
    runner.add_argument("--timeout", type=float, default=3600,
                        help="how long the server may stay silent during one request (the socket's read limit: a "
                             "streaming server sends a chunk every few seconds, so a slow request keeps going; a "
                             "request cut off this way is a failed row)")
    summarizer = modes.add_parser("summary", help="write the tables from the raw rows")
    summarizer.add_argument("--out", required=True, help="the run's folder")
    checker = modes.add_parser("quality", help="the same two questions on every arm")
    checker.add_argument("--machine", required=True, help="the machine file (paths, flags, arms)")
    checker.add_argument("--out", required=True, help="where the answers are written")
    checker.add_argument("--arms", default="", help="only these arms (comma-separated names; default: all of them)")
    checker.add_argument("--port", type=int, default=DEFAULT_PORT, help="the port the servers listen on")
    checker.add_argument("--ready-timeout", type=float, default=5400, help="how long a server may take to load")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "run":
        return run(args)
    if args.mode == "summary":
        out = Path(args.out).resolve()
        previous = {}
        try:
            previous = read_json(out / "results.json")
        except (OSError, ValueError):
            pass
        summarize(out, previous.get("machine"),
                  {key: previous[key] for key in ("notes", "versions", "tokens_per_word", "baseline_vram_mib",
                                                 "vram_source", "baseline_sys_used_bytes") if key in previous})
        return 0
    return quality(args)


if __name__ == "__main__":
    sys.exit(main())
