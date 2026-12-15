"""Compare layer and tensor splitting with one local Qwen4-35B CUDA executable.

From terminal/, with both GPUs free and the CUDA runtime on PATH, use a trusted
two-GPU MTP run profile (1 x 512K, 4 x 512K or 8 x 256K, absolute asset paths).

    python tools/qwen4_pair.py --profile run.json --exe strata.exe --draft mtp --sampling profile --run
    python tools/qwen4_pair.py --profile run.json --exe strata.exe --draft dflash2 --pack draft.pack --sampling greedy --run

Without --run only the workload is checked. No downloads or API server. DFlash2
uses the pinned pack, shipped vocabulary and one group on Layer Split because
the layer pipeline with two groups does not draft per slot. Use an unmodified
environment without experimental engine switches. Profile sampling uses the
configured seed or 123 if unset. Reports omit paths, prompts
and output text. Redirect stdout to save the JSON.

Each side gets fresh cold prompts, a repeat of each prompt (checkpoint
reuse required), then simultaneous distinct short prompts for all slots.
PP divides uncached input tokens by summed engine read seconds. TG counts
tokens after each first token over the first-to-last arrival span across all
streams. Wall throughput includes prompt processing and all output tokens.
VRAM is whole-device usage sampled every 100 ms, including other processes.
A configured context is not a full-context fill test. Greedy exact token
agreement is diagnostic unless --require-exact is set. --require-vram-parity
fails if either card peaks higher with tensor splitting. Drafting and floating
point reduction order can change even greedy output.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from serve.server_parts.http_api import SAMPLING_ALIASES, sampling_defaults_from_config

TENSOR_FLAG = "--tensor-parallel"
CONTEXT = {1: 524288, 4: 524288, 8: 262144}
SAMPLER = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
           "seed", *SAMPLING_ALIASES, *SAMPLING_ALIASES.values()}


class CheckError(Exception):
    """Only fixed messages or public metric names go to the report."""


def check(ok, message):
    if not ok:
        raise CheckError(message)


def value(args, flag):
    check(args.count(flag) == 1 and args.index(flag) + 1 < len(args), f"Expected exactly one {flag}")
    return args[args.index(flag) + 1]


def workload(cfg, opt):
    n = cfg["parallel"]
    check(n in CONTEXT and int(value(cfg["args"], "--max-context")) == CONTEXT[n], "Unexpected profile geometry")
    check(opt.rounds >= 1 and opt.tokens > 1 and 1024 <= opt.prompt <= CONTEXT[n] - opt.tokens,
          "Need at least one round, two output tokens and 1024 input tokens within context")
    check((opt.draft == "dflash2") == bool(opt.pack), "Supply --pack for DFlash2 only")
    check(not opt.require_exact or opt.sampling == "greedy", "Exact checks require greedy sampling")
    sampler = {"temperature": 0}
    if opt.sampling == "profile":
        block = cfg.get("sampling")
        check(isinstance(block, dict) and block.keys() <= SAMPLER, "Unsupported profile sampling settings")
        try:
            sampler = sampling_defaults_from_config(cfg)
        except (SystemExit, ValueError, OverflowError):
            # Config diagnostics include raw values. Never echo the profile.
            raise CheckError("Invalid profile sampling settings") from None
        check("temperature" in sampler and all(math.isfinite(x) for x in sampler.values()),
              "Expected finite profile sampling settings including temperature")
        sampler.setdefault("seed", 123)
    groups = dict(layer=1 if n == 1 or opt.draft == "dflash2" else 2, tensor=1 if n == 1 else 2)
    return dict(slots=n, groups=groups, context=CONTEXT[n], draft=opt.draft, sampling=opt.sampling,
                sampler=sampler, prompt=opt.prompt, tokens=opt.tokens, rounds=opt.rounds)


def prepare(cfg, opt, spec, server, drafting, temp):
    cfg = dict(cfg, exe=str(opt.exe), cwd=str(temp), args=list(cfg["args"]), env=dict(cfg.get("env", {})))
    if opt.pack:
        cfg["drafting"] = "dflash2"
        for name in ("STRATA_BATCH_MTP", "STRATA_PIPED_MTP"):
            cfg["env"].pop(name, None)
        args = cfg["args"]
        if spec["slots"] > 1:
            args.remove("--batch-mtp")
        args[args.index("--spec") + 1] = "6"
        args.extend(["--draft-model", str(opt.pack), "--draft-tap", "block-input",
                     "--mtp-draft-vocab", str(drafting.shipped_vocab())])

    plans = {}
    # Mask inherited/profile settings during planning and drop the mask before launch.
    cfg["env"]["STRATA_EP2"] = "0"
    for mode in ("layer", "tensor"):
        if mode == "tensor":
            cfg["args"].append(TENSOR_FLAG)
        if spec["slots"] > 1:
            cfg["args"][cfg["args"].index("--batch-groups") + 1] = str(spec["groups"][mode])
        args = server.engine_args(cfg, str(opt.exe), announce=False)
        env = server.child_env(cfg, offline=True)
        env.pop("STRATA_EP2", None)
        if opt.draft == "none":
            # Native packs require a verify window even without a drafter.
            args = drafting.strip_mtp_flags(args)
            if "--spec" not in args:
                args.extend(["--spec", "2"])
            args.extend(["--suffix-draft", "0"])
            for name in ("STRATA_BATCH_MTP", "STRATA_PIPED_MTP"):
                env.pop(name, None)
        check(not any(arg in args for arg in ("--expert-profile-save", "--session-save", "--draft-costs")),
              "Use a profile without persistent writes")
        plans[mode] = args, env
    layer, base = plans["layer"]
    tensor, other = plans["tensor"]
    validate_args(layer, tensor, spec)
    if opt.pack:
        check(Path(value(tensor, "--draft-model")).resolve() == opt.pack and
              value(tensor, "--draft-tap") == "block-input" and
              Path(value(tensor, "--mtp-draft-vocab")).resolve() == drafting.shipped_vocab().resolve(),
              "DFlash2 asset selection changed")
    cards = [int(i) for i in base["CUDA_VISIBLE_DEVICES"].split(",")]
    check(len(set(cards)) == len(cards) == 2 and "STRATA_EP2" not in base and
          base == other, "Unmatched engine environments or GPU order")
    return plans, cards


def validate_args(layer, tensor, spec):
    split = int(value(layer, "--layer-split"))
    pos = layer.index("--layer-split")
    matched = layer[:pos] + layer[pos+2:]
    if spec["slots"] > 1:
        for mode, args in (("layer", layer), ("tensor", tensor)):
            check(int(value(args, "--batch-groups")) == spec["groups"][mode], "Batch groups changed")
        matched[matched.index("--batch-groups") + 1] = value(tensor, "--batch-groups")
    check(tensor.count("--tensor-parallel") == 1 and "--tp" not in tensor, "Expected one tensor selector")
    check(0 < split < 40 and [a for a in tensor if a != "--tensor-parallel"] == matched, "Unmatched split arguments")
    n = spec["slots"]
    check(int(value(tensor, "--max-context")) == spec["context"], "Context changed")
    if n > 1:
        check(int(value(tensor, "--batch")) == n,
              "Batch geometry changed")
    for name in ("--pack", "--native", "--kv", "--kv-resident", "--prefill", "--vram-reserve-mib"):
        value(tensor, name)
    if spec["draft"] == "mtp":
        check(value(tensor, "--spec") == "2" and "--mtp" in tensor and "--draft" not in tensor and (n == 1 or "--batch-mtp" in tensor),
              "Expected MTP launch")
    elif spec["draft"] == "none":
        check(not {"--mtp", "--batch-mtp", "--draft", "--draft-model"}.intersection(tensor)
              and value(tensor, "--spec") == "2" and value(tensor, "--suffix-draft") == "0",
              "Expected undrafted launch")
    else:
        check("--mtp" not in tensor and "--batch-mtp" not in tensor and value(tensor, "--draft") == "dflash2"
              and value(tensor, "--draft-fallback") == "none" and value(tensor, "--spec") == "6",
              "Expected DFlash2 alone")


def ready(info, log, mode, args, spec):
    n = spec["slots"]
    expected = dict(context=spec["context"], batch_slots=n, batch_groups=spec["groups"][mode],
                    kv=value(args, "--kv"), kv_resident=int(value(args, "--kv-resident")),
                    prefill_cap=int(value(args, "--prefill")), experts=10240, expert_slots=10240,
                    drafting="off" if spec["draft"] == "none" else spec["draft"],
                    mtp_max={"none": 0, "mtp": 2, "dflash2": 6}[spec["draft"]])
    actual = {"batch_slots": 1, "batch_groups": 1, **info}
    for key, want in expected.items():
        check(actual.get(key) == want, f"{mode} unexpected INFO {key}")
    if mode == "tensor":
        check(info.get("tp_size") == 2 and info.get("tp_transport") in ("mapped-host", "p2p"),
              "Missing tensor ranks or transport")
        expected["transport"] = info["tp_transport"]
    else:
        split = int(value(args, "--layer-split"))
        check(info.get("tp_size", 1) == 1 and f"session [{split}, 40)" in log, "Missing layer split")
        expected["layer_split"] = split
    marker = "draft layer loaded" if spec["draft"] == "mtp" else "DFlash2 drafter on"
    if spec["draft"] != "none":
        check(marker in log and (n == 1 or f": {n} slot drafters on CUDA" in log), f"{mode} drafter not loaded")
    width = re.search(r"ep2: expert width (256|512)", log)
    expected["expert_width"] = int(width[1]) if width else None
    if spec["draft"] == "mtp":
        rank = re.search(r"slot drafters on CUDA([01])", log)
        # These profiles use the last layer stage or the primary solo TP device.
        expected["mtp_rank"] = int(rank[1]) if rank else int(mode == "layer")
    expected["vram_reserve_mib"] = int(value(args, "--vram-reserve-mib"))
    expected["expert_cache_mib"] = int(info["expert_cache_mib"])
    expected["spec"] = int(value(args, "--spec"))
    return expected


def prompts(cfg, length):
    import strata_tokenizer as st

    path = Path(cfg["tokenizer"])

    def read(name):
        return json.loads((path / name).read_text(encoding="utf8"))

    meta, vocab = read("tokenizer.json"), read("vocab.json")
    tokens = [None] * len(vocab)
    for text, index in vocab.items():
        tokens[index] = text
    tok = st.Tokenizer(tokens, (path / "merges.txt").read_text(encoding="utf8").split("\n"),
                       read("token_type.json"), meta["pre"], meta["special_ids"], normalizer=meta.get("normalizer"))
    corpus = tok.encode((ROOT / "tools/piped_read_join_bench.py").read_text(encoding="utf8"))
    post = tok.encode("\nImplement a complete Python program for benchmarking concurrent text generation. "
                      "Include thorough documentation and tests.<|im_end|>\n<|im_start|>assistant\n<think>", parse_special=True)

    def make(n, slot, size=length):
        pre = tok.encode("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n"
                         f"Test {n}-{slot}. Review the following excerpt.\n", parse_special=True)
        offset = (n * 1741 + slot * 421) % len(corpus)
        need = size - len(pre) - len(post)
        check(need > 0, "Prompt too short")
        return pre + ((corpus[offset:] + corpus[:offset]) * (need // len(corpus) + 1))[:need] + post
    return make


def summarize(rows, size, tokens, repeat, drafted=True):
    for row in rows:
        check(row["generated"] == tokens and row["finish"] == "length", "Incomplete generation")
        check(row["prompt_read"] + row["reused"] == size and 0 < row["prompt_read"] <= size,
              "Invalid prompt accounting")
        check((row["reused"] > 0) == repeat, "Unexpected prompt reuse")
        check(row["prompt_ms"] > 0 and row["last"] > row["first"], "Missing timing")
        check(0 <= row["drafts_accepted"] <= row["drafts_offered"], "Invalid draft counts")
    check(any(r["drafts_offered"] for r in rows) == drafted, "Unexpected draft activity")
    check(max(r["first"] for r in rows) < min(r["last"] for r in rows), "Streams did not overlap")
    span = max(r["last"] for r in rows) - min(r["first"] for r in rows)
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    origin = min(r["start"] for r in rows)
    for r in rows:
        for key in ("start", "first", "last", "end"):
            r[key] -= origin
    return dict(pp=1000 * sum(r["prompt_read"] for r in rows) / sum(r["prompt_ms"] for r in rows),
                tg=len(rows) * (tokens - 1) / span, wall_tg=len(rows) * tokens / wall, rows=rows)


def batch(engine, inputs, spec, repeat=False):
    barrier = threading.Barrier(len(inputs))
    cancel = threading.Event()

    def one(ids):
        output = []
        barrier.wait(timeout=30)
        start = time.perf_counter()
        for token in engine.generate(ids, spec["tokens"], dict(spec["sampler"]), cancel):
            if token is not None:
                last = time.perf_counter()
                if not output:
                    first = last
                output.append(token)
        end = time.perf_counter()
        check(len(output) == spec["tokens"], "Wrong number of streamed tokens")
        stats = engine.last  # thread-local for batched requests
        row = {key: stats[key] for key in ("prompt_read", "reused", "prompt_ms", "generated", "finish",
                                          "drafts_accepted", "drafts_offered")}
        return dict(row, start=start, first=first, last=last, end=end, digest=hashlib.sha256(str(output).encode()).hexdigest())

    with ThreadPoolExecutor(len(inputs)) as pool:
        futures = [pool.submit(one, ids) for ids in inputs]
        try:
            rows = [f.result(timeout=1800) for f in futures]
        except FutureTimeout:
            cancel.set()
            engine.close()
            raise CheckError("Generation timed out") from None
    return summarize(rows, len(inputs[0]), spec["tokens"], repeat, spec["draft"] != "none")


@contextmanager
def memory(cards, result):
    # One long-lived poller. Require a complete pair before launch and continued sampling.
    first = threading.Event()
    counts = dict.fromkeys(cards, 0)
    peak, idle = {}, {}
    cmd = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits", "-lms", "100"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as proc:
        def collect():
            for line in proc.stdout:
                try:
                    card, mib = map(int, line.split(","))
                except ValueError:
                    return
                if card in counts:
                    counts[card] += 1
                    idle.setdefault(card, mib)
                    peak[card] = max(mib, peak.get(card, 0))
                    if all(counts.values()):
                        first.set()

        thread = threading.Thread(target=collect, daemon=True)
        thread.start()
        try:
            check(first.wait(15), "GPU baseline unavailable")
            yield
            check(thread.is_alive() and proc.poll() is None and min(counts.values()) > 2, "GPU monitor stopped")
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            thread.join(timeout=10)
        result.update(peak_mib=peak, idle_mib=idle, samples=counts)


def run(mode, plan, spec, cards, make, exe, temp, server):
    args, env = plan
    log = temp / (mode + ".log")
    result = {"cold": [], "repeat": [], "concurrent": []}
    with memory(cards, result):
        engine = server.StrataEngine(str(exe), args, cwd=str(temp), env=env, log=str(log))
        try:
            result["info"] = ready(engine.info, log.read_text(encoding="utf8", errors="replace"), mode, args, spec)
            check(engine.max_context == spec["context"] and (engine.batch or 1) == spec["slots"], "Reduced capacity")
            for n in range(spec["rounds"]):
                result["cold"].append(batch(engine, [make(n, 0)], spec))
                result["repeat"].append(batch(engine, [make(n, 0)], spec, repeat=True))
            if spec["slots"] > 1:
                for n in range(spec["rounds"]):
                    inputs = [make(spec["rounds"] + n, i, 256) for i in range(spec["slots"])]
                    result["concurrent"].append(batch(engine, inputs, spec))
        finally:
            engine.close()
    lines = log.read_text(encoding="utf8", errors="replace").splitlines()
    result["error_count"] = sum(bool(re.search(r"cuda(?: error|Error| failure)|cuda\w+ failed|non[- ]?finite|\b(?:nan|inf)\b", line, re.I))
                                for line in lines)
    return result


def compare(layer, tensor, spec):
    metrics = {}
    for name in ("cold", "repeat", "concurrent"):
        count = spec["slots"] if name == "concurrent" else 1
        if name == "concurrent" and count == 1:
            continue
        for trial in (layer, tensor):
            check(len(trial[name]) == spec["rounds"] and all(len(r["rows"]) == count for r in trial[name]),
                  "Missing rounds or slots")
        for metric in ("pp", "tg", "wall_tg"):
            samples = [[r[metric] for r in trial[name]] for trial in (layer, tensor)]
            a, b = map(statistics.median, samples)
            metrics[name + "_" + metric] = dict(layer=a, tensor=b, change_pct=100 * (b / a - 1),
                                                layer_range=[min(samples[0]), max(samples[0])],
                                                tensor_range=[min(samples[1]), max(samples[1])])
    check(all(a["rows"][0]["reused"] == b["rows"][0]["reused"]
              for a, b in zip(layer["repeat"], tensor["repeat"])),
          "Unmatched checkpoint reuse")
    check(layer["peak_mib"].keys() == tensor["peak_mib"].keys(), "GPU set changed")
    delta = {k: tensor["peak_mib"][k] - v for k, v in layer["peak_mib"].items()}
    if spec["sampling"] == "greedy":
        def hashes(trial):
            return [r["digest"] for b in trial["cold"] + trial["repeat"] + trial["concurrent"] for r in b["rows"]]
        a, b = hashes(layer), hashes(tensor)
        n = spec["rounds"]
        metrics["exact"] = dict(layer_repeat=a[:n] == a[n:2*n], tensor_repeat=b[:n] == b[n:2*n], cross_mode=a == b)
    return dict(metrics, peak_delta_mib=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--draft", choices=("none", "mtp", "dflash2"), required=True)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--sampling", choices=("profile", "greedy"), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--prompt", "--prompt-tokens", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--require-vram-parity", action="store_true")
    parser.add_argument("--run", action="store_true")
    opt = parser.parse_args()
    cfg = json.loads(opt.profile.read_text(encoding="utf-8-sig"))
    spec = workload(cfg, opt)
    report = dict(workload=spec, run=opt.run, tensor_flag=TENSOR_FLAG)
    if not opt.run:
        print(json.dumps(report))
        return 0
    opt.exe = opt.exe.resolve(strict=True)
    if opt.pack:
        opt.pack = opt.pack.resolve(strict=True)
    # Native diagnostic logs can contain local paths. Keep them private and ephemeral.
    with tempfile.TemporaryDirectory() as tmp, open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        temp = Path(tmp)
        os.environ.update(STRATA_KEEP_LEFTOVERS="1", STRATA_NO_ACQUIRE="1", STRATA_DATA_DIR=tmp,
                          STRATA_INSTALL_DIR=tmp, STRATA_COMPONENTS_DIR=tmp, STRATA_DRAFT_COSTS_DIR=tmp)
        from serve import server
        from strata_control import drafting

        report["engine_sha256"] = drafting.sha256_of(opt.exe)
        if opt.pack:
            report["draft_pack_sha256"] = drafting.sha256_of(opt.pack)
            check(report["draft_pack_sha256"] in (drafting.QWEN4_PACK_SHA256, drafting.QWEN4_CONVERTED_SHA256),
                  "Unexpected DFlash2 pack digest")
        plans, cards = prepare(cfg, opt, spec, server, drafting, temp)
        report["cards"] = cards
        make = prompts(cfg, spec["prompt"])
        for mode, plan in plans.items():
            check(report["engine_sha256"] == drafting.sha256_of(opt.exe), "Engine changed during benchmark")
            report[mode] = run(mode, plan, spec, cards, make, opt.exe, temp, server)
    result = compare(report["layer"], report["tensor"], spec)
    report["comparison"] = result
    print(json.dumps(report, allow_nan=False))
    return int(any(report[m]["error_count"] for m in ("layer", "tensor")) or
               (opt.require_exact and not all(result["exact"].values())) or
               (opt.require_vram_parity and max(result["peak_delta_mib"].values()) > 0))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckError as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(f"Benchmark failed ({type(exc).__name__}). Check the local model, profile, engine and GPU availability.")
