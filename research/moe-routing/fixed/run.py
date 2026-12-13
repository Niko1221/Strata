"""Fixed-placement research pilot. Use an external resource guard on a quiet host."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ASSESS = HERE.parent / "assessment"
TASKS = HERE.parent / "tasks.json"
sys.path[:0] = [str(HERE), str(ASSESS)]
import placement
import moe_eval

PROTOCOL = moe_eval.load(HERE / "protocol.json")
ARMS = tuple(PROTOCOL["arms"])
WARMUP = "A bright orange kite flew over the field."
PROBE = "On a quiet winter morning we"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def save(path, obj):
    with path.open("xb") as out:
        out.write(encoded(obj))


def verify_digest(name, digest):
    if digest != PROTOCOL["sha256"][name]:
        raise ValueError("changed input: " + name)


def load_driver():
    """Apply the audited diagnostic delta to a disposable copy only."""
    source = ASSESS / "driver" / "stream_driver.py"
    patch = HERE / "driver.patch"
    verify_digest("driver", sha(source))
    verify_digest("driver.patch", sha(patch))
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / source.name
        target.write_bytes(source.read_bytes())
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index",
                        "--whitespace=error-all", str(patch)],
                       cwd=tmp, check=True, timeout=30)
        verify_digest("patched_driver", sha(target))
        spec = importlib.util.spec_from_file_location("fixed_driver", target)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
    return driver


def arguments(cfg, device):
    return [
        "--pack", cfg["pack"], "--native", cfg["trunk"], "--ple-gguf", cfg["ple"],
        "--gpu", device, "--spec", "2", "--suffix-draft", "0", "--lookup-max-t", "0",
        "--max-context", "512", "--prefill", "256", "--prompt-cache", "0",
        "--conversation-cache-mib", "0", "--kv", "int8", "--expert-profile", cfg["profile"],
        "--expert-cache", str(placement.ARGUMENT), "--vram-reserve-mib", "2048",
        "--mmap-experts", "--ple-io", "mmap", "--resident-budget-gib", "5.5",
        "--ram-keep-gib", "7", "--eos-ids", "248044,248046",
    ]


def frontend(cfg, tasks):
    terminal = Path(cfg["terminal"])
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate
    from serve.qwen4_dialect import template_kwargs

    folder = Path(cfg["pack"]) / "tokenizer"
    files = ["tokenizer.json", "chat_template.jinja", "token_type.json", "vocab.json", "merges.txt"]
    hashes = {name: sha(folder / name) for name in files}
    verify_digest("tokenizer_hashes.json", hashlib.sha256(encoded(hashes)).hexdigest())
    vocab = moe_eval.load(folder / "vocab.json")
    names = [None] * len(vocab)
    for key, index in vocab.items():
        names[index] = key
    meta = moe_eval.load(folder / "tokenizer.json")
    if meta["pre"] != "qwen4" or len(vocab) != 248320 or None in names:
        raise ValueError("unexpected vocabulary")
    tokenizer = Tokenizer(names, (folder / "merges.txt").read_text(encoding="utf8").split("\n"),
                          moe_eval.load(folder / "token_type.json"), meta["pre"], meta["special_ids"],
                          normalizer=meta.get("normalizer"))
    template = ChatTemplate(folder / "chat_template.jinja")
    ids = {"warmup": tokenizer.encode(WARMUP, parse_special=False)}
    for task in tasks:
        prompt = template.render([dict(role="user", content=task["prompt"])], tools=None,
                                 **template_kwargs(dict(enable_thinking=False)))
        tokens = tokenizer.encode(prompt, parse_special=True)
        if tokenizer.decode(tokens) != prompt or tokens[0] == ids["warmup"][0]:
            raise ValueError("invalid prompt round trip or warmup overlap")
        ids[task["id"]] = tokens
    verify_digest("prompt_ids.json", hashlib.sha256(encoded(ids)).hexdigest())
    return tokenizer, ids


def prepare(cfg):
    example = moe_eval.load(HERE / "example.json")
    if set(cfg) != set(example) or set(cfg["environment"]) != set(example["environment"]):
        raise ValueError("expected exactly the fields in example.json")
    if any(not isinstance(v, str) or not v or v.startswith("<") for v in cfg["environment"].values()):
        raise ValueError("replace benchmark environment placeholders")
    for key in ("pack", "trunk", "ple", "terminal", "profile", "cuda_bin", *ARMS):
        if not Path(cfg[key]).is_absolute():
            raise ValueError("need an absolute path for " + key)
    if ARMS != moe_eval.ARMS:
        raise ValueError("arm names changed")
    verify_digest("tasks.json", sha(TASKS))
    verify_digest("evaluator", sha(ASSESS / "moe_eval.py"))
    table = (Path(cfg["pack"]) / "native_experts.txt").read_text(encoding="utf8").splitlines()
    if len(table) != 41 or Path(cfg["trunk"]).name not in table[0]:
        raise ValueError("unexpected native pack")
    if [Path(cfg[k]).stat().st_size for k in ("trunk", "ple")] != [16613949728, 11520258240]:
        raise ValueError("unexpected GGUF sizes")
    sizes = {int(row.split()[0]): int(row.split()[4]) for row in table[1:]}
    count = placement.capacity(Path(cfg["profile"]).read_bytes(), [sizes[i] for i in range(40)],
                               placement.ARGUMENT)
    if count != placement.TARGET:
        raise ValueError(f"expected {placement.TARGET} projected physical slots, got {count}")
    tasks = moe_eval.load(TASKS)
    tok, ids = frontend(cfg, tasks)
    files = ["run.py", "placement.py", "protocol.json"]
    pins = {**PROTOCOL["sha256"], **{name: sha(HERE / name) for name in files}}
    return dict(cfg=cfg, tok=tok, ids=ids, tasks=tasks, run_trial=load_driver().run_trial, pins=pins)


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def launch(root, trial, digest, run_trial, cfg, uid, env, ids, tok, engines, weights, preflight):
    arm, seq = trial["arm"], trial["seq"]
    log = root / "private-stderr" / f"{seq:02d}-{arm}.log"
    receipt = {}

    def verify():
        try:
            receipt.update(placement.verify(log.read_text(encoding="utf8", errors="replace"),
                                            arm, cfg["device"]))
        except ValueError as exc:
            print("READY rejected", seq, arm, str(exc), flush=True)
            raise
        print("READY verified", seq, arm, receipt, flush=True)

    print("launch", seq, arm, flush=True)
    with log.open("xb", buffering=0) as sink:
        row = run_trial(
            trial, plan_sha256=digest, engine_sha256=engines[arm], gguf_sha256=weights,
            exe=cfg[arm], args=arguments(cfg, uid), env=env, token_ids=ids, warmup_ids=ids["warmup"],
            decode=tok.decode, max_new=1 if preflight else PROTOCOL["cap"],
            timeout_ns=PROTOCOL["timeout_ns"], warmup_tokens=PROTOCOL["warmup_tokens"],
            ready_timeout_s=PROTOCOL["ready_seconds"], cwd=str(root), quit_timeout_s=PROTOCOL["quit_seconds"],
            stderr=sink, ready_hook=verify)
    return dict(row, startup=receipt, stderr_sha256=sha(log))


def collect(root, *, preflight, cfg, tok, ids, tasks, run_trial, pins):
    if root.exists():
        raise FileExistsError("results path already exists")
    if root.is_relative_to(HERE.parents[2]):
        raise ValueError("keep results outside the checkout")
    uid = placement.available(cfg)
    for key in list(os.environ):
        if key.startswith(("STRATA_", "CUDA_", "NVIDIA_", "HIP_")):
            os.environ.pop(key)
    env = dict(cfg["environment"], CUDA_VISIBLE_DEVICES=uid)
    cuda = Path(cfg["cuda_bin"])
    os.environ["PATH"] = os.pathsep.join([str(cuda / "x64"), str(cuda), os.environ["PATH"]])
    pack = Path(cfg["pack"])
    paths = {k: Path(cfg[k]) for k in ("trunk", "ple", "profile", *ARMS)}
    paths.update(index=pack / "index.txt", experts=pack / "native_experts.txt", dense=pack / "dense.bin")
    identities = {key: identity(path) for key, path in paths.items()}
    hashes = {key: sha(path) for key, path in paths.items()}
    engines = {key: hashes[key] for key in ARMS}
    if len(set(engines.values())) != 3:
        raise ValueError("need three distinct engine builds")
    weights = {k: hashes[k] for k in ("trunk", "ple")}
    artifacts = dict(pins, engine_args=moe_eval.digest(arguments(cfg, uid)), engine_env=moe_eval.digest(env))
    artifacts.update({k: hashes[k] for k in ("profile", "index", "experts", "dense")})
    root.mkdir()
    (root / "private-stderr").mkdir()
    if preflight:
        probe = tok.encode(PROBE, parse_special=False)
        if not probe or probe[0] == ids["warmup"][0] or probe in ids.values():
            raise ValueError("unsuitable probe")
        ids = {"warmup": ids["warmup"], "compatibility": probe}
        schedule = [dict(seq=j+1, task="compatibility", arm=arm) for j, arm in enumerate(ARMS)]
        manifest = dict(kind="non-study compatibility", generation_cap=1, input_ids=probe,
                        arms=engines, weights=weights, artifacts=artifacts)
        digest = moe_eval.digest(manifest)
        save(root / "compatibility.json", manifest)
        output = root / "compatibility.jsonl"
    else:
        plan = moe_eval.plan(dict(
            synthetic=False, engine_sha256=engines, gguf_sha256=weights,
            alpha="16 routed weights normalized by prefix mass of 8. Shared untouched.",
            hardware=cfg["hardware"], artifacts=artifacts, tasks=tasks,
            shared_settings="Qwen4 GSQ-RCO IQ3_S trunk40 + IQ4_NL PLE. Batch one, greedy, thinking off, "
                            "no bias, lookups or draft. New process per trial. Two-token warmup. "
                            "Wall time from measured GEN to DONE. Count emitted IDs including EOS. "
                            "One device by UUID. Target 6944 physical slots. READY budget 300s.",
            **{k: PROTOCOL[k] for k in ("cap", "source", "repeats", "timeout_ns", "seed")}))
        schedule = plan["trials"]
        digest = plan["plan_sha256"]
        save(root / "plan.json", plan)
        print("plan frozen", digest, flush=True)
        output = root / "runs.jsonl"
    with output.open("x", encoding="utf8", newline="\n") as stream:
        for trial in schedule:
            placement.available(cfg, uid)
            if any(identity(path) != identities[key] for key, path in paths.items()):
                raise RuntimeError("artifact changed")
            row = launch(root, trial, digest, run_trial, cfg, uid, env, ids, tok, engines, weights, preflight)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(trial["seq"], trial["arm"], row["status"], row.get("generated_tokens"),
                  row.get("reason"), flush=True)
            if preflight and (row.get("generated_tokens") != 1 or
                              (row["status"], row.get("finish")) not in (("ok", "stop"), ("truncated", "length"))):
                raise RuntimeError("compatibility probe failed, keep the partial record")
            if row["status"] in ("error", "timeout"):
                raise RuntimeError("trial failed, keep the partial record")
            time.sleep(1)
    if preflight:
        print("PASS unscored compatibility probes only", flush=True)
        return
    rows = moe_eval.read_runs(plan, output)
    report = moe_eval.score(plan, {t["id"]: t for t in tasks}, rows, [])
    save(root / "matched.json", report)
    print("report", report["official_pr_condition"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "preflight", "run"])
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--results", type=Path)
    args = cli.parse_args()
    if (args.mode == "check") != (args.results is None):
        cli.error("only preflight and run require --results")
    spec = prepare(moe_eval.load(args.config))
    print("checked fixed prompts and placement", placement.TARGET, flush=True)
    if args.mode != "check":
        collect(args.results.resolve(), preflight=args.mode == "preflight", **spec)


if __name__ == "__main__":
    main()
