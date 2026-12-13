"""Exploratory GSQ residual pairs. Run only under an external resource guard.

check --config FILE validates local inputs without querying the GPU.
run --config FILE --exe FILE --results NEW_DIR starts two sequential pipe children.
Keep the entire run directory private. No prompt reuse, warmup or retries.
"""

import argparse
from contextlib import suppress
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
LANG = RESEARCH / "qwen4-reply-language"
PILOT = RESEARCH / "moe-routing"
FIXED = PILOT / "fixed"
PAIRS = LANG / "pairs.json"
NEEDLE = "すみれ4827"
INPUT_DIGEST = "5d45ec3da12dab7d09d9ebd749388f35343045897592ada2c9f1132e313fc111"
BASE = dict(STRATA_HC_Q8="1", STRATA_VRAM_FREE="device", STRATA_PIN_RESERVE_MIB="1280", STRATA_ARENA_RAM_WAIT_S="0")
FLAGS = dict(STRATA_HP_LIGHTCONE="1", STRATA_PHOTON_KV="1", STRATA_PHOTON_ROUTER_EPS="0", STRATA_KV_STAGE_OWN="1")
SELECTED = "strata prefill: HP KV selected prefix pages, four cells per page"
MIXED = "strata Q4: HP residual mix before FFN write, diagonal 1021/1024, off-diagonal 1/1024"
CAP = 40
READY_SECONDS = 600
GEN_NS = 240_000_000_000
PINS = {
    "profile": "0adeafcca6d7b22d1d4271d8af49dd16fd4d231f64811ca81a3200d1722c72fd",
    "index": "b2f3893249c7c402f072e8449b8a36fea5f7f82efc13abb08b6687627809601c",
    "experts": "fb87f9f05d5ba617ee3b169e72a48c455a272c85a121594b844f3cfc5800186c",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_source(path, digest):
    require(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest, "changed source " + path.name)


def module(path, digest):
    check_source(path, digest)
    spec = importlib.util.spec_from_file_location("paired_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_source(FIXED / "placement.py", "65e645c4c5764ede198f301396ab864b26ede2b0886d7eefe3fc4fec79d2f836")
check_source(FIXED / "protocol.json", "6738d765fa71f7241a7503e3d23bc16f0c9ca7acd54e665993989be05bd6dc5c")
fixed = module(FIXED / "run.py", "8b1470707bc463e51b32c44c5a0f066ba4716ed3d3315d6c6ab9eaa141d7f284")
driver = module(PILOT / "assessment/driver/stream_driver.py", fixed.PROTOCOL["sha256"]["driver"])
rubric = module(LANG / "replay.py", "a45f53ac6efc9104d49e8c2a65fc5b6feee93e452eba088bb5e43b59d1f298b6")


def tasks():
    check_source(PAIRS, "beb9de0ec7283117e7b2b557b21e687f5306dde03fdb38095120fd0acee15fa9")
    cases = [{k: row[k] for k in ("id", "language", "prompt", "target")} for row in json.loads(PAIRS.read_bytes())]
    require([q["id"] for q in cases] == list(range(12)), "changed language questions")
    lines = [f"観測地点{i:03d}では晴れ、北風が吹き、川の水位に変化はなかった。" for i in range(97)]
    lines.insert(23, f"青葉観測所の照合符号は「{NEEDLE}」です。")
    msg = "次の観測日誌を読んでください。\n" + "\n".join(lines) + "\n以上\n青葉観測所の照合符号だけを、かぎ括弧なしで正確に答えてください。"
    return cases + [dict(id="needle", language="ja", prompt=msg, target=NEEDLE)]


def check_ids(ids):
    require(len(ids) == 13 and len(ids[-1]) == 2307 and hashlib.sha256(fixed.encoded(ids)).hexdigest() == INPUT_DIGEST, "prompt ID drift")


def frontend(cfg, cases):
    # Recheck the original vocabulary, template and frozen pilot tokenization first.
    tok, _ = fixed.frontend(cfg, fixed.moe_eval.load(fixed.TASKS))
    from serve.frontend import ChatTemplate
    from serve.qwen4_dialect import template_kwargs

    template = ChatTemplate(Path(cfg["pack"]) / "tokenizer/chat_template.jinja")
    ids = []
    for task in cases:
        text = template.render([dict(role="user", content=task["prompt"])], tools=None, **template_kwargs(dict(enable_thinking=False)))
        seq = tok.encode(text, parse_special=True)
        require(tok.decode(seq) == text, "prompt round trip")
        driver._validate(seq)
        ids.append(seq)
    check_ids(ids)
    return ids, tok.decode


def arguments(cfg, uid):
    args = fixed.arguments(cfg, uid)
    args[args.index("--max-context") + 1] = "131072"
    require(args[args.index("--expert-cache") + 1] == "6436", "unexpected cache budget")
    return ["--serve", *args, "--kv-resident", "20480"]


def environment(cfg, uid, value):
    require(cfg["environment"] == BASE and value in (0, 1), "changed benchmark flags")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("STRATA_", "CUDA_", "HIP_", "NVIDIA_"))}
    cuda = Path(cfg["cuda_bin"])
    env["PATH"] = os.pathsep.join([str(cuda / "x64"), str(cuda), env["PATH"]])
    env.update(BASE, **FLAGS, CUDA_VISIBLE_DEVICES=uid, STRATA_HP_RESIDUAL=str(value))
    return env


def destination(path):
    path = path.resolve()
    require(not path.is_relative_to(RESEARCH.parent), "keep private results outside the checkout")
    if path.exists():
        raise FileExistsError("need an unused results directory")
    require(path.parent.is_dir(), "results parent missing")
    return path


def prepare(cfg, config, exe):
    require(cfg["environment"] == BASE and cfg["device"]["index"] == 0, "expected fixed GPU 0 and flags")
    require(all(Path(cfg[k]).is_absolute() for k in ("pack", "terminal", "profile", "trunk", "ple", "cuda_bin")), "use absolute paths")
    pack = Path(cfg["pack"])
    paths = dict(
        profile=Path(cfg["profile"]),
        trunk=Path(cfg["trunk"]),
        ple=Path(cfg["ple"]),
        experts=pack / "native_experts.txt",
        index=pack / "index.txt",
        dense=pack / "dense.bin",
        config=config,
        runner=Path(__file__),
        questions=PAIRS,
        evaluator=Path(rubric.__file__),
        driver=Path(driver.__file__),
        placement=Path(fixed.placement.__file__),
        fixed=Path(fixed.__file__),
    )
    if exe is not None:
        paths["engine"] = exe
    for key, digest in PINS.items():
        require(fixed.sha(paths[key]) == digest, "unexpected " + key)
    require([paths[k].stat().st_size for k in ("trunk", "ple", "dense")] == [16613949728, 11520258240, 1868714496], "wrong model")
    table = paths["experts"].read_text(encoding="utf8").splitlines()
    require(paths["trunk"].name in table[0], "wrong trunk")
    sizes = {int(row.split()[0]): int(row.split()[4]) for row in table[1:]}
    slots = fixed.placement.capacity(paths["profile"].read_bytes(), [sizes[i] for i in range(40)], 6436)
    require(slots == 6944 == fixed.placement.TARGET, "profile capacity changed")
    identities = {k: fixed.identity(p) for k, p in paths.items()}
    cases = tasks()
    ids, decode = frontend(cfg, cases)
    return paths, identities, cases, ids, decode


def startup(raw, text, cfg):
    receipt = fixed.placement.verify(text, "k8", cfg["device"])
    require(f"strata generate: profile {cfg['profile']}: 10240 ranked pairs, built for 10240 slots" in text, "different placement profile")
    require("KV streaming: 20480 of 131072 cells per QSA layer in VRAM" in text, "missing KV streaming")
    lines = raw.decode("utf8", errors="replace").splitlines()
    require(lines and lines[-1].split()[:2] == ["READY", "131072"], "wrong READY")
    infos = [line.split()[1:] for line in lines if line.startswith("INFO ")]
    require(len(infos) == 1, "missing or ambiguous INFO")
    info = dict(f.split("=", 1) for f in infos[0])
    # INFO logit_bias=1 advertises capability. Native GEN only sends the cap and IDs.
    expected = dict(context="131072", kv="int8", kv_resident="20480", lookup="0", spec="2", mtp_max="0", cvec="0", prefill_cap="256", conversation_cache_mib="0", expert_slots="6944", expert_slots_primary="6944", experts="10240")
    require(len(info) == len(infos[0]) and expected.items() <= info.items() and "batch_slots" not in info, "unexpected engine configuration")
    return dict(receipt, info=info)


def feature_check(text, value):
    require("QSA selection path: PHOTON KV" in text and SELECTED in text, "missing PHOTON or selected-page trace")
    require(text.count(MIXED) == value and text.count("HP residual mix") == value, "wrong residual mode")


class Trace:
    def __init__(self, pipe, log):
        self.pipe, self.log = pipe, log

    def readline(self, *args):
        line = self.pipe.readline(*args)
        self.log.write(line)
        return line

    def __iter__(self):
        return iter(self.readline, b"")


def arm(root, cfg, exe, uid, value, cases, ids, decode):
    folder = root / ("on" if value else "off")
    folder.mkdir()
    stderr, stdout = folder / "stderr.log", folder / "stdout.log"
    env = environment(cfg, uid, value)
    argv = [str(exe), *arguments(cfg, uid)]
    rows = []
    with stderr.open("xb", buffering=0) as err, stdout.open("xb", buffering=0) as out:
        child = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        pipe = child.stdout
        child.stdout = Trace(pipe, out)
        try:
            with driver._deadline(child, "ready", READY_SECONDS):
                driver._ready(child)
            ready = startup(stdout.read_bytes(), stderr.read_text("utf8", errors="replace"), cfg)
            fixed.save(folder / "ready.json", ready)
            print("READY verified", value, ready["expert_slots"], flush=True)
            for seq, (case, tokens) in enumerate(zip(cases, ids, strict=True)):
                row = driver._request(child, tokens, CAP, GEN_NS, "gen")
                generated = row["produced_toks"]
                require(all(0 <= t < 248320 for t in generated) and (row["finish"] == "stop" or len(generated) == CAP), "invalid generation")
                visible = [t for t in generated if t not in driver.EOS]
                row.update(id=case["id"], residual=value, prompt_ids=tokens.copy(), content=decode(visible))
                fixed.save(folder / f"{seq:02}.json", row)
                rows.append(row)
                print("GEN", value, case["id"], len(generated), row["finish"], flush=True)
            with driver._deadline(child, "quit", 25):
                driver._send(child, b"QUIT\n")
                for line in child.stdout:
                    require(line.split()[:1] not in ([b"T"], [b"DONE"], [b"ERR"]), "trailing response")
                require(child.wait() == 0, "nonzero exit")
        finally:
            if child.poll() is None:
                child.kill()
            with suppress(OSError):
                child.stdin.close()
                pipe.close()
            child.wait(timeout=25)
    feature_check(stderr.read_text("utf8", errors="replace"), value)
    return rows


def score(cases, ids, groups):
    require(len(groups) == 2 and len(ids) == len(cases) == 13, "incomplete pair")
    for value, rows in enumerate(groups):
        require(len(rows) == 13, "incomplete arm")
        for case, tokens, row in zip(cases, ids, rows, strict=True):
            require(
                row["residual"] == value and row["id"] == case["id"] and row["prompt_ids"] == tokens and row["prompt_tokens"] == len(tokens) and row["draft_accepted"] == 0 and row["draft_offered"] == 0 and row["resume"] == 0,
                "mismatched pair",
            )
    # Map the historical evaluator labels only here. Its original answers never enter this test.
    a, b = groups
    paired = [dict(cases[i], fixed=a[i], auto=b[i]) for i in range(12)]
    outcomes = rubric.replay(paired)
    for result in outcomes.values():
        result["off"] = result.pop("fixed")
        result["on"] = result.pop("auto")
    return dict(
        scope="Exploratory exact two-sided McNemar, Holm over four language outcomes only. Fixed order, synthetic prompts. Interpretation assumes exchangeable discordance signs.",
        outcomes=outcomes,
        same_emitted_ids=[a[i]["produced_toks"] == b[i]["produced_toks"] for i in range(12)],
        needle_unscored={key: row[-1]["content"].strip() == NEEDLE for key, row in zip(("off", "on"), groups)},
    )


def collect(root, cfg, paths, identities, cases, ids, decode):
    def unchanged():
        require(all(fixed.identity(p) == identities[k] for k, p in paths.items()) and fixed.sha(paths["profile"]) == PINS["profile"], "study input changed")
        check_ids(ids)

    unchanged()
    root.mkdir()
    print("hashing inputs", flush=True)
    hashes = {k: fixed.sha(p) for k, p in paths.items()}
    uid = fixed.placement.available(cfg)
    cmd = [str(paths["engine"]), *arguments(cfg, uid)]
    fixed.save(
        root / "private-plan.json",
        dict(
            paths={k: str(p) for k, p in paths.items()},
            sha256=hashes,
            argv=cmd,
            gpu_uuid=uid,
            environment={**BASE, **FLAGS, "CUDA_VISIBLE_DEVICES": uid},
            STRATA_HP_RESIDUAL=[0, 1],
            cases=cases,
            prompt_ids=ids,
            input_digest=INPUT_DIGEST,
            cap=CAP,
            ready_seconds=READY_SECONDS,
            timeout_ns=GEN_NS,
            warmup_tokens=0,
        ),
    )
    groups = []
    for value in (0, 1):
        unchanged()
        fixed.placement.available(cfg, uid)
        groups.append(arm(root, cfg, paths["engine"], uid, value, cases, ids, decode))
        unchanged()
    report = score(cases, ids, groups)
    fixed.save(root / "report.json", report)
    print("PASS complete paired collection", json.dumps(report), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "run"])
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--exe", type=Path)
    cli.add_argument("--results", type=Path)
    args = cli.parse_args()
    if args.mode == "run" and (not args.exe or not args.results):
        cli.error("run needs --exe and --results")
    root = destination(args.results) if args.results else None
    config = args.config.resolve(strict=True)
    cfg = json.loads(config.read_bytes())
    exe = args.exe.resolve(strict=True) if args.exe else None
    spec = prepare(cfg, config, exe)
    print("validated 12 prompts plus 2307-token needle, 6436 budget / 6944 slots", INPUT_DIGEST, flush=True)
    if args.mode == "run":
        collect(root, cfg, *spec)


if __name__ == "__main__":
    main()
