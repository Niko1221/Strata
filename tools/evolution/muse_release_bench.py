"""One model at a time, fresh QSA practical run, reusable after a safe stop."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import threading
import time

import psutil
from muse_weight_io import _mutex
from muse_practical import QSA_SHA, COMPACT_SHA, DENSE_SHA, prompts, assess, tasks, digest
from muse_compare import parse
from muse_release_check import identity


PI_PROMPT = "円周率 π が 3.05 より大きいことを、日本語で数学的に証明してください。π の小数展開（3.1415…など）や、結論より強い既知の数値評価を前提にしてはいけません。用いる数値の上下界には根拠を示し、最後の比較まで証明を完結させてください。"
PI_LIMIT = 3072


def pi_request(path):
    tk, sample = prompts(path, {"arithmetic_ja": PI_PROMPT})
    return tk, {"pi": (sample["arithmetic_ja"][0], PI_LIMIT)}


def pi_checks(text):
    return dict(nonempty=bool(text.strip()), mentions_305="3.05" in text, mentions_decimal_expansion="3.1415" in text, mathematical_review="pending")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safety_ok():
    mem = psutil.virtual_memory()
    if mem.available < 3 << 30:
        return False
    if os.name == "nt":
        from ctypes import c_ulonglong, sizeof, windll

        status = (c_ulonglong * 8)()
        status[0] = sizeof(status)
        if not windll.kernel32.GlobalMemoryStatusEx(status) or status[4] < 4 << 30:
            return False
        return shutil.disk_usage("C:/").free >= 5 << 30 and (not Path("D:/").exists() or shutil.disk_usage("D:/").free >= 4 << 30)
    return True


def checked_identity(path, receipt, arm):
    """Accept the per-tensor audit directly or a previous muse_digest JSONL receipt."""
    expected = DENSE_SHA if arm == "dense" else COMPACT_SHA
    meta = [json.loads(t) for t in receipt.read_text(encoding="utf8").splitlines() if t.strip()]
    before = identity(path)
    if len(meta) == 1:
        audit = meta[0]
        require(
            audit.get("kind") == arm
            and audit.get("sha256") == expected
            and audit.get("source_sha256") == DENSE_SHA
            and audit.get("identity") == before
            and audit.get("matched") is (arm == "moe")
            and len(audit.get("tensors", {})) == 731
            and audit.get("routers") == (52 if arm == "moe" else 0),
            "missing or stale model audit",
        )
        return before, expected
    require(len(meta) >= 2, "empty digest")
    require(
        meta[0]["expected"] == meta[-1]["sha256"] == expected
        and meta[-1]["matches"] is True
        and meta[0]["file"] == str(path)
        and meta[0]["file_id"] == before["inode"]
        and meta[0]["mtime_ns"] == int(before["modified_ns"])
        and meta[0]["size"] == before["size"],
        "source identity changed since the verified run",
    )
    return before, expected


def run(opt):
    path, engine, qsa = [p.resolve(strict=True) for p in (opt.model, opt.engine, opt.qsa)]
    before, expected = checked_identity(path, opt.identity, opt.arm)
    require(digest(qsa) == QSA_SHA, "QSA mismatch")
    checked = digest(engine)
    require(checked == opt.engine_sha256, "wrong engine")
    if opt.proof:
        tk, source = pi_request(path)
    else:
        tk, source = prompts(path, tasks(opt.pagoda))
        source["pagoda"] = (source["pagoda"][0], opt.limit)
        source = {k: source[k] for k in ("pagoda", "pelican", "arithmetic_ja", "python")}
    require(len(tk.tokens) == 202048 and 8192 <= opt.limit <= 32768, "prompt constraints")
    context = max(12288, max(len(tokens) + n for tokens, n in source.values()))
    requests = list(source.values())
    stop_ids = {tk.special_ids["tokenizer.ggml.eos_token_id"], tk.special_ids["tokenizer.ggml.eot_token_id"]}
    dest = (opt.output / "proof" if opt.proof else opt.output) / opt.arm
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "requests.json").write_text(json.dumps(source), encoding="utf8")
    start = time.monotonic()
    cmd = [str(engine), "--model", str(path), "--gpus", opt.gpus, "--serve", "--ctx", str(context), "--reserve-mib", "1536", "--ram-budget-mib", "512", "--qsa-index", str(qsa), "--dump-logits", str(dest / "prompts.f32")]
    keys = ["PREFILL_ROWS", "PP_TAIL", "LOOKUP", "VERIFY_PIPELINE", "GRAPH", "GRAPH_INPUT", "ROOFLINE", "DIRECT_LOAD", "Q4_85_SM86", "Q4_85_SM120"]
    setup = dict(arm=opt.arm, model_sha256=expected, model_identity=before, engine_sha256=checked, qsa_sha256=QSA_SHA, context=context, pci=opt.gpus, options={key: os.getenv("STRATA_MUSE_" + key) for key in keys})
    (dest / "setup.json").write_text(json.dumps(setup, indent=2), encoding="utf8")
    env = dict(os.environ, STRATA_MUSE_DIRECT_LOAD="1", STRATA_MUSE_VRAM_ONLY="0")
    for k in ("STRATA_MUSE_JULIETTA_LAYER0", "STRATA_MUSE_JULIETTA_DRAFT", "STRATA_MUSE_JULIETTA_ENGRAM", "STRATA_MUSE_FULL_LOGITS", "STRATA_MUSE_GLIMMER_DUMP", "STRATA_MUSE_EXPERT_PROBE"):
        env.pop(k, None)

    def note(event, **fields):
        rec = dict(elapsed=round(time.monotonic() - start, 3), event=event, **fields)
        print(json.dumps(rec), flush=True)

    require(safety_ok(), "insufficient reserves")
    scores = {}
    with _mutex(r"Global\Strata.Muse.Launch.v1"), (dest / "native.log").open("xb") as log, (dest / "output.protocol").open("x", encoding="ascii", newline="\n") as trace:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="ascii", errors="strict", env=env)
        note("spawn", pid=p.pid)
        halt = threading.Event()

        def monitor():
            while not halt.wait(2):
                try:
                    if not safety_ok() or time.monotonic() - start > 3600:
                        note("safety_stop")
                        halt.set()
                        p.stdin.write("STOP\n")
                        p.stdin.flush()
                        return
                except (OSError, ValueError, psutil.Error):
                    halt.set()
                    return

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()

        def receive():
            line = p.stdout.readline()
            require(line and not line.startswith("ERR"), "engine stopped: " + line[:245])
            trace.write(line)
            if not line.startswith("PP "):
                trace.flush()
            return line.strip().split()

        try:
            require(receive()[:2] == ["READY", str(context)], "not ready")
            note("ready")
            for name, (seq, cap) in source.items():
                require(not halt.is_set() and safety_ok(), "resource stop")
                request = f"GEN {cap} temperature=0 " + ",".join(map(str, seq)) + "\n"
                p.stdin.write(request)
                p.stdin.flush()
                tokens = []
                note("starting", name=name, inputs=len(seq), cap=cap)
                while True:
                    r = receive()
                    if r[0] == "PP":
                        continue
                    if r[0] == "T":
                        tok = int(r[1])
                        require(0 <= tok < 202048 and len(tokens) < cap, "invalid token")
                        tokens.append(tok)
                        if len(tokens) % 512 == 0:
                            note("progress", name=name, outputs=len(tokens))
                        continue
                    require(r[0] == "DONE" and len(r) >= 6 and int(r[1]) == len(tokens) and int(r[2]) == len(seq) and tokens and not halt.is_set(), "invalid completion")
                    stopped = tokens[-1] in stop_ids and r[5] == "stop"
                    text = tk.decode(tokens[:-1] if stopped else tokens, errors="strict")
                    checks = pi_checks(text) if name == "pi" else assess(name, text)
                    with (dest / (name + ".txt")).open("xb") as f:
                        f.write(text.encode())
                    (dest / (name + ".json")).write_text(json.dumps(tokens))
                    pp, tg = float(r[3]), float(r[4])
                    require(all(math.isfinite(v) and v > 0 for v in (pp, tg)), "invalid timing")
                    scores[name] = dict(
                        inputs=len(seq),
                        outputs=len(tokens),
                        stopped=stopped,
                        pp_ms=pp,
                        tg_ms=tg,
                        prefill_tps=1000 * len(seq) / pp,
                        decode_tps=1000 * (len(tokens) - 1) / tg,
                        checks=checks,
                        ids_sha256=sha(struct.pack("<%di" % len(tokens), *tokens)),
                        text_sha256=sha(text.encode()),
                    )
                    note("complete", name=name, **scores[name])
                    require(stopped, "did not terminate by EOT/EOS")
                    break
        finally:
            halt.set()
            p.stdin.close()
            p.wait(timeout=120)
            watcher.join(timeout=5)
    require(p.returncode == 0 and before == identity(path), "failed process or model changed")
    rows = parse((dest / "output.protocol").read_text(), requests, 202048)
    require(len(rows) == len(scores) == len(source) and (dest / "prompts.f32").stat().st_size == 4 * 202048 * len(source), "partial result")
    ll = (dest / "native.log").read_text(encoding="utf8", errors="replace")
    require(sum(int(x) for x in re.findall(r"Muse QSA loaded (\d+) layers", ll)) == 13, "missing QSA")
    layer_ranges = re.findall(r"CUDA \d+ NVIDIA [^,\n]+ layers \[\d+,\d+\)", ll)
    require(len(layer_ranges) == 2 and all("PCI " + v in ll for v in opt.gpus.split(",")), "bad GPU mapping")
    if not opt.proof:
        require(len(set(re.findall(r"^CUDA (\d+) Muse QSA active at position 2051,", ll, flags=re.M))) == 2, "QSA did not prune on both GPUs")
    result = dict(score=scores, gpu_layers=layer_ranges, exit=p.returncode, setup=setup)
    (dest / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    note("finished", code=p.returncode)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("arm", choices=("moe", "dense"))
    for name in ("model", "identity", "engine", "qsa", "pagoda", "output"):
        args.add_argument(name, type=Path)
    args.add_argument("--engine-sha256", required=True)
    args.add_argument("--limit", type=int, default=16384)
    args.add_argument("--proof", action="store_true", help="run the independent Japanese proof task")
    args.add_argument("--gpus", required=True)
    run(args.parse_args())
