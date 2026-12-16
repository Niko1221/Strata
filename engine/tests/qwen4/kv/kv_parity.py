#!/usr/bin/env python3
"""One matched native Qwen4 KV benchmark cell, in isolated --serve processes.

Example (start with --rounds 1 for a smoke test):
  python kv_parity.py ENGINE PROFILE.json RESULTS.jsonl --candidate kvarn4 \
    --prompt 524032 --decode 128 --rounds 40
PROFILE is a local Strata Qwen4 GGUF profile like the Q5_K_S 4x512K preset.
Use a separate result file for each case. Run below, at and above the window,
and near the context limit. --corpus accepts a JSON array of public Qwen4 token
IDs, cycled after a distinct per-client marker. Default synthetic IDs measure
load only. Keep build, hardware, memory and quality evidence alongside results.

For exact natural inputs use --mode warm --prompt-set FILE.json instead of
--corpus. Supply {"timed":[...],"warmup":[...],"warmup_decode":128} with one
public token-ID array per slot in each list, including chat template tokens.
Each list must have uniform prompt lengths. Timed lengths must match --prompt.
Repeat this fixed workload unchanged in isolated processes. Use --arrival
staggered --stagger 0.1 to stagger both phases. Inputs are never printed.

Each round rotates the launch order. Warm runs prime with a different prompt.
Reuse pins the desired prefix before a different two-token suffix. --arrival serial runs the slots one at a
time, without making a concurrency claim. ITL uses native token line arrivals.
STRATA_KV_BENCH=1 enables KVSTATS between requests. Its stdout reply is one
KV_BENCH stage=0 slot=-1 reads=10 misses=2 bytes=1024 evictions=0 overflow=0
fallback=0 kv=kvarn4 resident=196608 layers=5 staged_bytes=0 affine_bytes=0
direct_bytes=0 provisional_bytes=0 writeback_bytes=0 kernel_writeback_bytes=0
prefetches=0 line per owner, then KV_END. Main is -1. Newer rows also
carry stable target and draft backing gauges. Only the main row of each
stage carries shared pf_ counters, differenced after warmup.
bytes counts prefill and decode refills including affine_bytes. staged_bytes
counts separate prompt uploads. direct_bytes estimates logical mapped reads
including provisional_bytes, charging repeats. fallback counts unplaced
committed pages once per resolve. For KVarN, writeback_bytes counts prompt
device-to-host DMA. kernel_writeback_bytes counts logical mapped host stores
from prompt and decode seals, including writes later rejected. Neither includes
snapshots or initial clears. prefetches counts prompt ID resolution calls on
the copy stream. None of these measures physical PCIe traffic.
Older KVSTATS replies retain nulls for missing fields and cannot qualify.
FP16 is reported as a reference only. Each quantized control gates performance.
Use --legacy for smoke tests on engines without counters (never qualifies).
--no-mtp disables both MTP and lookup drafts. Serve still needs --spec 2.
Extended INFO allocation bytes cover the main session across stages, not
the batch slots, draft rings or a process-wide peak.

Contention cases require explicit CLI options. For example, use --ple-io mmap
--resident-experts --switch STRATA_SPLIT_RING=96. To test equalized pipe
chunks use --prefill-pipe 1 --prefill 4096 --prompt 6144 on a split. At a
stream floor up to 2048 this plans two 3072-token chunks. The usual 256
cap cannot be reduced by the 256-token grid. A peer
trial uses --split none --groups 1 --gpus 0 1 --peer-device 1. For a helper
replace --peer-device 1 with --expert-cache-device1 auto. Append any helpers
after all split GPUs. Split helpers need --no-mtp or one slot. The original
profile remains unchanged. Repeat --switch
for independent controls. STRATA_KV_MAIN_OFF and STRATA_KV_RING_OFF are
presence flags, use =1 or omit them. STRATA_PREFILL_LAYER_MAJOR=0 selects
the conventional prompt walk and =1 requests the segmented walk.
Each arm reports effective evidence and unverified settings. Some paths
(including handoff pieces and per-device helper hits) have no positive signal.
These can collect data but cannot qualify without additional instrumentation.

To continue an interrupted campaign, repeat the original command with a NEW
output file and --resume PRIOR.jsonl. Preserve every prior file. Only complete
rounds are copied. A partial round restarts in full. Errors, damaged records,
completed reports and independent campaigns cannot be combined. The same
immutable inputs, host, GPUs, driver and settings are required. Check external
conditions (load, background activity, clocks) before resuming. The identity
check uses nvidia-smi and model file metadata, not a scan of model contents.
Each round must start and finish on one UTC date. Set --round-seconds to a
conservative estimate for the whole first round. Later rounds also use prior
durations with 20% headroom. Exit 2 means resume after midnight UTC.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import queue
import re
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WriteTimeout
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


class Invalid(Exception):
    """A request or measurement cannot support a performance claim."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def fields(words):
    return dict(word.split("=", 1) for word in words if "=" in word)


MODEL_PATHS = {"--native", "--pack", "--native-dense-gguf", "--ple-gguf", "--expert-profile", "--mtp"}


# Keep extra inputs explicit in the command, campaign identity and ledger.
HELPERS = tuple(f"--expert-cache-device{i}" for i in (1, 2, 3))
PLACEMENT = ("--resident-experts", "--mmap-experts", "--expert-cache", "--peer-device",
             "--prefill-pipe", "--ple-io", *HELPERS)
SWITCHES = {
    "STRATA_KV_HOST_DMA": (0, 1), "STRATA_KV_HOST_REGISTER": (0, 1),
    "STRATA_KV_PREFETCH": (0, 1), "STRATA_PREFILL_LAYER_MAJOR": (0, 1),
    "STRATA_KV_MAIN_OFF": (1, 1), "STRATA_KV_RING_OFF": (1, 1),
    "STRATA_SPLIT_OVERLAP": (0, 1), "STRATA_P2P_HANDOFF": (0, 1),
    "STRATA_HANDOFF_PIPE": (2, 16), "STRATA_PREFILL_STREAM_MIN": (0, 2147483647),
    "STRATA_PREFILL_RING": (16, 1024), "STRATA_SPLIT_RING": (0, 1024),
    "STRATA_PEER_NO_P2P": (0, 1),
}


def selection(parser, args):
    chosen = {}
    for key in PLACEMENT:
        value = vars(args).pop(key[2:].replace("-", "_"))
        if value is None:
            continue
        if key in (*HELPERS, "--expert-cache") and value != "auto":
            if not re.fullmatch("[1-9][0-9]{0,4}", value) or int(value) > 10240:
                parser.error("expert slots must be auto or 1..10240")
        chosen[key] = value
    for item in vars(args).pop("switch"):
        key, _, value = item.partition("=")
        if key not in SWITCHES or key in chosen or not re.fullmatch("0|[1-9][0-9]{0,9}", value):
            parser.error("unknown, duplicate or malformed --switch")
        low, high = SWITCHES[key]
        if not low <= int(value) <= high:
            parser.error(f"{key} requires {low}..{high}")
        chosen[key] = value
    helpers = [name for name in HELPERS if name in chosen]
    peer = "--peer-device" in chosen
    if helpers != list(HELPERS[:len(helpers)]) or (peer and (helpers or args.split)):
        parser.error("use contiguous helpers from device1 or a peer tier without a split or helpers")
    if helpers and args.split and args.mtp and args.slots > 1:
        parser.error("split helper caches disable batch MTP, use --no-mtp or one slot")
    if "STRATA_PEER_NO_P2P" in chosen and not peer:
        parser.error("peer transfer controls require a peer")
    if not args.split and chosen.keys() & {"--prefill-pipe", "STRATA_HANDOFF_PIPE", "STRATA_SPLIT_RING",
                                          "STRATA_P2P_HANDOFF", "STRATA_SPLIT_OVERLAP"}:
        parser.error("split controls require a physical layer split")
    if "STRATA_PREFILL_RING" in chosen and "STRATA_SPLIT_RING" in chosen:
        parser.error("select only one expert ring override")
    if any(key.startswith("STRATA_KV_") for key in chosen) and (
            args.resident == "auto" or not effective_window(args) or args.legacy):
        parser.error("KV streaming controls require a streamed window and telemetry")
    if "STRATA_KV_MAIN_OFF" in chosen and any(
            key.startswith("STRATA_KV_") and key != "STRATA_KV_MAIN_OFF" for key in chosen):
        parser.error("main isolation cannot exercise a second KV override")
    if chosen.keys() & {"STRATA_KV_RING_OFF", "STRATA_KV_MAIN_OFF"} and not args.mtp:
        parser.error("draft ring isolation requires MTP")
    args.contention = chosen
    return len(helpers) + int(peer)


def stages(case):
    if case.split == "auto":
        return len(case.gpus)
    return len(case.split.split(",")) + 1 if case.split else 1


PIPE_PLAN = re.compile(r"strata prefill: (\d+) tokens in (\d+)-token chunks over (\d+) stages "
                       r"\(--prefill-pipe 1: today's chunk count, evened out\)")


def observe_pipe(case, record, logs, evidence):
    """Require the native plan plus matching DONE chunks from every timed slot."""
    info = record["info"]
    setting = info.get("prefill_pipe")
    plans = PIPE_PLAN.findall(logs)
    evidence["pipe_plans"] = len(plans)
    if setting == "0" and not plans:
        evidence["--prefill-pipe"] = "0"
        return
    if setting != "1" or "stream_all_min" not in info or len(record["rows"]) != case.slots:
        return
    floor = int(info["stream_all_min"])
    cap = case.prefill
    # generate.cpp: read_part logs exactly when the plan shortened a segment.
    # Count mandatory equal-length warmup plans too, so they cannot stand in
    # for timed evidence. Keep checkpointed/fragmented reads unverified.
    n = case.suffix if case.mode == "reuse" else case.prompt
    count = (n + cap - 1) // cap
    if count < 2 or n - (count - 1) * cap < floor:
        return
    chunk = ((n + count - 1) // count + 255) // 256 * 256
    if not 0 < chunk < min(n, cap) or any(
            row.get("fresh") != n or row.get("chunk") != chunk for row in record["rows"]):
        return
    required = case.slots
    required += sum(row.get("fresh") == n for row in record.get("warmup", []))
    if plans.count((str(n), str(chunk), str(stages(case)))) == required:
        evidence["--prefill-pipe"] = "1"
        evidence["pipe_chunk"] = chunk


def observe_contention(case, record, logs):
    """Positive evidence only. Keep unverifiable requests open, even on a successful run."""
    info = record["info"]
    evidence = {}
    requested = case.contention
    if "--prefill-pipe" in requested:
        observe_pipe(case, record, logs, evidence)
    rows = record["rows"]
    if requested.keys() & {"STRATA_KV_MAIN_OFF", "STRATA_KV_RING_OFF"}:
        modes = re.findall(r"strata mtp: target K/V \S+, draft K/V \S+ \(mode (\d+)\)", logs)
        evidence["draft_modes"] = modes
        evidence["draft_fallback"] = "strata mtp: no pinned RAM left" in logs
        # mtp.cpp loads one solo drafter plus each batch drafter. The default
        # 32768-token window needs spare rows beyond the attention window.
        count = 1 + (case.slots if case.slots > 1 else 0)
        if case.context >= 65536 and not evidence["draft_fallback"]:
            if modes == ["2"] * count and info.get("kv_resident") == "0":
                evidence["STRATA_KV_MAIN_OFF"] = "1"
            if modes == ["0"] * count and int(info.get("kv_resident", 0)) > 0:
                evidence["STRATA_KV_RING_OFF"] = "1"
    if "--resident-experts" in requested:
        evidence["resident_fallback"] = "resident RAM mode does not fit" in logs
        if ("strata generate: resident RAM mode:" in logs and not evidence["resident_fallback"]
                and len(rows) == case.slots and all(r.get("expert_file_reads") == 0 for r in rows)
                and any(r.get("expert_ram_reads", 0) > 0 for r in rows)):
            evidence["--resident-experts"] = True
    if "STRATA_SPLIT_OVERLAP" in requested and "one hand-off per window" in logs:
        # verify.cpp skips the handoff flags while recording batch graphs.
        evidence["announced_overlap"] = "(overlapped: STRATA_SPLIT_OVERLAP=1)" in logs
    if "--ple-io" in requested:
        if "PLE table locked in RAM (--ple-io ram)" in logs and "PLE table lock given back" not in logs:
            evidence["--ple-io"] = "ram"
        elif "PLE direct read probe:" in logs and "PLE on, table" in logs:
            evidence["--ple-io"] = "direct"
    if "--expert-cache" in requested and info.get("expert_slots_primary"):
        evidence["primary_slots"] = int(info["expert_slots_primary"])
        if requested["--expert-cache"] != "auto" and any(r.get("expert_hits", 0) > 0 for r in rows):
            evidence["--expert-cache"] = info["expert_slots_primary"]
    # Startup counts prove allocation only. DONE offload combines remote
    # execution and PCIe reads and cannot identify an individual device.
    for index, helper in enumerate(HELPERS, stages(case)):
        if helper in requested:
            match = re.search(rf"CUDA{index}: ([1-9]\d*) additional experts,", logs)
            if match:
                evidence[helper + "_slots"] = int(match[1])
    if "--peer-device" in requested:
        match = re.search(r"peer GPU 1: ([1-9]\d*) experts,", logs)
        if match:
            evidence["peer_slots"] = int(match[1])
    if "STRATA_PREFILL_LAYER_MAJOR" in requested:
        prompts = re.findall(r"strata prefill: layer-major \(layers (\d+)\.\.\d+\): (\d+) tokens", logs)
        if prompts:
            evidence["lm_prompts"] = len(prompts)
            starts = ["0"] + (case.split.split(",") if case.split else [])
            if (all(prompts.count((start, str(case.prompt))) >= case.slots * (1 + int(case.mode != "cold"))
                    for start in starts)
                    and "layer-major off" not in logs and "layer-major still off" not in logs):
                evidence["STRATA_PREFILL_LAYER_MAJOR"] = "1"
    if "STRATA_PREFILL_STREAM_MIN" in requested and "stream_all_min" in info:
        evidence["announced_stream_min"] = int(info["stream_all_min"])
    if ("--mmap-experts" in requested and "--resident-experts" not in requested and
            "strata generate: experts via mmap (" in logs and "resident RAM mode:" not in logs
            and any(r.get("experts_streamed", 0) > 0 for r in rows)):
        evidence["--mmap-experts"] = True
    if "STRATA_SPLIT_RING" in requested:
        match = re.search(r"streamed ring (\d+) slots", logs)
        if match:
            # This is the planning override. Both the short staged walk and
            # actual ring transfers increment experts_streamed.
            evidence["announced_split_ring"] = int(match[1])
    if record["kv"].startswith("kvarn"):
        if "STRATA_KV_HOST_REGISTER" in requested and "host copy is pinned with cudaHostRegister" in logs:
            # This diagnostic is emitted only once even for a mixed set of allocations.
            evidence["host_register_seen"] = True
        deltas = record.get("kv_delta", [])
        for key, metric in (("STRATA_KV_HOST_DMA", "writeback_bytes"),
                            ("STRATA_KV_PREFETCH", "prefetches")):
            if key in requested and deltas and all(d.get(metric) is not None for d in deltas):
                if sum(d[metric] for d in deltas):
                    evidence[key] = "1"
    record["effective"] = evidence
    record["unverified"] = sorted(k for k, value in requested.items() if evidence.get(k) != value)


def command(profile, case, kv):
    """Allow only benchmark inputs from the preset. Never launch its wrapper."""
    flags = {"--vision", "--no-prefill-borrow", "--mmap-experts", "--batch-mtp"}
    paths = MODEL_PATHS - {"--mtp"}
    values = paths | {"--expert-cache", "--prefill", "--vram-reserve-mib", "--kv", "--spec",
                      "--max-context", "--rope-scaling", "--rope-scale", "--yarn-orig-ctx",
                      "--ple-io", "--kv-resident", "--conversation-cache-mib", "--batch-groups"}
    requested = getattr(case, "contention", {})
    if "--resident-experts" in requested:
        flags.add("--resident-experts")
    values.update(key for key in PLACEMENT if key in requested and key not in flags)
    options = {}
    args = iter(profile["args"])
    for key in args:
        require(key in flags | values and key not in options, "unknown or duplicate profile flag")
        value = None if key in flags else next(args, None)
        require(key in flags or (isinstance(value, str) and not value.startswith("--")),
                "invalid profile value")
        options[key] = value
    require(paths - {"--native"} <= options.keys() and options.get("--kv") == "int8",
            "expected INT8 GGUF preset")
    require(profile.get("user_args", []) in ([], ["--kv-resident", options["--kv-resident"]]),
            "unexpected preset overrides")
    if hasattr(case, "contention"):
        for key, default in (("--ple-io", "direct"), ("--expert-cache", "auto")):
            require(options.get(key, default) == default or key in requested,
                    f"pass {key} explicitly for a non-default preset")
    for key in ("--spec", "--batch-groups", "--batch-mtp"):
        options.pop(key, None)
    for key in PLACEMENT:
        if key in requested:
            value = None if key in flags else requested[key]
            if key not in ("--ple-io", "--expert-cache"):
                require(options.get(key, value) == value, f"conflicting {key} profile")
            options[key] = value
    options.update({"--max-context": str(case.context),
                    "--kv-resident": "0" if case.resident == "auto" else str(case.resident)})
    if getattr(case, "prefill", None) is not None:
        options["--prefill"] = str(case.prefill)
    if "/" in kv:
        del options["--kv"]
        options["--k"], options["--v"] = kv.split("/")
    else:
        options["--kv"] = kv
    if kv.startswith("kvarn"):
        if case.tail is not None:
            options["--kv-tail"] = str(case.tail)
        if case.iters is not None:
            options["--kv-kvarn-iters"] = str(case.iters)
    if case.split:
        options["--layer-split"] = case.split
    if case.slots > 1:
        options["--batch"] = str(case.slots)
        options["--batch-groups"] = str(case.groups)
        if case.mtp:
            options["--batch-mtp"] = None
    options["--conversation-cache-min-tokens"] = "1024"
    if case.mtp:
        options.update({"--mtp": profile.get("qwen4_mtp"), "--spec": "2", "--spec-min-p": "0.5"})
    else:
        options.update({"--spec": "2", "--suffix-draft": "0", "--lookup-max-t": "0"})
    env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, case.gpus)),
           "STRATA_BATCH_MTP": "0", "STRATA_PIPED_MTP": str(int(case.mtp and case.groups > 1)),
           "STRATA_FILE_RELEASE": "1", "STRATA_KV_BENCH": str(int(not case.legacy))}
    env.update({k: v for k, v in requested.items() if k in SWITCHES})
    argv = ["--serve"]
    public = {}
    for key, value in options.items():
        if key in MODEL_PATHS:
            require(isinstance(value, str) and value.strip() and not value.startswith("--")
                    and not any(c in value for c in "\r\n\0") and Path(value).name not in ("", ".."),
                    f"invalid {key} path")
        argv.append(key)
        if value is not None:
            argv.append(value)
        public[key] = Path(value).name if key in MODEL_PATHS else value
    return argv, env, public


def effective_window(case):
    # layer.cpp kv_plan, CUDA floor with STRATA_* stripped, Qwen4 four-cell pages.
    if "STRATA_KV_MAIN_OFF" in getattr(case, "contention", {}):
        return 0
    cells = (max(4096, case.resident) + 3) // 4 * 4
    return cells if case.resident and cells < case.context else 0


SESSION = re.compile(r"strata generate: layer split: CUDA(\d+) holds its weights, session \[(\d+), (\d+)\)")
RETRY = re.compile(r"strata generate: short of GPU memory: the KV window is (\d+) cells a layer in VRAM "
                   r"instead of (the whole context|\d+), the rest is read from RAM: the context "
                   r"\((\d+) tokens\) is unchanged")
RETRY_WINDOWS = (20480, 8192, 4096)


def placement(case, info, logs):
    sessions = [list(map(int, match)) for match in SESSION.findall(logs)]
    retries = RETRY.findall(logs)
    expected = [] if case.resident != "auto" else [
        (info.get("kv_resident"), "the whole context", str(case.context))]
    require(retries == expected, "missing or unexpected automatic window retry")
    selected = dict(cuts=[row[1] for row in sessions], sessions=sessions,
                    window=int(info["kv_resident"]), stages=int(info["prefill_stages"]),
                    retry=int(retries[0][0]) if retries else None)
    validate_placement(case, info, selected)
    return selected


def validate_placement(case, info, selected):
    require(isinstance(selected, dict), "missing automatic placement")
    cuts = selected["cuts"]
    require(selected["stages"] == stages(case) and info.get("prefill_stages") == str(stages(case))
            and len(cuts) == stages(case) - 1 and cuts[0] >= 2
            and [*cuts, 40] == sorted({*cuts, 40})
            and selected["sessions"] == [[gpu, start, stop] for gpu, (start, stop)
                                          in enumerate(zip(cuts, [*cuts[1:], 40]), 1)],
            "invalid automatic layer split")
    window = selected["window"]
    require(info.get("kv_resident") == str(window), "inconsistent automatic window")
    if case.resident == "auto":
        require(window in RETRY_WINDOWS and window < case.context and selected["retry"] == window
                and case.expect_retry in (None, window), "invalid automatic window retry")
    else:
        require(window == effective_window(case) and selected["retry"] is None,
                "unexpected automatic window change")


def check_info(case, kv, info, logs):
    expected = {"context": case.context, "kv": kv, "kv_resident": effective_window(case),
                "prefill_stages": stages(case), "prefill_cap": case.prefill,
                "batch_slots": case.slots if case.slots > 1 else 0}
    if case.slots > 1:
        expected["batch_groups"] = case.groups
    if case.mtp:
        # The default suffix lookup can widen INFO spec beyond the MTP window.
        spec = int(info["spec"])
        cap = int(info.get("mtp_max", 0))
        require((spec == 2 and cap in (0, 2)) or
                (spec >= 2 and cap == 2 and int(info.get("lookup", 0)) > 0),
                "effective MTP window mismatch")
    else:
        expected.update(spec=2, mtp_max=0, lookup=0)
        require("strata mtp: draft layer loaded" not in logs and "--batch-mtp:" not in logs,
                "unexpected MTP drafters")
    if kv.startswith("kvarn"):
        expected.update(kv_extended=kv, T=case.tail if case.tail is not None else 128)
        if case.iters is not None:
            expected["I"] = case.iters
    for key, value in expected.items():
        require(info.get(key, "0" if key == "batch_slots" else None) == str(value),
                f"effective {key} mismatch")
    if case.split:
        cuts = list(map(int, case.split.split(","))) + [40]
        for gpu, (start, stop) in enumerate(zip(cuts, cuts[1:]), 1):
            require(f"CUDA{gpu} holds its weights, session [{start}, {stop})" in logs,
                    "layer split changed")
    if case.mtp and case.slots > 1:
        require(f"--batch-mtp: {case.slots} slot drafters on CUDA{stages(case)-1}" in logs,
                "missing MTP drafters")
        if case.groups > 1:
            n = case.slots // case.groups
            require(f"STRATA_PIPED_MTP: {case.groups} pipelined groups of {n} "
                    f"slot{'s' if n != 1 else ''} draft up to 1 MTP proposal per slot each window" in logs,
                    "missing or changed piped MTP")


COUNTERS = ("reads", "misses", "bytes", "evictions", "overflow", "fallback")
TRANSFER_COUNTERS = ("staged_bytes", "affine_bytes", "direct_bytes", "provisional_bytes",
                     "writeback_bytes", "kernel_writeback_bytes", "prefetches")
BACKING_GAUGES = ("target_cells", "target_streamed", "target_allocated", "target_registered",
                  "target_fallback", "draft_cells", "draft_allocated", "draft_registered",
                  "draft_fallback", "draft_retry")
PREFILL_COUNTERS = ("pf_chunks", "pf_rows", "pf_rows_squared", "pf_ring_chunks", "pf_ring_width",
                    "pf_ring_width_squared", "pf_ring_copies", "pf_staged_copies",
                    "pf_layer_major_copies", "pf_peer_cache_rows", "pf_peer_stream_rows",
                    "pf_dma_writes", "pf_kernel_writes", "pf_prefetch_eligible", "pf_prefetch_calls",
                    "pf_prefetch_joined", "pf_hand_peer", "pf_hand_host", "pf_hand_piped", "pf_hand_pieces")


def counter_delta(before, after):
    counters = list(COUNTERS)
    for key in (*TRANSFER_COUNTERS, *PREFILL_COUNTERS):
        require((key in before) == (key in after), "KV counter schema changed")
        if key in before:
            counters.append(key)
    a, b = ({key: int(row[key]) for key in counters} for row in (before, after))
    delta = {key: b[key] - a[key] for key in counters}
    for sample in (a, b, delta):
        require(min(sample.values()) >= 0, "negative or reset KV counter")
        for subset, total in (("affine_bytes", "bytes"), ("provisional_bytes", "direct_bytes")):
            if subset in sample:
                require(total in sample and sample[subset] <= sample[total], "invalid KV byte subset")
    require(delta["overflow"] == 0, "KV overflow")
    for key in TRANSFER_COUNTERS:
        delta.setdefault(key, None)
    return delta


def check_stats(case, kv, before, after):
    slots = range(-1, case.slots if case.slots > 1 else 0)
    owners = {(stage, slot) for stage in range(stages(case)) for slot in slots}
    require(set(before) == set(after) == owners, "missing KV owner")
    # Older engines may emit draft_mode alone. Once any new field appears,
    # require the complete serving schema across both barriers and every owner.
    activity = any(key in row for snapshot in (before, after) for row in snapshot.values()
                   for key in (*BACKING_GAUGES, *PREFILL_COUNTERS))
    deltas = []
    layers = [int(before[stage, -1]["layers"]) for stage in range(stages(case))]
    require(min(layers) >= 0 and sum(layers) > 0, "no QSA layers")
    for stage, slot in sorted(owners):
        a, b = before[stage, slot], after[stage, slot]
        window = effective_window(case) if layers[stage] else 0
        for row in (a, b):
            require(int(row["layers"]) == layers[stage], "QSA ownership changed")
            require(row["kv"] == kv and int(row["resident"]) == window, "KV policy changed")
        delta = counter_delta(a, b)
        if activity:
            require(all((key in delta) == (slot == -1) for key in PREFILL_COUNTERS),
                    "missing or misplaced stage prefill counters")
            for key in (*BACKING_GAUGES, "draft_mode"):
                require(key in a and key in b, "missing KV backing gauge")
                value = int(a[key])
                require(value == int(b[key]), "KV backing changed")
                if key == "draft_mode":
                    require(value in (-1, 0, 1, 2), "invalid draft mode")
                else:
                    require(value >= 0, "negative KV backing gauge")
                delta[key] = value
            require(delta["target_fallback"] <= delta["target_allocated"] + delta["target_registered"]
                    <= layers[stage] and delta["target_streamed"] <= layers[stage],
                    "invalid target backing counts")
            require(delta["draft_fallback"] <= delta["draft_allocated"] + delta["draft_registered"]
                    <= 1 and delta["draft_retry"] <= 1, "invalid draft backing flags")
            if delta["draft_mode"] == -1:
                require(not any(delta[key] for key in BACKING_GAUGES if key.startswith("draft_")),
                        "backing reported for absent draft")
        if window and (slot >= 0 or case.slots == 1):
            require(delta["reads"] > 0, "no streamed reads on active owner")
            if case.prompt + case.decode >= window:
                require(delta["misses"] and delta["bytes"],
                        f"no proven RAM refill on stage {stage} slot {slot}")
        deltas.append(dict(stage=stage, slot=slot, layers=layers[stage], **delta))
    return deltas


# Only retain the fixed diagnostic and the numbers used by the checks.
# Native lines may also contain model paths, errors and other private data.
DIAGNOSTIC = re.compile(
    r"strata generate: (?:"
    r"layer split: CUDA\d+ holds its weights, session \[\d+, \d+\)"
    r"|--batch-mtp: \d+ slot drafters on CUDA\d+"
    r"|STRATA_PIPED_MTP: \d+ pipelined groups? of \d+ slots? draft up to \d+ MTP proposals? per slot each window"
    r"|peer GPU \d+: \d+ experts,"
    r"|CUDA\d+: \d+ additional experts,"
    r"|resident RAM mode:|WARNING: the (?:whole )?resident RAM mode does not fit"
    r"|experts via mmap \("
    r"|PLE table locked in RAM \(--ple-io ram\)|PLE direct read probe:|PLE on, table)"
    r"|strata serve: (?:PLE table lock given back|lookup chain:"
    r"|suffix drafts:(?: \d+ windows, \d+ of \d+ drafts accepted)?"
    r"|layer split: \d+% of the experts resident, the prompt path's streamed ring \d+ slots"
    r"|layer split: layers (?:\d+-\d+ \(CUDA\d+\), )+one hand-off per window"
    r"(?: \(overlapped: STRATA_SPLIT_OVERLAP=1\))?)"
    r"|strata prefill: layer-major (?:\(layers \d+\.\.\d+\): \d+ tokens|still off|off)"
    r"|strata mtp: draft layer loaded"
    r"|strata mtp: no pinned RAM left for the draft layer"
    r"|strata mtp: target K/V kvarn[2-8](?:/kvarn[2-8])?, draft K/V (?:int8|q4_0) \(mode [0-2]\)"
    r"|strata: KV streaming: the host copy is pinned with cudaHostRegister")


def diagnostic(line):
    match = DIAGNOSTIC.match(line) or PIPE_PLAN.match(line) or RETRY.match(line)
    if match:
        return match[0]
    prompt = re.match(r"strata serve: prompt \d+ tokens = ", line)
    if prompt:
        drafts = re.search(r"drafts accepted \d+ of \d+,", line)
        return prompt[0] + (drafts[0] if drafts else "")
    return None


class Engine:
    """Drain stdout independently so long prompt writes cannot block token reads."""

    def __init__(self, exe, argv, switches, timeout):
        self.lines = queue.Queue()
        self.logs = []
        self.timeout = timeout
        self.begin()
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("STRATA_")}
        self.p = subprocess.Popen([str(exe), *argv], cwd=exe.parent, env={**env, **switches},
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                  errors="replace", bufsize=1)
        self.readers = [threading.Thread(target=self.drain, args=(pipe,), daemon=True)
                        for pipe in (self.p.stdout, self.p.stderr)]
        self.writer = ThreadPoolExecutor(max_workers=1)
        for t in self.readers:
            t.start()

    def drain(self, pipe):
        for line in pipe:
            if pipe is self.p.stdout:
                self.lines.put((time.monotonic(), line.split()))
            elif signal := diagnostic(line):
                self.logs.append(signal + "\n")
        if pipe is self.p.stdout:
            self.lines.put((time.monotonic(), ["EOF"]))

    def begin(self):
        self.deadline = time.monotonic() + self.timeout

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        require(seconds > 0, "engine deadline exceeded")
        return seconds

    def read(self):
        try:
            when, words = self.lines.get(timeout=self.remaining())
        except queue.Empty:
            raise Invalid("engine deadline exceeded") from None
        self.remaining()
        require(words and words[0] not in ("ERR", "BERR", "EOF"), "engine error or EOF")
        return when, words

    def send(self, cmd):
        def write():
            self.p.stdin.write(cmd + "\n")
            self.p.stdin.flush()

        # A busy engine can stop draining stdin during a multi-megabyte BGEN.
        # On expiry close(False) kills the child before joining the writer.
        self.remaining()
        try:
            self.writer.submit(write).result(timeout=self.remaining())
        except WriteTimeout:
            raise Invalid("engine write deadline exceeded") from None

    def ready(self):
        info = {}
        while True:
            _, words = self.read()
            if words[0] == "INFO":
                info.update(fields(words[1:]))
            if words[0] == "READY":
                require(words[1] == info.get("context"), "READY and INFO disagree")
                return info

    def stats(self):
        self.begin()
        self.send("KVSTATS")
        result = {}
        while True:
            _, words = self.read()
            if words[0] == "KV_END":
                return result
            require(words[0] == "KV_BENCH", "unexpected KVSTATS reply")
            row = fields(words[1:])
            require(len(row) == len(words) - 1, "duplicate or malformed KV counter")
            key = int(row["stage"]), int(row["slot"])
            require(key not in result, "duplicate KV owner")
            result[key] = row

    def close(self, success):
        try:
            if success:
                self.begin()
                self.send("QUIT")
                require(self.p.wait(timeout=min(60, self.remaining())) == 0, "nonzero engine exit")
        finally:
            if self.p.poll() is None:
                self.p.kill()
                self.p.wait()
            self.writer.shutdown()
            for t in self.readers:
                t.join()
            for pipe in (self.p.stdin, self.p.stdout, self.p.stderr):
                pipe.close()


def requests(engine, case, prompts, limit, results, pin=0):
    """DONE belongs to the next admission. BT and BDONE can interrupt any admission."""
    batch = case.slots > 1
    extra = f"pin={pin} " if pin else ("slot_read=1 " if batch else "")
    commands = [(f"BGEN {slot} {limit} " if batch else f"GEN {limit} ") + extra + ids
                for slot, ids in enumerate(prompts)]
    engine.begin()
    start = time.monotonic()
    admitting = finished = 0
    active = set()

    def dispatch(slot):
        results.append(dict(slot=slot, dispatch=time.monotonic() - start, tokens=[]))
        engine.send(commands[slot])

    if case.arrival == "serial":
        dispatch(0)
    else:
        for slot in range(case.slots):
            if slot and case.arrival == "staggered":
                require(case.stagger < engine.remaining(), "stagger exceeds deadline")
                time.sleep(case.stagger)
            dispatch(slot)
    while finished < case.slots:
        stamp, words = engine.read()
        t = stamp - start
        op = words[0]
        if op not in ("T", "BT", "DONE", "BADM", "BDONE"):
            continue
        slot = int(words[1]) if op.startswith("B") else admitting
        require(0 <= slot < len(results), "wrong slot")
        row = results[slot]
        if op in ("T", "BT"):
            require(slot in active if op == "BT" else "prompt" not in row, "misrouted token")
            row["tokens"].append(t)
            continue
        if op == "BADM":
            require(slot == admitting and words[2] == "1" and "prompt" in row, "admission failed")
            row["admit"] = t
            active.add(slot)
            admitting += 1
            continue
        if op == "DONE":
            require("prompt" not in row and int(words[1]) == len(row["tokens"]), "bad DONE")
            row.update(prompt=int(words[2]), prompt_ms=float(words[3]), decode_ms=float(words[4]),
                       accepted=int(words[6]), proposed=int(words[7]), reused=int(words[8]),
                       fresh=int(words[14]), finish=words[5])
            require(words[5] == "length", "early admission stop")
            extra = fields(words[16:])
            row.update(expert_hits=int(words[9]), expert_lookups=int(words[10]),
                       expert_ram_reads=int(words[11]), expert_file_reads=int(words[12]),
                       expert_file_mb=float(words[13]), expert_offload=int(words[15]))
            for key in ("experts_streamed", "chunk"):
                if key in extra:
                    row[key] = int(extra[key])
            if not case.mtp:
                require(row["accepted"] == row["proposed"] == 0, "unexpected admission drafts")
            if batch:
                continue
        else:
            require(slot in active and int(words[2]) == len(row["tokens"]), "bad BDONE")
            active.remove(slot)
            extra = fields(words[5:])
            row["finish"] = words[3]
            row["decode_ms"] += float(words[4])
            row["prompt_ms"] += float(extra.get("read", 0))
            row["proposed"], row["accepted"] = map(int, extra.get("drafts", "0:0").split(":"))
            if not case.mtp:
                require(row["accepted"] == row["proposed"] == 0, "unexpected batch drafts")
        row["end"] = t
        require(row["finish"] == "length" and len(row["tokens"]) == limit, "truncated reply")
        finished += 1
        if case.arrival == "serial" and finished < case.slots:
            dispatch(finished)
    if batch and case.arrival != "serial":
        require(max(r["admit"] for r in results) < min(r["end"] for r in results),
                "not all slots were active together")


def validate_rows(case, rows):
    require(len(rows) == case.slots, "missing client")
    for slot, r in enumerate(rows):
        require(r.get("slot", slot) == slot, "unexpected client order")
        require(r["prompt"] == case.prompt and 0 < r["fresh"] <= case.prompt, "prompt size changed")
        require(len(r["tokens"]) == case.decode, "truncated reply")
        expected = case.prompt - case.suffix if case.mode == "reuse" else 0
        require(r["reused"] == expected and r["fresh"] == case.prompt - expected,
                "unexpected prefix reuse or fresh token count")
        require(0 <= r["accepted"] <= r["proposed"] and (r["proposed"] > 0) == case.mtp,
                "drafting mismatch")
        require(all(0 < r[k] < math.inf for k in ("decode_ms", "prompt_ms")), "missing engine timing")


def solo_drafts(row, logs, warmed):
    """DONE counts suffix drafts too. Attribute only this request's non-lookup proposals."""
    require("strata mtp: draft layer loaded" in logs, "no MTP layer evidence")
    require("strata serve: lookup chain:" not in logs, "unexpected lookup chain")
    # generate.cpp writes a prompt summary after each DONE. Its suffix summary
    # follows when the request ran any suffix windows. Readers have joined here.
    parts = re.split(r"strata serve: prompt \d+ tokens = ", logs)
    require(len(parts) == 2 + int(warmed), "ambiguous MTP request summary")
    summary = parts[-1]
    total = re.search(r"drafts accepted (\d+) of (\d+),", summary)
    require(total and tuple(map(int, total.groups())) == (row["accepted"], row["proposed"]),
            "MTP summary disagrees with DONE")
    suffix = re.findall(r"strata serve: suffix drafts: \d+ windows, (\d+) of (\d+) drafts accepted", summary)
    require(summary.count("strata serve: suffix drafts:") == len(suffix) <= 1, "ambiguous suffix count")
    kept, offered = map(int, suffix[0]) if suffix else (0, 0)
    row["mtp_proposed"] = row["proposed"] - offered
    row["mtp_accepted"] = row["accepted"] - kept
    require(kept <= offered and row["mtp_proposed"] > 0 and
            0 <= row["mtp_accepted"] <= row["mtp_proposed"], "unverified MTP drafting")


def load_prompt_set(case):
    data = json.loads(case.prompt_set.read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict) and set(data) == {"timed", "warmup", "warmup_decode"},
            "expected timed, warmup and warmup_decode")
    cap = data["warmup_decode"]
    require(type(cap) is int and cap >= 2, "invalid warmup decode cap")
    encoded = []
    for name in ("timed", "warmup"):
        rows = data[name]
        require(isinstance(rows, list) and len(rows) == case.slots, "expected one prompt per slot")
        require(all(isinstance(row, list) and len(row) >= 2 and
                    all(type(t) is int and 0 <= t < 2**31 for t in row) for row in rows),
                "invalid public token IDs")
        size = len(rows[0])
        require(all(len(row) == size for row in rows), "unequal prompt lengths")
        if name == "timed":
            require(size == case.prompt, "timed prompt length mismatch")
        else:
            require(size + cap + 2 <= case.context, "warmup exceeds context")
            case.warmup_prompt = size
            case.warmup_decode = cap
        encoded.append([",".join(map(str, row)) for row in rows])
    require(len(set(encoded[0] + encoded[1])) == 2 * case.slots, "duplicate exact prompts")
    return encoded


def prompts(case, corpus, index, warm=False):
    size = case.prompt
    if warm and case.mode == "reuse":
        size -= case.suffix
    elif warm:
        size = min(size, 4096)
    base = 1000 + (index * 2 + int(warm and case.mode != "reuse")) * case.slots
    result = []
    for slot in range(case.slots):
        ids = [str(base + slot)] + [corpus[(i + slot * 137) % len(corpus)] for i in range(size - 1)]
        if warm and case.mode == "reuse":
            # pin=N requires N < prompt length - 1. Diverge exactly at N.
            next_id = corpus[(size - 1 + slot * 137) % len(corpus)]
            ids.extend(["500" if next_id != "500" else "501", "502"])
        result.append(",".join(ids))
    return result


def run(case, profile, record, timed, prime):
    kv = record["kv"]
    argv, env, public = command(profile, case, kv)
    record.update(args=public, switches=env, rows=[])
    engine = Engine(case.exe, argv, env, case.timeout)
    success = False
    try:
        info = engine.ready()
        record["info"] = {key: info[key] for key in (
            "context", "kv", "kv_extended", "T", "I", "prefill_stages", "prefill_cap",
            "kv_mapped_bytes", "kv_reserved_bytes", "ring_cap", "R", "bits",
            "expert_slots", "expert_slots_primary", "expert_cache_mib", "expert_cache_primary_mib",
            "stream_all_min", "prefill_pipe", "arena_mib",
            "batch_slots", "batch_groups", "spec", "mtp_max", "lookup", "kv_resident", "engine", "vram_free_mib"
        ) if key in info}
        if prime:
            record["warmup"] = []
            pin = case.prompt - case.suffix if case.mode == "reuse" else 0
            requests(engine, case, prime, case.warmup_decode, record["warmup"], pin=pin)
        before = {} if case.legacy else engine.stats()
        requests(engine, case, timed, case.decode, record["rows"])
        if not case.legacy:
            after = engine.stats()
        validate_rows(case, record["rows"])
        success = True
    finally:
        engine.close(success)
    logs = "".join(engine.logs)
    if case.split == "auto":
        # Wait for stderr to drain. Resolve only this arm, preserving the requested argv.
        record["placement"] = selected = placement(case, info, logs)
        case = argparse.Namespace(**vars(case))
        case.split = ",".join(map(str, selected["cuts"]))
        case.resident = selected["window"]
    if not case.legacy:
        record["kv_delta"] = check_stats(case, kv, before, after)
    check_info(case, kv, info, logs)
    if getattr(case, "contention", None):
        observe_contention(case, record, logs)
    if case.mtp and case.slots == 1:
        solo_drafts(record["rows"][0], logs, bool(prime))
    record["status"] = "legacy" if case.legacy else "measured"


def metrics(rows):
    result = {"aggregate_tps": sum(len(r["tokens"]) for r in rows) /
              (max(r["end"] for r in rows) - min(r["dispatch"] for r in rows))}
    for r in rows:
        duration = r["end"] - r["dispatch"]
        n = len(r["tokens"])
        prefix = f"slot{r['slot']}."
        result[prefix + "prompt_tps"] = 1000 * r["fresh"] / r["prompt_ms"]
        result[prefix + "decode_tps"] = 1000 * n / r["decode_ms"]
        result[prefix + "client_tps"] = n / duration
        result[prefix + "ttft_s"] = r["tokens"][0] - r["dispatch"]
        result[prefix + "duration_s"] = duration
        result[prefix + "itl_s"] = np.diff(r["tokens"])
    return result


def compare(candidate, control, draws):
    """Resample whole paired rounds, preserving the tokens within each round."""
    left, right = [[metrics(r["rows"]) for r in records] for records in (candidate, control)]
    report = {}
    for name in left[0]:
        a, b = (np.asarray([m[name] for m in group]) for group in (left, right))
        rate = name.endswith("_tps")
        for q in ([50] if rate else [50, 95]):
            x, y = float(np.percentile(a, q)), float(np.percentile(b, q))
            require(x > 0 and y > 0 and math.isfinite(x + y), "invalid timing")
            ratios = []
            for i in range(0, len(draws), 32):
                idx = draws[i:i+32]
                c, d = (np.percentile(v[idx].reshape(len(idx), -1), q, axis=1) for v in (a, b))
                require(np.all(d > 0), "undefined control rate or latency")
                ratios.extend(c / d)
            low, high = map(float, np.percentile(ratios, [2.5, 97.5]))
            if rate:
                verdict = "pass" if low >= .90 else "fail" if high < .90 else "inconclusive"
            else:
                verdict = "pass" if high <= 1.10 else "fail" if low > 1.10 else "inconclusive"
            report[f"{name}.p{q}"] = dict(candidate=x, control=y, ratio=x/y,
                                           lower=low, upper=high, verdict=verdict)
    return report


def qualify(case, records):
    if set(records) != set(formats_for(case)) or any(
           len(group) != case.rounds or any(r["status"] == "error" for r in group)
           for group in records.values()):
        return {"status": "incomplete"}
    if case.split == "auto":
        first = records[case.candidate][0].get("placement")
        for group in records.values():
            for record in group:
                try:
                    validate_placement(case, record["info"], record.get("placement"))
                except (Invalid, KeyError, TypeError, ValueError):
                    return dict(status="incomplete", error="missing or invalid automatic placement")
                if record["placement"] != first:
                    return dict(status="incomplete", error="unmatched automatic placement")
    if case.legacy or case.rounds < 40:
        return {"status": "smoke"}
    for kv, group in records.items():
        for i, record in enumerate(group):
            if case.contention and (not record.get("rows") or record.get("unverified") != [] or any(
                    record.get("effective", {}).get(k) != v for k, v in case.contention.items())):
                return dict(status="incomplete", error=f"unverified contention mode for {kv} in round {i}")
            deltas = record.get("kv_delta")
            if not deltas or any(d.get(key) is None for d in deltas for key in TRANSFER_COUNTERS):
                return dict(status="incomplete", error=f"missing KV transfer counters for {kv} in round {i}")
    draws = np.random.default_rng(42).integers(case.rounds, size=(2000, case.rounds))
    pairs = {}
    reference = {}
    candidate = records[case.candidate]
    for kv, group in records.items():
        if kv == case.candidate:
            continue
        for i, (a, b) in enumerate(zip(candidate, group)):
            left, right = ([(r["slot"], r["reused"], r["fresh"]) for r in sample["rows"]]
                           for sample in (a, b))
            if left != right:
                return dict(status="incomplete", error=f"unmatched request lengths vs {kv} in round {i}")
        comparison = compare(candidate, group, draws)
        if kv == "fp16":
            reference[kv] = comparison
        else:
            pairs[kv] = comparison
    verdicts = {m["verdict"] for pair in pairs.values() for m in pair.values()}
    status = "fail" if "fail" in verdicts else "pass" if verdicts == {"pass"} else "inconclusive"
    missing = sorted(set(case.exclude) - {"fp16"})
    if missing and status == "pass":
        status = "incomplete"
    return dict(status=status, comparisons=pairs, reference=reference, excluded_controls=missing)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", type=Path, help="one prior JSONL to continue into a fresh output")
    parser.add_argument("--round-seconds", type=int, default=0, help="minimum remaining UTC day budget")
    parser.add_argument("--candidate", default="kvarn4", help="e.g. kvarn4 or kvarn6/kvarn4")
    parser.add_argument("--exclude", action="append", choices=["q4_0", "k8v4", "fp8", "fp16"],
                        default=[], help="excluding a quantized control leaves the run unqualified")
    parser.add_argument("--legacy", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--corpus", type=Path)
    source.add_argument("--prompt-set", type=Path, help="fixed natural warmup and measured token arrays")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="deadline in seconds per startup, request round (including writes), or stats call")
    parser.add_argument("--rounds", type=int, required=True, help="under 40 gives smoke data only")
    parser.add_argument("--mode", choices=["cold", "warm", "reuse"], default="cold")
    parser.add_argument("--suffix", type=int, default=2048, help="fresh suffix for reuse")
    parser.add_argument("--arrival", choices=["simultaneous", "staggered", "serial"], default="simultaneous")
    parser.add_argument("--stagger", type=float, default=.1, help="seconds between writes")
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--tail", type=int)
    parser.add_argument("--iters", type=int, choices=[8, 16])
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--split", default="22", help="comma-separated layer cuts, 'none' for one GPU or 'auto'")
    parser.add_argument("--context", type=int, default=524288)
    parser.add_argument("--resident", type=lambda x: x if x == "auto" else int(x), default=196608,
                        help="fixed cells or 'auto' to start fully resident and require a native spill retry")
    parser.add_argument("--expect-retry", type=int, choices=RETRY_WINDOWS,
                        help="require this final retry size with --split auto --resident auto")
    parser.add_argument("--no-mtp", dest="mtp", action="store_false")
    parser.add_argument("--resident-experts", action="store_true", default=None)
    parser.add_argument("--mmap-experts", action="store_true", default=None)
    parser.add_argument("--ple-io", choices=("direct", "mmap", "ram"))
    parser.add_argument("--prefill-pipe", choices=("0", "1"))
    parser.add_argument("--prefill", type=int, help="override the profile's prompt chunk cap")
    parser.add_argument("--peer-device", choices=("1",))
    for key in ("--expert-cache", *HELPERS):
        parser.add_argument(key, metavar="SLOTS")
    parser.add_argument("--switch", action="append", default=[], metavar="NAME=N",
                        help="explicit benchmark switches: " + ", ".join(SWITCHES))
    c = parser.parse_args(argv)
    if c.prefill is not None and not 1 <= c.prefill <= c.context:
        parser.error("invalid prefill chunk cap")
    if c.prompt_set and c.mode != "warm":
        parser.error("--prompt-set requires --mode warm")
    c.warmup_decode = c.decode
    if c.split == "none":
        c.split = ""
    if not re.fullmatch(r"kvarn[2-8](/kvarn[2-8])?", c.candidate):
        parser.error("expected KVarN format")
    if (c.rounds < 1 or c.round_seconds < 0 or c.round_seconds >= 86400
            or c.timeout <= 0 or c.slots < 1 or c.groups < 1 or c.slots % c.groups):
        parser.error("invalid rounds, timeout or slot groups")
    if not math.isfinite(c.stagger) or c.stagger <= 0:
        parser.error("stagger must be positive")
    if c.resident == "auto":
        if c.split != "auto" or c.context <= (c.expect_retry or min(RETRY_WINDOWS)):
            parser.error("automatic spill requires --split auto and a smaller retry window")
    elif c.expect_retry is not None:
        parser.error("--expect-retry requires --resident auto")
    if c.split == "auto" and (c.legacy or not 2 <= len(c.gpus) <= 8):
        parser.error("automatic split requires 2..8 GPUs and telemetry")
    try:
        cuts = [int(x) for x in c.split.split(",")] if c.split and c.split != "auto" else []
    except ValueError:
        parser.error("invalid layer cuts")
    extra_devices = selection(parser, c)
    if (len(c.gpus) != len(set(c.gpus)) or min(c.gpus) < 0 or len(c.gpus) != stages(c)+extra_devices
            or [0, *cuts, 40] != sorted({0, *cuts, 40}) or (not c.split and c.groups != 1)):
        parser.error("use distinct GPUs and valid layer cuts")
    if not ((c.resident == "auto" or 0 <= c.resident <= c.context) and c.decode >= 2 and c.prompt >= 2
            and c.decode + c.prompt + 2 <= c.context):
        parser.error("invalid window or insufficient context")
    if c.mode == "reuse" and not 0 < c.suffix < c.prompt:
        parser.error("reuse needs a shorter positive suffix")
    c.exe = c.exe.resolve(strict=True)
    return c


def formats_for(case):
    return [kv for kv in ["int8", "q4_0", "k8v4", "fp8", "fp16", case.candidate]
            if kv not in case.exclude]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def native_shards(path):
    """Match gguf_split_paths before resolving symlinks, starting from any shard."""
    split = re.search(r"-([0-9]{5})-of-([0-9]{5})\.gguf\Z", path.name)
    if not split or not 1 <= int(split[1]) <= int(split[2]):
        yield path
        return
    for number in range(1, int(split[2]) + 1):
        name = path.name[:split.start(1)] + f"{number:05d}" + path.name[split.end(1):]
        shard = path.with_name(name)
        try:
            with shard.open("rb"):
                pass
        except OSError:
            raise Invalid(f"missing or unreadable --native shard {number} of {split[2]}") from None
        yield shard


def identity(case, profile):
    """Only the opaque comparison value is saved. Do not persist private paths or GPU IDs."""
    args, switches, _ = command(profile, case, case.candidate)
    inputs = [case.exe, case.profile, Path(__file__)]
    if case.corpus or case.prompt_set:
        inputs.append(case.corpus or case.prompt_set)
    for option in sorted(MODEL_PATHS):
        if option in args:
            path = case.exe.parent / args[args.index(option) + 1]
            require(path.is_file() or (option in ("--pack", "--mtp") and path.is_dir()),
                    f"missing or invalid {option} input")
            if option == "--native":
                inputs.extend(native_shards(path))
            else:
                inputs.append(path)
    metadata = []
    for path in inputs:
        if path.is_dir():
            require(any(path.iterdir()), "empty model directory")
            metadata.append(str(path.resolve()))
        for item in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if item.is_dir():
                continue
            stat = item.stat()
            metadata.append((str(item.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino))
    devices = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,driver_version,power.limit",
        "--format=csv,noheader,nounits"], text=True, timeout=20, stderr=subprocess.DEVNULL)
    require(devices.strip(), "missing GPU identity")
    environment = {k: v for k, v in os.environ.items() if k.upper().startswith(
        ("CUDA_", "NVIDIA_TF32_", "OMP_", "CUBLAS_"))}
    return digest([metadata, args, switches, devices, platform.node(), platform.platform(),
                   platform.python_version(), np.__version__, environment])


def campaign(case, profile):
    # File contents for executable and small inputs. Model files are immutable by contract.
    files = [case.exe, Path(__file__)]
    if case.corpus or case.prompt_set:
        files.append(case.corpus or case.prompt_set)
    contents = []
    for path in files:
        checksum = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                checksum.update(chunk)
        contents.append(checksum.hexdigest())
    return dict(case={k: v.name if isinstance(v, Path) else v for k, v in vars(case).items()
                      if k not in ("resume", "output", "round_seconds")},
                bootstrap="2000 paired rounds resamples, seed 42, central 95%, min 40 rounds",
                inputs=digest(contents), environment=identity(case, profile))


def utc():
    return datetime.now(timezone.utc)


def round_order(formats, index):
    return formats if index % 2 == 0 else formats[::-1]


def can_start(start, seconds):
    return (start + timedelta(seconds=seconds)).date() == start.date()


def validate_arm(case, profile, row, kv, index, day, previous):
    require(row.get("kv") == kv and row.get("round") == index and index < case.rounds,
            "changed format order or round")
    require(row["status"] == ("legacy" if case.legacy else "measured") and "error" not in row,
            "failed or invalid arm")
    start, end = (datetime.fromisoformat(row[k]) for k in ("started", "ended"))
    require(start.tzinfo == end.tzinfo == timezone.utc and start < end and
            (previous is None or previous <= start) and
            start.date().isoformat() == end.date().isoformat() == row["day"] == day,
            "mixed-day or out-of-order timestamps")
    _, switches, args = command(profile, case, kv)
    require(row["args"] == args and row["switches"] == switches, "changed engine settings")
    if case.split == "auto":
        validate_placement(case, row["info"], row.get("placement"))
    validate_rows(case, row["rows"])
    if case.prompt_set:
        warm = argparse.Namespace(**vars(case))
        warm.prompt, warm.decode = case.warmup_prompt, case.warmup_decode
        validate_rows(warm, row["warmup"])
    for slot, r in enumerate(row["rows"]):
        times = [r["dispatch"], *r["tokens"], r["end"]]
        require(r["slot"] == slot and r["finish"] == "length" and all(math.isfinite(t) for t in times)
                and 0 <= times[0] < times[1] and times == sorted(times), "invalid timing record")
        if case.slots > 1:
            require(r["dispatch"] <= r["admit"] < r["end"], "invalid admission timing")
    if case.slots > 1 and case.arrival != "serial":
        require(max(r["admit"] for r in row["rows"]) < min(r["end"] for r in row["rows"]),
                "missing concurrent admissions")
    return end


def restore(case, profile, header, formats):
    """Validate a single append-only sequence, never stitch independent files."""
    saved = []
    previous = None
    with case.resume.open(encoding="utf-8") as src:
        old = json.loads(next(src, ""))
        require(all(old[k] == v for k, v in header.items()), "changed campaign inputs or host")
        chain = digest(old)
        for line in src:
            row = json.loads(line)
            if row == {"status": "incomplete", "reason": "day_boundary"}:
                require(not src.read(1), "records after day boundary")
                break
            require("kv" in row, "cannot resume a completed report")
            checksum = row.pop("checksum")
            chain = digest([chain, row])
            require(checksum == chain, "changed campaign evidence")
            index, pos = divmod(len(saved), len(formats))
            kv = round_order(formats, index)[pos]
            day = saved[-1]["day"] if pos else row["day"]
            previous = validate_arm(case, profile, row, kv, index, day, previous)
            if case.split == "auto" and saved:
                require(row["placement"] == saved[0]["placement"], "changed automatic placement")
            saved.append(row)
    require(previous is None or previous <= utc(), "future campaign record")
    complete, partial = divmod(len(saved), len(formats))
    header.update(campaign=old["campaign"], history=[*old["history"], dict(
        source=case.resume.name, previous=chain, copied_rounds=complete, restarted_arms=partial)])
    return saved[:complete * len(formats)]


def main():
    case = parse_args()
    profile = json.loads(case.profile.read_text(encoding="utf-8-sig"))
    if case.prefill is None:
        case.prefill = int(profile["args"][profile["args"].index("--prefill") + 1])
    ids = json.loads(case.corpus.read_text(encoding="utf-8")) if case.corpus else list(range(2000, 2512))
    require(isinstance(ids, list) and ids and all(type(x) is int and x >= 0 for x in ids),
            "expected a JSON array of public token IDs")
    corpus = list(map(str, ids))
    exact = load_prompt_set(case) if case.prompt_set else None
    formats = formats_for(case)
    records = {kv: [] for kv in formats}
    header = campaign(case, profile)
    saved = []
    if case.resume:
        try:
            saved = restore(case, profile, header, formats)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            raise Invalid("malformed or incompatible resume file") from error
    else:
        header.update(campaign=uuid.uuid4().hex, history=[])
    budget = case.round_seconds
    with case.output.open("x", encoding="utf-8") as out:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)

        emit(header)
        chain = digest(header)

        def append(record):
            nonlocal chain
            chain = digest([chain, record])
            emit(dict(record, checksum=chain))
            records[record["kv"]].append(record)

        previous = None
        for record in saved:
            append(record)
            if record["kv"] == round_order(formats, record["round"])[0]:
                first = datetime.fromisoformat(record["started"])
            if record["kv"] == round_order(formats, record["round"])[-1]:
                previous = datetime.fromisoformat(record["ended"])
                duration = previous - first
                budget = max(budget, math.ceil(duration.total_seconds() * 1.2))
        for index in range(len(saved) // len(formats), case.rounds):
            if exact:
                timed, prime = exact
            else:
                timed = prompts(case, corpus, index)
                prime = prompts(case, corpus, index, True) if case.mode != "cold" else None
            start = utc()
            if not can_start(start, budget):
                emit(dict(status="incomplete", reason="day_boundary"))
                print("Insufficient UTC day budget. Resume from this file after midnight UTC.")
                return 2
            for kv in round_order(formats, index):
                record = dict(kv=kv, round=index, status="error",
                              started=utc().isoformat(), day=start.date().isoformat())
                try:
                    require(identity(case, profile) == header["environment"], "changed campaign environment")
                    run(case, profile, record, timed, prime)
                    record["ended"] = utc().isoformat()
                    previous = validate_arm(case, profile, record, kv, index, record["day"], previous)
                except Invalid as error:
                    record["error"] = str(error)
                except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
                    # Never write raw engine output, environment or private paths.
                    record["error"] = type(error).__name__
                if "error" in record:
                    record.update(status="error", ended=utc().isoformat())
                append(record)
                print(index, kv, record.get("error", record["status"]), flush=True)
                if "error" in record:
                    emit(dict(status="incomplete"))
                    return 1
            budget = max(budget, math.ceil((utc() - start).total_seconds() * 1.2))
        try:
            report = qualify(case, records)
        except Invalid as error:
            report = dict(status="incomplete", error=str(error))
        emit(report)
        print(report["status"])
        return 0 if report["status"] in ("pass", "smoke") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Invalid as error:
        raise SystemExit(str(error)) from None
