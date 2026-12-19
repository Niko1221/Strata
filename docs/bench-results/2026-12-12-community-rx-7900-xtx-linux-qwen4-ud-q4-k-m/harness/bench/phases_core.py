"""Phases P00-P08 and P11: inventory, starts, the official protocol, context / output / needle sweeps,
thinking and quality, functional API checks, the agent-session simulation, determinism."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import pathlib
import re
import shlex
import time

from . import common, data, engine as em, prompts
from .common import scaled, sh
from .ctx import Ctx

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def _tok_targets(ctx: Ctx, lengths: list) -> list:
    cap = ctx.max_ctx - 1500
    out = sorted({min(cap, max(256, int(L * common.SCALE))) for L in lengths})
    return out


# ------------------------------------------------------------------------------------------------ P00 inventory
def p00_inventory(ctx: Ctx):
    run = ctx.run
    cmds = {
        "uname": "uname -a", "os": "cat /etc/os-release | head -5", "cpu": "lscpu | head -25", "mem": "free -b",
        "cmdline": "cat /proc/cmdline", "swappiness": "cat /proc/sys/vm/swappiness",
        "thp": "cat /sys/kernel/mm/transparent_hugepage/enabled", "memlock": "ulimit -l",
        "governor": "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
        "rocm_pkgs": "dpkg-query -W -f='${Package} ${Version}\\n' 'rocm*' 'libhip*' 'librocblas*' 'hipcc' 'libdrm-amdgpu*' 'mesa-vulkan*' 2>/dev/null",
        "hipblaslt_so": "ls -l /usr/lib/x86_64-linux-gnu/libhipblaslt.so* 2>/dev/null",
        "strata_commit": f"git -C {common.STRATA_SRC} log -1 --format='%H %cd %s' --date=iso",
        "strata_status": f"git -C {common.STRATA_SRC} status --short | head -20",
        "strata_version_file": "cat /opt/strata/VERSION",
        "strata_bins_sha256": "sha256sum /opt/strata/bin/* 2>/dev/null",
        "strata_hip_tables": f"ls {common.STRATA_SRC}/terminal/tools/hip/ {common.STRATA_SRC}/tools/hip/ 2>/dev/null",
        "model_files": "ls -lL /srv/models/qwen4-35b-a3b-* /srv/models/strata/qwen4-35b-a3b/ 2>/dev/null",
        "model_pack": "du -sh /srv/models/strata/qwen4-35b-a3b/* 2>/dev/null",
        "nvme": "cat /sys/block/nvme0n1/device/model; cat /sys/block/nvme0n1/queue/scheduler; df -h /srv/models",
        "llama_swap": f"{common.LLAMA_SWAP_BIN} -version 2>&1 | head -3",
        "gpu_mode": f"cat {common.GPU_MODE_FILE}",
        "python": f"{common.STRATA_PY} --version; python3 --version",
        "dmesg_amdgpu_recent": "(sudo -n /usr/bin/journalctl -k -b --no-pager 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null) | grep -iE 'amdgpu' | tail -40",
        "uptime": "uptime",
    }
    out = {k: (lambda r: (r.stdout + r.stderr).strip()[-8000:])(sh(v, timeout=120)) for k, v in cmds.items()}
    out["gpu_static"] = run.sampler.gpu.static_info() if run.sampler else {}
    out["prod_config"] = ctx.base
    try:
        out["prod_config_raw"] = common.PROD_CONFIG.read_text()
    except OSError:
        pass
    # Model provenance: sha256 of the GGUF shards (about a minute at NVMe speed).
    shards = sorted(glob.glob("/srv/models/qwen4-35b-a3b-UD-Q4_K_M-*.gguf"))
    if shards and not common.MOCK:
        r = sh("sha256sum " + " ".join(shards), timeout=900)
        out["model_sha256"] = r.stdout.strip()
    run.record("inventory", **out)
    (run.dir / "inventory.json").write_text(json.dumps(out, indent=1, default=str))
    run.log("inventory written")


# ------------------------------------------------------------------------------------------------ P01 starts
def p01_starts(ctx: Ctx):
    run = ctx.run
    can_drop = common.sudo_ok("/usr/local/sbin/bench-drop-caches")
    run.record("note", msg=f"drop caches allowed: {can_drop}")
    for kind, n in (("cold", 3), ("warm", 3)):
        for i in range(scaled(n)):
            run.test = f"{kind}_start_{i}"
            if kind == "cold" and can_drop and not common.MOCK:
                sh("sync; sudo -n /usr/local/sbin/bench-drop-caches", timeout=120)
                time.sleep(2)
            io0 = (run.sampler.snapshot().get("nvme_read_gb") if run.sampler else None)
            e = ctx.engine(f"base_{kind}{i}")
            info = e.start()
            io1 = (run.sampler.snapshot().get("nvme_read_gb") if run.sampler else None)
            r = ctx.measure(e, f"{kind}_first_request_{i}", [{"role": "user", "content": "Reply with OK."}],
                            max_tokens=300, accept=["ok"], accept_where="any")
            r2 = ctx.measure(e, f"{kind}_second_request_{i}", [{"role": "user", "content": "Reply with OK."}],
                             max_tokens=300)
            stop = e.stop()
            run.record("start_cycle", cycle=kind, i=i, load_s=info["load_s"], stop=stop,
                       nvme_read_gb_during_load=(io1 - io0) if (io0 is not None and io1 is not None) else None,
                       first_req_wall=r.get("wall_s"), second_req_wall=r2.get("wall_s"))


# ------------------------------------------------------------------------------------------------ P02 official
# Provenance the runner cannot read (docs/BENCHMARK_PROTOCOL.md "Run it"); facts checked on <host> on 2026-12-12:
# /srv/models/qwen4-35b-a3b-UD-Q4_K_M-*.gguf -> models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/<this commit>/UD-Q4_K_M/...;
# /opt/strata/bin/strata is byte-identical to ~/src/Strata/build-q4lite-hip/strata (options from its CMakeCache.txt).
OFFICIAL_MODEL_REVISION = os.environ.get("BENCH_MODEL_REVISION", "3260a77d6f04ad2a5b227b1915b6a1d148140fad")
OFFICIAL_CUSTOM_PACK = os.environ.get("BENCH_CUSTOM_PACK", (
    "unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M prepared per docs/QWEN4_35B.md: qwen4_split_gguf.py shard 1 -> trunk40 GGUF "
    "(byte-exact slices), iq_pack.py --compat-bf16 -> pack-trunk40, PLE table read from shard 2 (--ple-gguf), "
    "MTP drafter mtp-rt-blk40 from the file's own blk.40, uniform expert profile (make_profile.py --no-base)"))
OFFICIAL_BUILD_OPTIONS = os.environ.get("BENCH_BUILD_OPTIONS", (
    "CMAKE_BUILD_TYPE=Release,STRATA_ENABLE_HIP=ON,CMAKE_HIP_ARCHITECTURES=gfx1100,STRATA_GEOMETRY=q4_lite,"
    "STRATA_NATIVE_EXPERTS=ON,STRATA_AMD_COMMUNITY_TUNING=ON,STRATA_OWN_CPU_QUANT=ON,STRATA_Q4S=ON,"
    "STRATA_Q6K_EXPERTS=ON,STRATA_BUILD_INKLING=ON,STRATA_BUILD_INKLING2=ON"))
OFFICIAL_BACKGROUND = os.environ.get("BENCH_BACKGROUND", (
    "benchmark harness telemetry sampler reading sysfs/procfs every 0.5 s (no GPU compute); "
    "desktop session idle on the CPU's iGPU (the RX 7900 XTX drives no display)"))


def _hipblaslt_table() -> tuple[str | None, str]:
    ver = None
    # The Ubuntu package names its library libhipblaslt.so.1.1 (no patch level), so read the installed header first:
    # it carries the same MAJOR.MINOR.PATCH the engine compares against the table's header line (100100 = 1.1.0).
    hdr = sh("cat /usr/include/hipblaslt/hipblaslt-version.h 2>/dev/null").stdout
    parts = [re.search(rf"#define\s+HIPBLASLT_VERSION_{k}\s+(\d+)", hdr) for k in ("MAJOR", "MINOR", "PATCH")]
    if all(parts):
        ver = str(int(parts[0].group(1)) * 100000 + int(parts[1].group(1)) * 100 + int(parts[2].group(1)))
    so = sh("ls /usr/lib/x86_64-linux-gnu/libhipblaslt.so.* 2>/dev/null").stdout.split()
    for s in so if ver is None else []:
        m = re.search(r"libhipblaslt\.so\.(\d+)\.(\d+)\.(\d+)", s)
        if m:
            ver = str(int(m.group(1)) * 100000 + int(m.group(2)) * 100 + int(m.group(3)))   # 1.4.1 -> 100401
    cands = glob.glob(f"{common.STRATA_SRC}/terminal/tools/hip/gfx1100-hipblaslt-*.txt") + \
        glob.glob(f"{common.STRATA_SRC}/tools/hip/gfx1100-hipblaslt-*.txt")
    match = [c for c in cands if ver and c.endswith(f"-{ver}.txt")]
    return (match[0] if match else None), f"installed hipBLASLt so-version code {ver}; tables {cands}"


def p02_official(ctx: Ctx):
    """The project's standard benchmark (docs/BENCHMARK_PROTOCOL.md): a freshly loaded engine per arm."""
    run = ctx.run
    table, why = _hipblaslt_table()
    run.record("note", msg=f"hipBLASLt table: {table} ({why})")
    arms = [("table_off", {"STRATA_HIPBLASLT_TABLE": "off"})]
    if table:
        arms.append(("table_on", {"STRATA_HIPBLASLT_TUNING": table}))
    else:
        cands = glob.glob(f"{common.STRATA_SRC}/terminal/tools/hip/gfx1100-hipblaslt-*.txt") + \
            glob.glob(f"{common.STRATA_SRC}/tools/hip/gfx1100-hipblaslt-*.txt")
        for c in cands:   # no exact version match: still try each table; the engine log says whether it was taken
            arms.append((f"table_try_{os.path.basename(c)[:-4]}", {"STRATA_HIPBLASLT_TUNING": c}))
    notes = os.environ.get("BENCH_TRACK_NOTES", "AMD RX 7900 XTX 24 GB (gfx1100, -167 mV / 300 W), Ryzen 9 9950X, 32 GB DDR5-6000, "
                           "Ubuntu 26.04 HIP source build on distro ROCm 7.1, Qwen4-35B-A3B UD-Q4_K_M, --kv int8, MTP blk40 --spec 3")
    mode = os.environ.get("BENCH_OFFICIAL_MODE", "profile")
    for arm, env in arms:
        run.test = f"official_{arm}"
        out_dir = run.dir / "official" / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        if mode == "profile" and not common.MOCK:
            _official_profile_arm(ctx, arm, env, notes, out_dir)
            continue
        e = ctx.engine(f"official_{arm}", em.variant(ctx.base, env=env))
        e.start()
        if common.MOCK:
            cmd = f"echo mock official run > /dev/null"
        else:
            # docs/BENCHMARK_PROTOCOL.md: freshly loaded engine (one per arm, nothing sent to it before), loopback,
            # suite standard-v1, track custom (source build + hand-tuned config), declared provenance the runner cannot
            # read. No --out: run from an empty folder so the runner names it <UTC-date>-standard-<gpu>-<run id> itself
            # (under ./bench-results). The engine log and effective config come from the harness (logs/, configs/),
            # because in --url mode the runner cannot see them.
            extra = os.environ.get("BENCH_OFFICIAL_EXTRA", "")
            argv = ["--suite", "standard-v1", "--url", f"http://127.0.0.1:{e.port}", "--track", "custom",
                    "--track-notes", f"{notes}; arm {arm}: " + (" ".join(f"{k}={os.path.basename(v)}" for k, v in env.items())),
                    "--model-revision", OFFICIAL_MODEL_REVISION, "--quantization", "UD-Q4_K_M",
                    "--custom-pack", OFFICIAL_CUSTOM_PACK, "--build-options", OFFICIAL_BUILD_OPTIONS,
                    "--background", OFFICIAL_BACKGROUND, "--optional-concurrency"]
            # cwd = the engine's own cwd: in --url mode the runner hashes the server's model_path, which is relative to
            # it (qwen4-35b-a3b-trunk40.gguf); from anywhere else the run is "nonconforming: no model file could be
            # hashed". --out is absolute (nothing is written to the model folder); the submission step renames the
            # folder to the protocol's <UTC-date>-standard-<gpu>-<run id> from results.json.
            import datetime as _dt
            res_dir = out_dir / f"{_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d}-standard-rx-7900-xtx-{arm}"
            argv += ["--out", str(res_dir)]
            cmd = (f"cd {shlex.quote(str(ctx.base.get('cwd') or out_dir))} && {common.STRATA_SRC_PY} "
                   f"{common.STRATA_SRC}/terminal/strata.py bench run " + " ".join(shlex.quote(a) for a in argv) + f" {extra}")
        t0 = time.time()
        r = sh(cmd, timeout=3600)
        run.record("official_run", arm=arm, cmd=cmd, rc=r.returncode, wall_s=round(time.time() - t0, 1),
                   stdout_tail=r.stdout[-12000:], stderr_tail=r.stderr[-6000:],
                   files=[str(p.relative_to(run.dir)) for p in out_dir.rglob("*")] if out_dir.exists() else [],
                   engine_log=em.parse_log(e.new_log()), telemetry=run.sampler.window(t0, time.time()) if run.sampler else {})
        run.log(f"official {arm}: rc={r.returncode} in {time.time() - t0:.0f}s")
        e.stop()


def _official_profile_arm(ctx: Ctx, arm: str, env: dict, notes: str, out_dir) -> None:
    """docs/BENCHMARK_PROTOCOL.md, the runner's own path: `strata bench run --profile CONFIG.json` starts a freshly loaded
    engine from the run config, reads the effective engine arguments and STRATA_* env into results.json `configuration`
    (kv_cache, expert_cache, prefill, mtp, experimental_options - all null in --url mode), and stops the engine it started.
    The run config is the production config plus this arm's env, host 127.0.0.1, the harness port and an engine log."""
    import datetime as _dt
    run = ctx.run
    for line in em.kill_strays():
        run.log(f"official {arm}: killed a stray engine before the run: {line}")
    v0 = em.wait_vram_released(timeout=120)
    if v0 is not None and v0 > 1.5:
        run.record("official_run", arm=arm, mode="profile", rc=None, skipped=f"VRAM still {v0:.1f} GB in use before the arm")
        return
    stamp = time.strftime("%Y%m%d-%H%M%S")
    cfg = em.variant(ctx.base, env=env)
    cfg.update(host="127.0.0.1", port=common.ENGINE_PORT, log=str(run.dir / "logs" / f"official_{arm}.{stamp}.engine.log"))
    cfg_path = run.dir / "configs" / f"official_{arm}.{stamp}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=1))
    argv = ["--suite", "standard-v1", "--profile", str(cfg_path), "--track", "custom",
            "--track-notes", f"{notes}; arm {arm}: " + (" ".join(f"{k}={os.path.basename(v)}" for k, v in env.items())),
            "--model-revision", OFFICIAL_MODEL_REVISION, "--tokenizer-revision", OFFICIAL_MODEL_REVISION,
            "--quantization", "UD-Q4_K_M", "--custom-pack", OFFICIAL_CUSTOM_PACK, "--build-options", OFFICIAL_BUILD_OPTIONS,
            "--background", OFFICIAL_BACKGROUND, "--optional-concurrency", "--load-timeout", "900"]
    res_dir = out_dir / f"{_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d}-standard-rx-7900-xtx-{arm}-profile"
    if res_dir.exists():
        res_dir = res_dir.with_name(res_dir.name + f"-{stamp}")
    argv += ["--out", str(res_dir)]
    extra = os.environ.get("BENCH_OFFICIAL_EXTRA", "")
    cmd = (f"cd {shlex.quote(str(ctx.base.get('cwd') or out_dir))} && {common.STRATA_SRC_PY} "
           f"{common.STRATA_SRC}/terminal/strata.py bench run " + " ".join(shlex.quote(a) for a in argv) + f" {extra}")
    run.log(f"official {arm}: runner starts its own engine from {cfg_path.name}")
    t0 = time.time()
    r = sh(cmd, timeout=3600)
    wall = round(time.time() - t0, 1)
    left = em.kill_strays()            # the runner stops the engine it started; anything still there is a finding
    v1 = em.wait_vram_released(timeout=120)
    log_txt = ""
    try:
        log_txt = pathlib.Path(cfg["log"]).read_text(errors="replace")
    except OSError:
        pass
    run.record("official_run", arm=arm, mode="profile", cmd=cmd, rc=r.returncode, wall_s=wall, config_path=str(cfg_path),
               stdout_tail=r.stdout[-12000:], stderr_tail=r.stderr[-6000:], engines_left_running=left,
               vram_after_gb=v1, files=[str(p.relative_to(run.dir)) for p in out_dir.rglob("*")],
               engine_log=em.parse_log(log_txt), telemetry=run.sampler.window(t0, time.time()) if run.sampler else {})
    run.log(f"official {arm} (profile): rc={r.returncode} in {wall:.0f}s; engines left: {len(left)}; VRAM after {v1}")


# ------------------------------------------------------------------------------------------------ P03 context sweep
CTX_LENGTHS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 163840, 196608, 229376, 258048]


def calibrate(ctx: Ctx, e) -> None:
    for t in (4000, 32000):
        t = max(300, int(t * common.SCALE))
        msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, t, ctx.salt("cal"))
        ctx.measure(e, f"calibrate_{t}", msgs, meta, max_tokens=1)
    ctx.run.record("sizer", **ctx.sizer.as_dict())


def p03_context_sweep(ctx: Ctx):
    run = ctx.run
    with ctx.engine("base_ctxsweep") as e:
        calibrate(ctx, e)
        for L in _tok_targets(ctx, CTX_LENGTHS):
            for rep in range(scaled(3)):
                if not ctx.long_ok(e, L, f"ctx_{L}_r{rep}"):
                    continue
                msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt(f"ctx{L}"))
                stream = rep == 2
                r = ctx.measure(e, f"ctx_{L}_r{rep}", msgs, meta, max_tokens=128, stream=stream,
                                extra=NO_THINK)
                ctx.after_long(L, f"ctx_{L}_r{rep}")
                if rep == 0 and r.get("ok") and ctx.ram_ok() and not getattr(ctx, "ram_blocked", None):   # never restart before a follow-up (it measures cache reuse)
                    follow = msgs + [{"role": "assistant", "content": r.get("content") or "OK"},
                                     {"role": "user", "content": "Add one more bullet point."}]
                    ctx.measure(e, f"ctx_{L}_followup", follow, dict(meta, followup=True), max_tokens=96, extra=NO_THINK,
                                note="same conversation + one turn: measures conversation-cache reuse (cache_n)")


# ------------------------------------------------------------------------------------------------ P04 output length
def p04_output_length(ctx: Ctx):
    with ctx.engine("base_outlen") as e:
        for L in _tok_targets(ctx, [300, 32768, 131072]):
            for mt in [16, 128, 512, 2048, 8192]:
                mt_s = max(8, int(mt * max(common.SCALE, 0.05)))
                if L <= 400:
                    msgs = [{"role": "user", "content": prompts.LONG_OUTPUT_PROMPT}]
                    meta = {"target_tokens": L, "chars": len(prompts.LONG_OUTPUT_PROMPT)}
                else:
                    msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("out"),
                                                     question=prompts.LONG_OUTPUT_PROMPT)
                if not ctx.long_ok(e, L, f"out_{L}_{mt}"):
                    continue
                ctx.measure(e, f"out_{L}_{mt}", msgs, meta, max_tokens=mt_s, stream=True, extra=NO_THINK)
                ctx.after_long(L, f"out_{L}_{mt}")


# ------------------------------------------------------------------------------------------------ P05 needles
def p05_needles(ctx: Ctx):
    run = ctx.run
    with ctx.engine("base_needles") as e:
        for L in _tok_targets(ctx, [8192, 32768, 65536, 131072, 196608, 250000]):
            for frac in [0.02, 0.25, 0.5, 0.75, 0.98]:
                k = ctx.rnd.randint(10, 99)
                sentence, code = prompts.needle(k, ctx.rnd)
                msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("needle"), needles=[(frac, sentence)],
                                                 question=f"What is the secret access code for vault {k}? Answer with the code only.")
                if not ctx.long_ok(e, L, f"needle_{L}_{int(frac * 100)}"):
                    continue
                ctx.measure(e, f"needle_{L}_{int(frac * 100)}", msgs, dict(meta, code=code, frac=frac),
                            accept=[code], accept_where="content", max_tokens=4096)
                ctx.after_long(L, f"needle_{L}_{int(frac * 100)}")
            # four needles at once
            ns = [prompts.needle(k, ctx.rnd) for k in (11, 22, 33, 44)]
            msgs, meta = prompts.long_prompt(ctx.corpus, ctx.sizer, L, ctx.salt("multi"),
                                             needles=list(zip([0.1, 0.4, 0.6, 0.9], [s for s, _ in ns])),
                                             question="List the secret access codes for vaults 11, 22, 33 and 44, one per line, nothing else.")
            if not ctx.long_ok(e, L, f"needle4_{L}"):
                continue
            r = ctx.measure(e, f"needle4_{L}", msgs, dict(meta, codes=[c for _, c in ns]), max_tokens=4096)
            ctx.after_long(L, f"needle4_{L}")
            found = sum(1 for _, c in ns if c.lower() in (r.get("content") or "").lower())
            run.record("needle_multi", length=L, found=found, of=4)


# ------------------------------------------------------------------------------------------------ P06 thinking / quality
def p06_thinking(ctx: Ctx):
    run = ctx.run
    with ctx.engine("base_thinking") as e:
        for mode, extra, mt in (("think", {}, 6000), ("nothink", NO_THINK, 600)):
            score = 0
            items = data.MATH[:scaled(len(data.MATH))]
            for i, (q, acc) in enumerate(items):
                r = ctx.measure(e, f"math_{mode}_{i}", [{"role": "user", "content": q}], max_tokens=mt, extra=extra,
                                accept=acc)
                score += int(bool(r.get("content")) and any(a.lower() in (r.get("content") or "").lower() for a in acc))
            run.record("math_score", mode=mode, score=score, of=len(items))
            for pid, p in prompts.SHORT_PROMPTS:
                ctx.measure(e, f"short_{mode}_{pid}", [{"role": "user", "content": p}], max_tokens=mt, extra=extra)
        # sampling settings (the defaults a chat app sends) vs greedy
        for temp in (0.0, 0.6, 1.0):
            ctx.measure(e, f"sampling_t{temp}", [{"role": "user", "content": prompts.SHORT_PROMPTS[0][1]}], max_tokens=800,
                        temperature=temp, extra=dict(NO_THINK, top_p=0.95))


# ------------------------------------------------------------------------------------------------ P07 functional
def p07_functional(ctx: Ctx):
    run = ctx.run
    with ctx.engine("base_functional") as e:
        c = e.client
        for path in ("/health", "/v1/models", "/metrics", "/v1/status"):
            st, body, wall = c.get(path)
            run.record("endpoint", path=path, status=st, wall_s=round(wall, 4),
                       body=(body if isinstance(body, dict) else str(body)[:6000]))
        # tools
        for tid, msg, tool, args in data.TOOL_CASES:
            for stream in (False, True):
                r = ctx.measure(e, f"tool_{tid}_{'s' if stream else 'n'}", [{"role": "user", "content": msg}],
                                max_tokens=2048, stream=stream, extra={"tools": data.TOOLS, "tool_choice": "auto"})
                calls = r.get("tool_calls") or []
                got = None
                ok = False
                if calls:
                    fn = (calls[0].get("function") or calls[0]) if isinstance(calls[0], dict) else {}
                    got = fn.get("name")
                    try:
                        a = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or fn.get("input") or {})
                    except ValueError:
                        a = {"_unparsable": fn.get("arguments")}
                    ok = got == tool and all(sub.lower() in json.dumps(a).lower() for sub in args.values())
                else:
                    ok = tool is None
                run.record("tool_check", case=tid, stream=stream, expected=tool, got=got, pass_=ok,
                           finish_reason=r.get("finish_reason"))
        # tool round trip: give a result back and expect it in the answer
        msgs = [{"role": "user", "content": "What's the weather in Bengaluru?"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Bengaluru\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 27.5, \"sky\": \"light rain\"}"}]
        ctx.measure(e, "tool_roundtrip", msgs, max_tokens=1500, extra={"tools": data.TOOLS}, accept=["27"])
        # json mode
        for i, (q, must) in enumerate(data.JSON_TASKS):
            r = ctx.measure(e, f"json_{i}", [{"role": "user", "content": q}], max_tokens=1500,
                            extra=dict(NO_THINK, response_format={"type": "json_object"}))
            try:
                obj = json.loads(re.sub(r"^```(json)?|```$", "", (r.get("content") or "").strip(), flags=re.M))
                ok = all(obj.get(k) == v for k, v in must.items())
            except (ValueError, AttributeError):
                obj, ok = None, False
            run.record("json_check", i=i, parsed=obj is not None, pass_=ok)
        # vision
        for iid, url, q, acc in data.images():
            for rep in range(2):
                ctx.measure(e, f"vision_{iid}_{rep}", [{"role": "user", "content": [
                    {"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": url}}]}],
                    max_tokens=1500, accept=acc, extra=NO_THINK)
        # system prompt adherence, stop sequences, multilingual
        ctx.measure(e, "system_french", [{"role": "system", "content": "Always answer in French."},
                                         {"role": "user", "content": "What is a GPU? One sentence."}], max_tokens=600,
                    extra=NO_THINK, accept=["le ", "la ", "une ", "un "])
        ctx.measure(e, "stop_seq", [{"role": "user", "content": "Count from 1 to 20 separated by commas."}], max_tokens=300,
                    extra=dict(NO_THINK, stop=["7"]), note="output must end before 7")
        for lang, q in (("hindi", "भारत की राजधानी क्या है? एक वाक्य में उत्तर दें।"),
                        ("kannada", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು? ಒಂದು ವಾಕ್ಯದಲ್ಲಿ ಉತ್ತರಿಸಿ."),
                        ("chinese", "中国的首都是哪里？用一句话回答。")):
            ctx.measure(e, f"lang_{lang}", [{"role": "user", "content": q}], max_tokens=600, extra=NO_THINK)
        # stream vs non-stream equality at temperature 0
        for pid, p in prompts.SHORT_PROMPTS[:3]:
            a = ctx.measure(e, f"eq_{pid}_n", [{"role": "user", "content": p}], max_tokens=300, extra=NO_THINK)
            b = ctx.measure(e, f"eq_{pid}_s", [{"role": "user", "content": p}], max_tokens=300, extra=NO_THINK, stream=True)
            run.record("stream_equality", prompt=pid, equal=(a.get("content") == b.get("content")))
        # Anthropic Messages API
        ctx.measure(e, "anthropic_basic", body={"model": "qwen4", "max_tokens": 800,
                    "messages": [{"role": "user", "content": "Reply with the word READY."}]}, path="/v1/messages",
                    accept=["ready"], accept_where="any")
        ctx.measure(e, "anthropic_tool", body={"model": "qwen4", "max_tokens": 1500, "tools": [
            {"name": "get_weather", "description": "weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "Weather in Pune?"}]}, path="/v1/messages")
        # DNS-rebinding guard of the loopback server (production relies on STRATA_ALLOWED_HOSTS)
        for host in ("host.docker.internal:8080", "evil.example:80", f"127.0.0.1:{e.port}"):
            r = e.client.chat([{"role": "user", "content": "Reply OK."}], max_tokens=200, headers={"Host": host})
            run.record("host_header", host=host, status=r.get("status"), api_error=str(r.get("api_error"))[:400])


# ------------------------------------------------------------------------------------------------ P08 agent session
def _agent_session(ctx: Ctx, e, label: str, side_requests: bool, turns: int):
    run = ctx.run
    sysmsg_body = ctx.corpus.slice(prompts.salt_offset(label, ctx.corpus.n), ctx.sizer.chars_for(6000))
    msgs = [{"role": "system", "content": "You are a coding agent working in a repository. Tools are listed below. "
                                          "Answer each step in one or two sentences.\n\nREPOSITORY GUIDE:\n" + sysmsg_body}]
    for t in range(turns):
        chunk_tokens = ctx.rnd.choice([1500, 3000, 4500, 6000])
        chunk = ctx.corpus.slice(ctx.rnd.randrange(ctx.corpus.n), ctx.sizer.chars_for(int(chunk_tokens * max(common.SCALE, 0.02))))
        msgs.append({"role": "user", "content": f"Tool output (read_file step {t}):\n{chunk}\n\nWhat does this code do? One sentence."})
        est = sum(len(m["content"]) for m in msgs) * ctx.sizer.a
        if est > ctx.max_ctx - 3000:
            run.log(f"{label}: context full at turn {t}")
            break
        avail = (run.sampler.snapshot() if run.sampler else {}).get("ram_avail_gb")
        if avail is not None and avail < ctx.RAM_SKIP_BELOW_GB:
            # one engine for the whole session (a restart would discard the cache reuse this measures)
            run.record("skipped", why="agent session ended: RAM below floor", label=label, turn=t, ram_avail_gb=avail)
            run.log(f"{label}: session ended at turn {t} - RAM available {avail:.1f} GB")
            break
        r = ctx.measure(e, f"{label}_turn{t:02d}", msgs, {"chars": sum(len(m['content']) for m in msgs), "turn": t},
                        max_tokens=256, stream=True, extra={"tools": data.TOOLS, **NO_THINK})
        msgs.append({"role": "assistant", "content": r.get("content") or "(no answer)"})
        if side_requests and t % 3 == 2:
            ctx.measure(e, f"{label}_side{t:02d}", [{"role": "user", "content": "Generate a 4-word title for a chat about GPU drivers."}],
                        max_tokens=64, extra=NO_THINK, note="title-style side request between agent turns")


def p08_agent_session(ctx: Ctx):
    turns = scaled(int(os.environ.get("BENCH_AGENT_TURNS", "30")), 3)
    with ctx.engine("agent_p1") as e:
        _agent_session(ctx, e, "agent_p1_plain", side_requests=False, turns=turns)
        _agent_session(ctx, e, "agent_p1_side", side_requests=True, turns=turns)
    cfg = em.variant(ctx.base, extra={"parallel": 2})
    try:
        with ctx.engine("agent_p2", cfg) as e:
            _agent_session(ctx, e, "agent_p2_side", side_requests=True, turns=turns)
    except Exception as ex:
        ctx.run.exception("agent parallel 2", ex)


# ------------------------------------------------------------------------------------------------ P11 determinism
def p11_determinism(ctx: Ctx):
    run = ctx.run
    hashes: dict = {}
    for start in range(scaled(3)):
        with ctx.engine(f"determinism_{start}") as e:
            for pid, p in prompts.SHORT_PROMPTS:
                for rep in range(scaled(3)):
                    r = ctx.measure(e, f"det_{pid}_s{start}_r{rep}", [{"role": "user", "content": p}], max_tokens=400,
                                    extra=NO_THINK)
                    h = hashlib.sha1((r.get("content") or "").encode()).hexdigest()[:16]
                    hashes.setdefault(pid, []).append({"start": start, "rep": rep, "hash": h})
    summary = {pid: {"distinct": len({x["hash"] for x in v}), "n": len(v)} for pid, v in hashes.items()}
    ctx.ref_hashes = {pid: v[0]["hash"] for pid, v in hashes.items()}
    run.record("determinism", summary=summary, hashes=hashes)
