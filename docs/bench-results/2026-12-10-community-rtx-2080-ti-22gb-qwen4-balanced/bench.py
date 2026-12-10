#!/usr/bin/env python3
"""Controlled 4-arm A/B benchmark for RTX 2080 Ti 22 GB (sm_75) on Qwen4-35B-A3B-Balanced.

Compares:
  1. stock_c256: stock path (auto chunk 256, --vram-reserve 1150) + checkpoint exactness
  2. bw_fast_c512_r1950: STRATA_BW_Q4=1, --chunk 512, --vram-reserve 1950 + checkpoint exactness
  3. bw_fast_c1024_r2100: STRATA_BW_Q4=1, --chunk 1024, --vram-reserve 2100
  4. bw_fast_c1024_r2100_lk6c4: STRATA_BW_Q4=1, --chunk 1024, --vram-reserve 2100,
     --lookup 6 --lookup-max-t 6 --lookup-cons 4

All paths and credentials are provided via CLI flags or environment variables.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    t, p, m = [x.strip() for x in out.split(",")]
    return int(t), float(p), int(m)


def wait_vram_clear(timeout_s=15):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        _, _, mem = gpu_stats()
        if mem < 1000:
            return
        time.sleep(0.5)


def wait_cool(target_temp=58, max_wait=35):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait:
        t, _, _ = gpu_stats()
        if t <= target_temp:
            return t
        time.sleep(2)
    return gpu_stats()[0]


def make_prompt(n_blocks, tag):
    lines = [f"Research session {tag}. Evaluate the following factor catalog and summarize patterns."]
    for i in range(n_blocks):
        lines.append(
            f"eval-{i:06d}: expression=RANK(SUB(RANK(TS_MEAN($pead_surprise_60d, 20)), "
            f"MUL(0.35, RANK(CS_RESID($turnover_rate, $log_circ_mv))))) "
            f"train_cvar_ic_delta={0.001 + (i % 17) * 0.0001:.4f} "
            f"max_abs_pool_corr={0.12 + (i % 11) * 0.015:.3f} status={'qualified' if i % 7 == 0 else 'near_miss'}."
        )
    return "\n".join(lines)


QUANT_JSON_MSGS = [
    {
        "role": "system",
        "content": (
            "You are a quantitative factor researcher. Output ONLY one JSON object "
            '{"tool_call":{"name":"evaluate_candidates","arguments":{"candidates":[...]}}} '
            "with 10 PaperDSL candidates mutating the provided base expressions. "
            "Each candidate must have keys expression and hypothesis."
        ),
    },
    {
        "role": "user",
        "content": (
            "Base expressions to mutate:\n"
            "1. RANK(SUB(RANK($pead_surprise_60d),MUL(0.3,RANK($ep_ttm))))\n"
            "2. RANK(MUL(RANK(CS_RESID(NEG(TS_STD($turnover_rate,60)),RANK($log_circ_mv))),RANK($roe_ttm)))\n"
            "3. RANK(SUB(RANK(TS_MEAN($net_profit_yoy,20)),MUL(0.4,RANK(TS_STD($return,20)))))\n"
            "Generate 10 legal binary-arity PaperDSL candidate mutations now."
        ),
    },
]


def call_chat(port, api_key, model_name, messages, max_tokens=256, temperature=0.0, effort="low", timeout=240):
    payload = {
        "model": model_name,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": effort,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.load(r)
    wall = time.monotonic() - t0
    u = res.get("usage", {})
    t = res.get("timings", {})
    msg = (res.get("choices") or [{}])[0].get("message", {})
    return {
        "wall": wall,
        "in": u.get("prompt_tokens", 0),
        "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "out": u.get("completion_tokens", 0),
        "pp_tps": t.get("prompt_per_second", 0.0),
        "tg_tps": t.get("predicted_per_second", 0.0),
        "draft_n": t.get("draft_n", 0),
        "draft_acc": t.get("draft_n_accepted", 0),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
    }


def wait_ready(proc, port, api_key, log_path, timeout=180):
    t0 = time.monotonic()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            print("SERVER EXITED EARLY! Log tail:", flush=True)
            print(Path(log_path).read_text(errors="replace")[-2500:], flush=True)
            return False
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=2) as r:
                d = json.load(r)
                if d.get("data"):
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def strip_flag(args, flag, has_value=True):
    out = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if has_value else 1
            continue
        out.append(args[i])
        i += 1
    return out


def run_arm(args_ns, base_cfg, api_key, tmp_dir, name, reserve, chunk, extra_args, extra_env, run_ckpt_test=False):
    wait_vram_clear()
    t_cool = wait_cool(58, 35)
    print(f"\n==================== ARM: {name} (start_temp={t_cool}C) ====================", flush=True)
    cfg = json.loads(json.dumps(base_cfg))
    if args_ns.exe:
        cfg["exe"] = args_ns.exe
    cmd_args = list(cfg["args"])
    for flag in ("--vram-reserve", "--chunk", "--lookup", "--lookup-max-t", "--lookup-cons"):
        cmd_args = strip_flag(cmd_args, flag, has_value=True)
    cmd_args.extend(["--vram-reserve", str(reserve)])
    if chunk is not None:
        cmd_args.extend(["--chunk", str(chunk)])
    cmd_args.extend(extra_args)
    cfg["args"] = cmd_args
    cfg["env"] = dict(cfg.get("env") or {})
    cfg["env"].pop("STRATA_BW_Q4", None)
    cfg["env"].pop("STRATA_NV_Q4", None)
    cfg["env"].update(extra_env)

    log_path = str(Path(tmp_dir) / f"bench_{name}.log")
    out_path = str(Path(tmp_dir) / f"bench_{name}.out")
    cfg_path = str(Path(tmp_dir) / f"bench_{name}.json")
    cfg["log"] = log_path
    Path(cfg_path).write_text(json.dumps(cfg, indent=2))

    out_f = open(out_path, "wb")
    proc = subprocess.Popen(
        [
            args_ns.python,
            args_ns.server_py,
            "--engine",
            "strata",
            "--config",
            cfg_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(args_ns.port),
        ],
        cwd=cfg.get("cwd") or str(Path(args_ns.server_py).resolve().parents[2]),
        stdout=out_f,
        stderr=subprocess.STDOUT,
    )
    results = {"name": name, "ok": False, "start_temp_c": t_cool}
    model_name = cfg["model_name"]
    try:
        t0 = time.monotonic()
        if not wait_ready(proc, args_ns.port, api_key, log_path):
            print(f"[{name}] FAILED TO START", flush=True)
            return results
        ready_s = time.monotonic() - t0
        gt, gp, gm = gpu_stats()
        print(f"[{name}] READY in {ready_s:.1f}s | gpu: {gt}C {gp:.1f}W {gm}MiB", flush=True)

        w = call_chat(args_ns.port, api_key, model_name, [{"role": "user", "content": "Reply OK."}], max_tokens=16, temperature=0.0, effort="off")
        print(f"  [warmup] in={w['in']} out={w['out']} tg={w['tg_tps']:.1f} tok/s", flush=True)

        r4 = call_chat(
            args_ns.port,
            api_key,
            model_name,
            [{"role": "user", "content": make_prompt(105, "bench_4k") + "\nSummarize the top 5 qualified factors."}],
            max_tokens=200,
            temperature=0.0,
            effort="low",
        )
        rj = call_chat(args_ns.port, api_key, model_name, QUANT_JSON_MSGS, max_tokens=700, temperature=0.0, effort="low")
        r16 = call_chat(
            args_ns.port,
            api_key,
            model_name,
            [{"role": "user", "content": make_prompt(380, "bench_16k") + "\nSummarize the top 5 qualified factors."}],
            max_tokens=160,
            temperature=0.0,
            effort="low",
        )
        gt_end, gp_end, gm_end = gpu_stats()
        results.update(
            {
                "ok": True,
                "ready_s": round(ready_s, 1),
                "fresh_4k": {k: r4[k] for k in ("in", "out", "wall", "pp_tps", "tg_tps", "draft_acc", "draft_n")},
                "quant_json_dsl": {k: rj[k] for k in ("in", "out", "wall", "pp_tps", "tg_tps", "draft_acc", "draft_n")},
                "fresh_16k": {k: r16[k] for k in ("in", "out", "wall", "pp_tps", "tg_tps", "draft_acc", "draft_n")},
                "end_gpu": {"temp_c": gt_end, "power_w": gp_end, "vram_mib": gm_end},
            }
        )

        if run_ckpt_test:
            p_4k = make_prompt(60, "ckpt_v2")
            t1_msgs = [
                {"role": "system", "content": "Be very concise. Answer in one short sentence."},
                {"role": "user", "content": p_4k + "\nName the first qualified eval ID only."},
            ]
            r1 = call_chat(args_ns.port, api_key, model_name, t1_msgs, max_tokens=1024, temperature=0.0, effort="low")
            assert r1["content"], "Turn 1 content was empty"
            t2_msgs = t1_msgs + [
                {"role": "assistant", "content": r1["content"]},
                {"role": "user", "content": "Now name the second qualified eval ID only."},
            ]
            r2_ckpt = call_chat(args_ns.port, api_key, model_name, t2_msgs, max_tokens=512, temperature=0.0, effort="low")
            call_chat(args_ns.port, api_key, model_name, [{"role": "user", "content": "Flush: 2+2=?"}], max_tokens=16, temperature=0.0, effort="off")
            r2_cold = call_chat(args_ns.port, api_key, model_name, t2_msgs, max_tokens=512, temperature=0.0, effort="low")
            exact_match = (r2_ckpt["content"] == r2_cold["content"]) and (r2_ckpt["reasoning"] == r2_cold["reasoning"])
            results["checkpoint_test"] = {
                "turn1_in": r1["in"],
                "turn1_out": r1["out"],
                "turn2_in": r2_ckpt["in"],
                "turn2_cached": r2_ckpt["cached"],
                "turn2_wall_s": r2_ckpt["wall"],
                "turn2_cold_wall_s": r2_cold["wall"],
                "exact_match": exact_match,
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        out_f.close()
        wait_vram_clear()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to base strata-*.json config")
    ap.add_argument("--exe", default="", help="Optional override path to strata-q4-lite binary")
    ap.add_argument("--server-py", required=True, help="Path to terminal/serve/server.py")
    ap.add_argument("--python", default=sys.executable, help="Python executable for server.py")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--enable-ckpt-env", action="store_true", help="Set STRATA_Q4_PROMPT_CKPT=1 for checkpoint arms")
    ap.add_argument("--out", default="", help="Optional path to write JSON summary")
    args = ap.parse_args()

    base_cfg = json.loads(Path(args.config).read_text())
    api_key = os.environ.get("STRATA_API_KEY") or base_cfg.get("api_key", "")
    ckpt_env = {"STRATA_Q4_PROMPT_CKPT": "1"} if args.enable_ckpt_env else {}

    with tempfile.TemporaryDirectory(prefix="strata-rtx2080ti-bench-") as tmp_dir:
        all_res = [
            run_arm(args, base_cfg, api_key, tmp_dir, "stock_c256", 1150, None, [], dict(ckpt_env), run_ckpt_test=True),
            run_arm(args, base_cfg, api_key, tmp_dir, "bw_fast_c512_r1950", 1950, 512, [], {"STRATA_BW_Q4": "1", **ckpt_env}, run_ckpt_test=True),
            run_arm(args, base_cfg, api_key, tmp_dir, "bw_fast_c1024_r2100", 2100, 1024, [], {"STRATA_BW_Q4": "1"}, run_ckpt_test=False),
            run_arm(
                args,
                base_cfg,
                api_key,
                tmp_dir,
                "bw_fast_c1024_r2100_lk6c4",
                2100,
                1024,
                ["--lookup", "6", "--lookup-max-t", "6", "--lookup-cons", "4"],
                {"STRATA_BW_Q4": "1"},
                run_ckpt_test=False,
            ),
        ]
    out_text = json.dumps(all_res, indent=2)
    print(out_text)
    if args.out:
        Path(args.out).write_text(out_text + "\n")


if __name__ == "__main__":
    main()
