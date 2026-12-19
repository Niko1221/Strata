#!/usr/bin/env python3
"""Controlled interleaved multi-arm evaluator: Base (zero-B LoRA) vs one or more GGUF LoRAs on Strata + OpenEnv + Harbor.

Reuses the exact Strata HTTP server, OpenEnv CaptureServer, Harbor Docker sandbox, and official
`harbor_reward` metric from `train_strata_harbor_rl.py`. Swaps adapters in-place via
`POST /lora-adapters` before each rollout and rotates arm order per task to cancel order bias.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from train_strata_harbor_rl import (
    TOOL_BUDGET,
    W_TOOL_EFFICIENCY,
    LoraAdapterState,
    StrataHttpRLClient,
    build_managed_config,
    discover_tasks,
    extract_episode_turns,
    harbor_reward,
    start_strata_server,
    stop_strata_server,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paired Multi-Arm Base vs LoRA Evaluation on Strata + Harbor")
    ap.add_argument("--dataset", required=True, help="Directory of prepared Harbor tasks")
    ap.add_argument("--adapter", default="", help="Single trained GGUF LoRA path (shorthand for --arm lora=<path>)")
    ap.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Named adapter arm in the form name=/path/to/adapter.gguf (repeatable; 'base' zero adapter is added automatically)",
    )
    ap.add_argument("--wait-for-pid", type=int, default=0, help="Optional PID to wait for before loading Strata")
    ap.add_argument("--base-only", action="store_true", help="Evaluate base (zero_adapter) only")
    ap.add_argument("--split-manifest", default="", help="Optional JSON mapping task_name -> split label")
    ap.add_argument("--harness", default="codex")
    ap.add_argument("--sandbox", default="docker")
    ap.add_argument("--reps", type=int, default=1, help="Paired repetitions per task")
    ap.add_argument("--w-eff", type=float, default=W_TOOL_EFFICIENCY)
    ap.add_argument("--tool-budget", type=float, default=TOOL_BUDGET)
    ap.add_argument("--base-config", default="/home/ubuntu/ai/Strata/strata-iq3_xxs.json")
    ap.add_argument("--strata-exe", default="/home/ubuntu/work/Strata-lora-hip/build-hip/strata")
    ap.add_argument("--strata-python", default="/home/ubuntu/ai/Strata/.venv/bin/python")
    ap.add_argument("--strata-terminal", default="/home/ubuntu/work/Strata-lora-hip/terminal")
    ap.add_argument("--model", default="qwen3.8-flash-next-iq3_xxs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--capture-port", type=int, default=8109)
    ap.add_argument("--advertise-host", default="172.17.0.1")
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--max-output-tokens", type=int, default=16384, help="OpenEnv CaptureServer completion cap (was 8192)")
    ap.add_argument("--frontier-mib", type=int, default=1024)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--adapt-layers", type=int, default=4)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--work-dir", required=True)
    return ap.parse_args()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def summarize_arm(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    sub = [r for r in records if r["arm"] == arm]
    valid = [r for r in sub if r["reward"] is not None]
    passed = [r for r in valid if r["reward"] >= 1.0]
    shaped = [r["shaped_reward"] for r in valid if r["shaped_reward"] is not None]
    pass_turns = [r["n_raw_turns"] for r in passed]
    all_turns = [r["n_raw_turns"] for r in valid]
    return {
        "n_total": len(sub),
        "n_valid": len(valid),
        "n_none": len(sub) - len(valid),
        "n_pass": len(passed),
        "pass_rate": round(len(passed) / max(1, len(valid)), 4) if valid else 0.0,
        "mean_shaped_reward": round(sum(shaped) / max(1, len(shaped)), 4) if shaped else 0.0,
        "mean_turns_passed": round(sum(pass_turns) / max(1, len(pass_turns)), 2) if pass_turns else None,
        "mean_turns_valid": round(sum(all_turns) / max(1, len(all_turns)), 2) if all_turns else None,
        "mean_tokens": round(sum(r["trainable_tokens"] for r in valid) / max(1, len(valid)), 1) if valid else 0.0,
        "mean_wall_s": round(sum(r["wall_s"] for r in sub) / max(1, len(sub)), 1) if sub else 0.0,
    }


def paired_win_tie_loss(records: list[dict[str, Any]], arm_a: str, arm_b: str) -> dict[str, int]:
    """Compare arm_a vs arm_b on paired (task, rep) where both have valid rewards."""
    by_key: dict[tuple[str, int], dict[str, float]] = {}
    for r in records:
        if r["reward"] is None:
            continue
        by_key.setdefault((r["task"], int(r["rep"])), {})[r["arm"]] = float(r["reward"])
    wins = ties = losses = 0
    for vals in by_key.values():
        if arm_a in vals and arm_b in vals:
            pa, pb = vals[arm_a] >= 1.0, vals[arm_b] >= 1.0
            if pa and not pb:
                wins += 1
            elif pb and not pa:
                losses += 1
            else:
                ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def build_arm_list(args: argparse.Namespace, zero_gguf: Path) -> list[tuple[str, Path]]:
    arms: list[tuple[str, Path]] = [("base", zero_gguf)]
    if args.adapter:
        arms.append(("lora", Path(args.adapter).expanduser().resolve()))
    for spec in args.arm:
        if "=" not in spec:
            raise ValueError(f"--arm must be name=/path/to/adapter.gguf, got: {spec}")
        name, path_s = spec.split("=", 1)
        name = name.strip()
        if not name or name == "base":
            raise ValueError(f"Invalid arm name: {name!r}")
        arms.append((name, Path(path_s.strip()).expanduser().resolve()))
    if not args.base_only and len(arms) < 2:
        raise ValueError("Specify at least one adapter via --adapter or --arm name=path (or pass --base-only)")
    return arms


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OPENENV_ALLOW_RAW_LOGPROBS", "1")
    from openenv.core.harness.capture import CaptureServer
    from openenv.core.harness.capture.validate_llm import validate_llm
    from openenv.harbor.rollout import run_rollout

    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    trials_dir = work / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    zero_gguf = work / "zero_adapter.gguf"

    if args.wait_for_pid > 0 and pid_alive(args.wait_for_pid):
        print(f"[eval-wait] Waiting for training PID {args.wait_for_pid} to exit ...", flush=True)
        while pid_alive(args.wait_for_pid):
            time.sleep(15.0)
        print(f"[eval-wait] PID {args.wait_for_pid} exited; settling 15s for GPU/Docker cleanup ...", flush=True)
        time.sleep(15.0)

    # Zero-B GGUF with identical shape guarantees exact base-model outputs through the same reload path
    zero_lora = LoraAdapterState(
        n_layers_total=48,
        adapt_last_n=args.adapt_layers,
        rank=args.rank,
        alpha=float(args.rank),
        seed=42,
    )
    zero_lora.write_gguf(zero_gguf)

    arms_base = build_arm_list(args, zero_gguf)
    for name, gguf_path in arms_base:
        if not gguf_path.is_file():
            raise FileNotFoundError(f"Adapter for arm {name!r} not found: {gguf_path}")

    tasks = discover_tasks(Path(args.dataset))
    manifest: dict[str, str] = {}
    if args.split_manifest and Path(args.split_manifest).is_file():
        manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))

    arm_desc = ", ".join(f"{n}({p.name})" for n, p in arms_base)
    print(
        f"[eval-init] Paired Multi-Arm | tasks={len(tasks)} reps={args.reps} arms={len(arms_base)} "
        f"total_rollouts={len(tasks) * args.reps * len(arms_base)} | {arm_desc}",
        flush=True,
    )

    server_proc = None
    capture = None
    records: list[dict[str, Any]] = []
    results_path = work / "ab_results.jsonl"
    summary_path = work / "ab_summary.json"

    try:
        managed_cfg = work / "strata-eval.json"
        build_managed_config(
            Path(args.base_config),
            managed_cfg,
            strata_exe=args.strata_exe,
            lora_path=zero_gguf,
            host=args.host,
            port=args.port,
            max_context=args.max_context,
            frontier_mib=args.frontier_mib,
            reasoning_effort=args.reasoning_effort,
            log_path=work / "strata-engine.log",
        )
        t_load = time.monotonic()
        server_proc = start_strata_server(
            strata_python=args.strata_python,
            strata_terminal_dir=Path(args.strata_terminal),
            config_path=managed_cfg,
            host=args.host,
            port=args.port,
            server_log=work / "strata-server.log",
        )
        strata_url = f"http://{args.host}:{args.port}"
        print(f"[eval-init] Strata ready at {strata_url} in {time.monotonic() - t_load:.1f}s", flush=True)

        client = StrataHttpRLClient(strata_url, timeout=600.0)
        reload_checks = []
        for name, gguf_path in reversed(arms_base):
            ms = client.lora_reload(gguf_path, scale=1.0)
            reload_checks.append(f"{name}={ms:.1f}ms")
        print(f"[eval-init] Hot-reload check OK ({', '.join(reload_checks)})", flush=True)

        rep = validate_llm(strata_url, args.model, timeout=180.0)
        print(f"[eval-init] validate_llm: ok={rep.ok} capture_level={rep.capture_level}", flush=True)
        if not rep.ok:
            raise RuntimeError(f"validate_llm failed: {rep}")

        capture = CaptureServer(
            llm_url=strata_url,
            model=args.model,
            port=args.capture_port,
            max_output_tokens=args.max_output_tokens,
            capture_level=rep.capture_level,
            admin_key=secrets.token_urlsafe(16),
        )
        capture.start()
        intercept_url = f"http://{args.advertise_host}:{args.capture_port}"
        print(f"[eval-init] CaptureServer listening -> {intercept_url}", flush=True)

        arm_names = [n for n, _ in arms_base]
        with open(results_path, "w", encoding="utf-8") as out_f:
            for t_idx, task_dir in enumerate(tasks):
                split = manifest.get(task_dir.name, "held_out")
                for rep_idx in range(args.reps):
                    # Cyclic rotation balances first/middle/last order across all arms
                    rot = (t_idx + rep_idx) % len(arms_base)
                    arms_order = arms_base[rot:] + arms_base[:rot]

                    pair_out: dict[str, dict[str, Any]] = {}
                    for arm_name, gguf_path in arms_order:
                        reload_ms = client.lora_reload(gguf_path, scale=1.0)
                        print(
                            f"[task {t_idx+1}/{len(tasks)} rep {rep_idx+1}/{args.reps}] "
                            f"{task_dir.name} ({split}) arm={arm_name} (reload={reload_ms:.1f}ms) ...",
                            flush=True,
                        )
                        res = asyncio.run(
                            run_rollout(
                                task_dir=task_dir,
                                harness=args.harness,
                                sandbox=args.sandbox,
                                registry=capture.registry,
                                intercept_url=intercept_url,
                                model=args.model,
                                trials_dir=trials_dir,
                                dataset=str(Path(args.dataset).expanduser().resolve()),
                                capture_level=rep.capture_level,
                                inference=capture.inference,
                            )
                        )
                        ep = extract_episode_turns(res, max_context=args.max_context, max_score_turns=0)
                        sr = harbor_reward(
                            ep.reward, ep.n_raw_turns, w_eff=args.w_eff, tool_budget=args.tool_budget
                        )
                        rec = {
                            "task_idx": t_idx + 1,
                            "task": task_dir.name,
                            "split": split,
                            "rep": rep_idx + 1,
                            "arm": arm_name,
                            "reward": ep.reward,
                            "shaped_reward": round(sr, 4) if sr is not None else None,
                            "n_raw_turns": ep.n_raw_turns,
                            "trainable_tokens": ep.n_trainable_tokens,
                            "wall_s": round(ep.wall_s, 2),
                            "reload_ms": round(reload_ms, 1),
                            "error": ep.error,
                        }
                        records.append(rec)
                        pair_out[arm_name] = rec
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()
                        r_str = f"{ep.reward:.2f}" if ep.reward is not None else "None"
                        s_str = f"{sr:.3f}" if sr is not None else "None"
                        print(
                            f"  -> arm={arm_name} reward={r_str} shaped={s_str} turns={ep.n_raw_turns} "
                            f"toks={ep.n_trainable_tokens} wall={ep.wall_s:.1f}s err={ep.error}",
                            flush=True,
                        )

                    parts = [
                        f"{n}(r={pair_out[n]['reward']}, sr={pair_out[n]['shaped_reward']}, t={pair_out[n]['n_raw_turns']})"
                        for n in arm_names
                    ]
                    print(f"  [pair {t_idx+1}/{len(tasks)}] {task_dir.name}: " + " | ".join(parts), flush=True)

        # Build overall, per-split, and paired win/tie/loss summary
        splits = sorted(set(r["split"] for r in records))
        paired: dict[str, dict[str, int]] = {}
        for i in range(len(arm_names)):
            for j in range(i + 1, len(arm_names)):
                a, b = arm_names[j], arm_names[i]
                paired[f"{a}_vs_{b}"] = paired_win_tie_loss(records, a, b)

        summary: dict[str, Any] = {
            "overall": {n: summarize_arm(records, n) for n in arm_names},
            "paired_pass_wtl": paired,
            "by_split": {
                sp: {n: summarize_arm([r for r in records if r["split"] == sp], n) for n in arm_names}
                for sp in splits
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n[eval-done] Summary:\n" + json.dumps(summary, indent=2), flush=True)
    finally:
        if capture is not None:
            try:
                capture.stop()
            except Exception:
                pass
        stop_strata_server(server_proc)


if __name__ == "__main__":
    main()
