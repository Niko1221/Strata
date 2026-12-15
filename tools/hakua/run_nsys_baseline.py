"""Baseline 5x greedy benchmark + Nsight Systems (nsys) profiler for Strata Q4-Lite.

Protocol:
  - Model: Qwen4-35B-A3B Q4_K_M (2-GPU RTX 5060 Ti 16GB + RTX 3080 10GB)
  - Context setting: 131,072
  - Mode: Greedy, NO speculative decoding (--spec 0 --suffix-draft 0)
  - Output length: 256 tokens (--max-new 256)
  - Runs: 5 normal runs (verifying exact 256/256 output token ID match) + 1 nsys capture
  - Extracts nsys stats CSV reports (cuda_api_sum, cuda_gpu_kern_sum,
    cuda_gpu_mem_time_sum, osrt_sum) for bottleneck decomposition.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Any, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return iterable


LOGGER = logging.getLogger("run_nsys_baseline")

DEFAULT_EXE = Path(
    r"C:\Users\downl\AppData\Local\Strata\components\shapes\q4_lite\engine"
    r"\0.12.1-windows-x86_64-cuda-cuda13\strata.exe"
)
DEFAULT_NSYS = Path(
    r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3"
    r"\target-windows-x64\nsys.exe"
)
DEFAULT_OUT_DIR = Path(r"H:\Strata\docs\papers\hetero_gpu_roofline_bounds\nsys_baseline")

# Fixed deterministic 32-token prompt IDs (Qwen4 tokenizer IDs)
DEFAULT_PROMPT_TOKENS = (
    "151644,8948,198,2610,525,264,10950,17847,13,151645,198,"
    "151644,872,198,71486,279,28939,1380,1614,369,264,5629,7632,"
    "1310,16492,389,1378,7632,12,11528,13,151645,198,151644,77091,198"
)

_ID_LINE_RE = re.compile(r"^\s*ids\s*:\s*([0-9,\s]+)$", re.I | re.M)
_DECODE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s", re.I)
_PREFILL_RE = re.compile(r"prefill[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*ms", re.I)


def build_strata_args(max_new: int, prompt_tokens: str) -> list[str]:
    """Return baseline Qwen4-35B-A3B Q4_K_M 2-GPU greedy (no-spec) args."""
    return [
        "--pack",
        r"H:\Strata\models\packs\qwen4-35b-q4_k_m",
        "--native",
        r"H:\Strata\models\models\qwen4-35b-q4_k_m\trunk40.gguf",
        "--native-dense-gguf",
        r"H:\Strata\models\models\qwen4-35b-q4_k_m\trunk40.gguf",
        "--ple-gguf",
        r"H:\Strata\models\Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "--expert-profile",
        r"H:\Strata\models\packs\qwen4-35b-q4_k_m\expert-profile-40x256.bin",
        "--tokens",
        prompt_tokens,
        "--max-new",
        str(max_new),
        "--greedy",
        "--prefill",
        "4096",
        "--kv",
        "int8",
        "--max-context",
        "131072",
        "--gpu",
        "0,1",
        "--layer-split",
        "auto",
        "--expert-cache",
        "auto",
        "--vram-reserve-mib",
        "1536",
        "--ple-io",
        "direct",
        "--host-core",
        "sibling",
        "--aux-cpus",
        "auto",
        "--kv-resident",
        "20480",
        "--mmap-experts",
    ]


def build_clean_env() -> dict[str, str]:
    """Build clean Hakua 2-GPU environment matching verified zero-NaN config."""
    env = dict(os.environ)
    for bad in (
        "STRATA_Q4_PRECAPTURE",
        "STRATA_HC_Q8",
        "STRATA_VRAM_FREE",
        "STRATA_PIN_RESERVE_MIB",
        "STRATA_RAM_SQUEEZE",
        "STRATA_ARENA_RAM_WAIT_S",
        "STRATA_PREFILL_CPU_SHARE",
    ):
        env.pop(bad, None)
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "STRATA_KV_STAGE_OWN": "1",
            "STRATA_HP_LIGHTCONE": "1",
            "STRATA_PHOTON_KV": "1",
            "STRATA_HP_RESIDUAL": "1",
            "STRATA_GDN_STRICT_FP32": "1",
            "STRATA_PHOTON_ROUTER_EPS": "0",
            "STRATA_VERIFY_DEVICE_HITS": "1",
        }
    )
    return env


def try_unload_desktop_models(host_url: str = "http://127.0.0.1:47831") -> bool:
    """Attempt graceful unload of loaded Desktop models. Returns True if idle/unloaded."""
    try:
        with urllib.request.urlopen(f"{host_url}/api/native", timeout=5) as resp:
            native = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        LOGGER.info("Desktop host not reachable (%s); assuming VRAM free.", exc)
        return True

    instances = native.get("instances") or []
    if not instances:
        return True

    for inst in instances:
        iid = inst["id"]
        body = json.dumps({"loadedAt": inst.get("loadedAt")}).encode("utf-8")
        req = urllib.request.Request(
            f"{host_url}/api/native/instances/{iid}/unload",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                LOGGER.info("Unloaded Desktop instance %s (HTTP %d)", iid, resp.status)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            LOGGER.warning("Cannot unload %s yet (HTTP %d): %s", iid, exc.code, detail)
            return False
    time.sleep(3.0)
    return True


def parse_strata_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Extract output token IDs and timing lines from strata generate output."""
    combined = f"{stdout}\n{stderr}"
    ids: list[int] = []
    m_ids = _ID_LINE_RE.search(combined)
    if m_ids:
        ids = [int(tok) for tok in re.findall(r"\d+", m_ids.group(1))]
    else:
        # Fallback: last line of comma-separated ints in stdout
        for line in reversed(stdout.splitlines()):
            s = line.strip()
            if s and re.fullmatch(r"[0-9,\s]+", s):
                ids = [int(tok) for tok in re.findall(r"\d+", s)]
                break

    decode_matches = [float(x) for x in _DECODE_RE.findall(combined)]
    prefill_match = _PREFILL_RE.search(combined)
    return {
        "token_count": len(ids),
        "token_ids": ids,
        "decode_tok_s": decode_matches[-1] if decode_matches else None,
        "prefill_ms": float(prefill_match.group(1)) if prefill_match else None,
    }


def save_json_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Save JSON atomically with 3-generation rotation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for gen in (2, 1):
        older = path.with_suffix(f".gen{gen}.json")
        newer = path.with_suffix(f".gen{gen + 1}.json")
        if older.exists():
            older.replace(newer)
    if path.exists():
        path.replace(path.with_suffix(".gen1.json"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_once(cmd: list[str], env: dict[str, str], log_file: Path) -> dict[str, Any]:
    """Execute one strata or nsys command and capture logs + metrics."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    wall_s = time.perf_counter() - t0
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(
        f"CMD: {cmd}\nEXIT: {proc.returncode}\nWALL_S: {wall_s:.3f}\n"
        f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    parsed = parse_strata_output(proc.stdout, proc.stderr)
    return {
        "exit_code": proc.returncode,
        "wall_s": round(wall_s, 3),
        "log_file": str(log_file),
        **parsed,
    }


def main() -> int:
    """Run 5x baseline + 1x nsys profile + nsys stats extraction."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-unload", action="store_true")
    parser.add_argument("--skip-nsys", action="store_true")
    args = parser.parse_args()

    if not args.skip_unload and not try_unload_desktop_models():
        LOGGER.error("Desktop model is still busy; aborting without force-kill.")
        return 2

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "baseline_summary.json"
    strata_args = build_strata_args(args.max_new, DEFAULT_PROMPT_TOKENS)
    env = build_clean_env()

    runs: list[dict[str, Any]] = []
    ref_ids: list[int] | None = None
    for idx in tqdm(range(1, args.runs + 1), desc="Baseline runs"):
        LOGGER.info("Starting baseline run %d/%d (max_new=%d)...", idx, args.runs, args.max_new)
        res = run_once([str(DEFAULT_EXE), *strata_args], env, out_dir / f"run_{idx:02d}.log")
        if res["exit_code"] != 0:
            LOGGER.error("Run %d failed with exit code %d", idx, res["exit_code"])
            runs.append(res)
            save_json_checkpoint(summary_path, {"runs": runs})
            return 1
        if ref_ids is None:
            ref_ids = res["token_ids"]
        res["exact_id_match"] = bool(ref_ids) and (res["token_ids"] == ref_ids)
        LOGGER.info(
            "Run %d: wall=%.2fs decode=%s tok/s prefill=%s ms tokens=%d exact_match=%s",
            idx,
            res["wall_s"],
            res["decode_tok_s"],
            res["prefill_ms"],
            res["token_count"],
            res["exact_id_match"],
        )
        runs.append(res)
        save_json_checkpoint(summary_path, {"runs": runs})

    decode_vals = [r["decode_tok_s"] for r in runs if isinstance(r.get("decode_tok_s"), float)]
    summary: dict[str, Any] = {
        "max_new": args.max_new,
        "runs_count": len(runs),
        "all_exact_id_match": all(r.get("exact_id_match") for r in runs),
        "decode_tok_s_median": round(statistics.median(decode_vals), 2) if decode_vals else None,
        "decode_tok_s_mean": round(statistics.mean(decode_vals), 2) if decode_vals else None,
        "runs": runs,
    }

    if not args.skip_nsys:
        nsys_prefix = out_dir / "strata_q4km_baseline"
        nsys_cmd = [
            str(DEFAULT_NSYS),
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--cuda-memory-usage=true",
            "--force-overwrite=true",
            "-o",
            str(nsys_prefix),
            str(DEFAULT_EXE),
            *strata_args,
        ]
        LOGGER.info("Starting Nsight Systems capture...")
        nsys_res = run_once(nsys_cmd, env, out_dir / "nsys_run.log")
        nsys_res["exact_id_match"] = bool(ref_ids) and (nsys_res["token_ids"] == ref_ids)
        summary["nsys_run"] = nsys_res

        qdrep = out_dir / "strata_q4km_baseline.nsys-rep"
        if qdrep.exists():
            stats_prefix = out_dir / "nsys_stats"
            stats_cmd = [
                str(DEFAULT_NSYS),
                "stats",
                "--report",
                "cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,osrt_sum",
                "--format",
                "csv",
                "--output",
                str(stats_prefix),
                "--force-export=true",
                str(qdrep),
            ]
            st_proc = subprocess.run(stats_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            summary["nsys_stats_exit_code"] = st_proc.returncode
            LOGGER.info("nsys stats completed with exit code %d", st_proc.returncode)

    save_json_checkpoint(summary_path, summary)
    LOGGER.info("Baseline complete. Summary written to %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
