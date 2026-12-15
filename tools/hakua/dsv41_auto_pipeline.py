"""Automated self-healing pipeline for DeepSeek-V4.1-Flash-1214 (IQ2_XXS).

Workflow:
  1. Consolidate any completed shards from _hf67/IQ2_XXS/ into model root.
  2. Verify all 7 shards (+ mmproj + DSpark) exist with expected sizes.
  3. Run dsv41_split_gguf.py (--inspect-only + selective split if needed).
  4. Run real-hardware 2-GPU inference smoke test on strata-dsv41.exe (v0.12.5).
  5. Record results in H:/Strata/_docs/2026-12-15_dsv41_auto_pipeline_Antigravity.md.
  6. On persistent anomaly or quota handoff (--handoff-codex), generate a structured
     handoff file and invoke Codex CLI if available.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger("dsv41_auto_pipeline")

MODEL_DIR = Path(r"H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs")
SPLITTER = Path(r"H:\Strata\tools\dsv41_split_gguf.py")
ENGINE_EXE = Path(
    os.environ.get(
        "STRATA_DSV41_EXE",
        r"C:\Users\downl\AppData\Local\Strata\components\engine-dsv41\0.12.5-windows-x86_64-cuda-cuda13\strata-dsv41.exe",
    )
)
LOG_DOC = Path(r"H:\Strata\_docs\2026-12-15_dsv41_auto_pipeline_Antigravity.md")
HANDOFF_DOC = Path(r"H:\Strata\_docs\CODEX_HANDOFF_dsv41.md")
STATE_FILE = MODEL_DIR / "pipeline_state.json"

EXPECTED_SHARDS: dict[str, int] = {
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf": 5_779_232,
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00007.gguf": 455_086_304,
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf": 208_900_000_000,
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00007.gguf": 37_858_639_872,
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00007.gguf": 37_280_100_352,
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf": 36_755_743_168,
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf": 26_034_751_488,
}


def save_state(payload: dict[str, object]) -> None:
    """Persist 3-generation checkpoint state."""
    for gen in (3, 2):
        prev = MODEL_DIR / f"pipeline_state.gen{gen - 1}.json"
        nxt = MODEL_DIR / f"pipeline_state.gen{gen}.json"
        if prev.exists():
            shutil.copy2(prev, nxt)
    if STATE_FILE.exists():
        shutil.copy2(STATE_FILE, MODEL_DIR / "pipeline_state.gen1.json")
    STATE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def consolidate_hf_stage() -> int:
    """Move any completed GGUF shards from _hf67/IQ2_XXS into MODEL_DIR."""
    moved = 0
    stage = MODEL_DIR / "_hf67" / "IQ2_XXS"
    if stage.is_dir():
        for gguf in stage.glob("*.gguf"):
            dst = MODEL_DIR / gguf.name
            if not dst.exists() or dst.stat().st_size < gguf.stat().st_size:
                LOGGER.info("Moving completed shard %s -> %s", gguf, dst)
                shutil.move(str(gguf), str(dst))
                moved += 1
    return moved


def check_shards() -> tuple[list[str], list[str]]:
    """Return (ready_shards, missing_or_partial_shards)."""
    ready: list[str] = []
    missing: list[str] = []
    for name, min_bytes in EXPECTED_SHARDS.items():
        p = MODEL_DIR / name
        if p.is_file() and p.stat().st_size >= int(min_bytes * 0.99):
            ready.append(name)
        else:
            missing.append(name)
    return ready, missing


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    """Run subprocess with UTF-8 capture and logging."""
    LOGGER.info("Executing: %s", " ".join(cmd))
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def append_log_doc(section_title: str, body: str) -> None:
    """Append timestamped verification results to implementation log."""
    LOG_DOC.parent.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"\n## {section_title} ({ts})\n\n{body.strip()}\n"
    with LOG_DOC.open("a", encoding="utf-8") as fh:
        fh.write(entry)
    LOGGER.info("Appended results to %s", LOG_DOC)


def handoff_to_codex(reason: str, details: str) -> int:
    """Write structured handoff dossier and invoke Codex CLI if installed."""
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = (
        f"# Codex Handoff: DeepSeek-V4.1-Flash-1214 Auto Pipeline ({ts})\n\n"
        f"## Reason\n{reason}\n\n"
        f"## Details\n```\n{details}\n```\n\n"
        f"## Resume Command\n"
        f"```powershell\n"
        f"py -3 H:\\Strata\\tools\\dsv41_auto_pipeline.py --run-inference\n"
        f"```\n"
    )
    HANDOFF_DOC.write_text(content, encoding="utf-8")
    LOGGER.warning("Wrote Codex handoff dossier: %s", HANDOFF_DOC)
    codex_bin = shutil.which("codex")
    if not codex_bin:
        LOGGER.warning("codex CLI not found in PATH; handoff dossier saved for manual/next pickup.")
        return 2
    prompt = (
        f"Read {HANDOFF_DOC} and resume the DeepSeek-V4.1-Flash-1214 splitter + "
        f"strata-dsv41.exe (v0.12.5) 2-GPU inference verification until healthy, "
        f"logging results to {LOG_DOC}."
    )
    proc = run_cmd([codex_bin, "exec", "-m", "Astra6.3medium", prompt], timeout=600)
    LOGGER.info("Codex handoff (model=Astra6.3medium) exit=%d", proc.returncode)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-inference", action="store_true", help="Run splitter + real-hardware inference once ready")
    parser.add_argument("--handoff-codex", action="store_true", help="Trigger Codex CLI handoff immediately")
    parser.add_argument("--max-retries", type=int, default=2, help="Max anomaly retries for inference")
    args = parser.parse_args()

    if args.handoff_codex:
        return handoff_to_codex("Requested quota/session handoff to Codex", "Manual or scheduled handoff triggered.")

    consolidate_hf_stage()
    ready, missing = check_shards()
    state: dict[str, object] = {
        "timestamp": dt.datetime.now().isoformat(),
        "ready_count": len(ready),
        "missing": missing,
        "engine": str(ENGINE_EXE),
        "status": "downloading" if missing else "ready",
    }
    save_state(state)

    if missing:
        LOGGER.info("Shards ready: %d/7 | Waiting on: %s", len(ready), ", ".join(missing))
        return 10  # Waiting for downloads to finish

    LOGGER.info("All 7 shards present! Running splitter inspection...")
    split_proc = run_cmd([sys.executable, str(SPLITTER), "--src", str(MODEL_DIR), "--inspect-only"], timeout=300)
    split_summary = (split_proc.stdout + "\n" + split_proc.stderr).strip()
    append_log_doc(
        "1. Splitter Inspection (`dsv41_split_gguf.py --inspect-only`)",
        f"- exit_code: `{split_proc.returncode}`\n\n```text\n{split_summary[-3000:]}\n```",
    )
    if split_proc.returncode != 0:
        LOGGER.error("Splitter failed with exit=%d", split_proc.returncode)
        return 1

    if not args.run_inference:
        return 0

    if not ENGINE_EXE.is_file():
        LOGGER.error("Engine executable not found: %s", ENGINE_EXE)
        return 1

    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "STRATA_HAKUA_EVOLVE": "1",
            "STRATA_HP_RESIDUAL": "1",
            "STRATA_HP_LIGHTCONE": "1",
            "STRATA_PSEUDO_P2P": "1",
            "STRATA_PSEUDO_SI": "1",
            "DS4_EG_DIRECT": "1",
            "DS4_ENGRAM_CACHE_MB": "1024",
            "DS4_ENGRAM_THREADS": "6",
        }
    )

    last_out = ""
    for attempt in range(1, args.max_retries + 1):
        LOGGER.info("Starting real-hardware 2-GPU inference smoke test (attempt %d/%d)...", attempt, args.max_retries)
        inf_cmd = [
            str(ENGINE_EXE),
            "--pack",
            str(MODEL_DIR),
            "--gpus",
            "0,1",
            "--ids",
            "0,128803,2000,2001",
            "--n",
            "32",
            "--verbose",
        ]
        proc = run_cmd(inf_cmd, env=env, timeout=900)
        last_out = (proc.stdout + "\n" + proc.stderr).strip()
        healthy = proc.returncode == 0 and "nan" not in last_out.lower()
        append_log_doc(
            f"2. Real-Hardware 2-GPU Inference (attempt {attempt})",
            f"- exit_code: `{proc.returncode}`\n- healthy: `{healthy}`\n\n```text\n{last_out[-4000:]}\n```",
        )
        if healthy:
            state["status"] = "healthy_verified"
            save_state(state)
            LOGGER.info("Real-hardware 2-GPU inference PASSED!")
            return 0
        LOGGER.warning("Inference anomaly on attempt %d (exit=%d); retrying...", attempt, proc.returncode)

    state["status"] = "anomaly_handoff"
    save_state(state)
    return handoff_to_codex("Inference failed after retries", last_out[-3000:])


if __name__ == "__main__":
    raise SystemExit(main())
