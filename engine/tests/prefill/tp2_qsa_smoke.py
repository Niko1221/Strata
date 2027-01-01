"""Dual CUDA Qwen4 regression. Run with python3 tp2_qsa_smoke.py ENGINE [model arguments]."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    fixture = Path(__file__).resolve().parents[3] / "terminal/data/quant_quality/v1/set.ids.json"
    code = next(s for s in json.loads(fixture.read_text())["segments"] if s["name"] == "code")
    prompt = ",".join(map(str, code["ids"][:256]))
    # Below the selector stride (2051), above the short-read path.
    args = [*sys.argv[1:], "--serve", "--tp", "2", "--max-context", "1512",
            "--short-read", "64", "--prefill", "auto"]
    run = subprocess.run(args, input=f"GEN 1 {prompt}\n", text=True, capture_output=True, timeout=180)
    sys.stderr.write(run.stderr)
    print(run.stdout, end="")
    if run.returncode or "[strata-tp2] ACTIVE:" not in run.stderr or "[strata-tp2] serve prefill ready" not in run.stderr:
        raise SystemExit("Expected a clean TP=2 prefill run")
    if not any(line.startswith("DONE 1 256 ") and line.split()[5] in ("length", "stop")
               for line in run.stdout.splitlines()):
        raise SystemExit("Expected one generated token after the 256-token prompt")


if __name__ == "__main__":
    main()
