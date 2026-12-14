"""Run the native CLI checks with --exe. Add --config and --vocab for GEN and BGEN on a real model."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from threading import Timer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Native run config as in batch_test.py")
    parser.add_argument("--vocab", type=int, help="Number of rows in the output head")
    args = parser.parse_args()
    if args.config and (not args.vocab or args.vocab < 44):
        parser.error("supply --vocab for the configured model")
    cfg = json.loads(args.config.read_bytes()) if args.config else {}
    env = {**os.environ, **cfg.get("env", {})}
    env.pop("STRATA_LOGIT_BIAS_FILE", None)
    key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join([*cfg.get("lib_dirs", []), env.get(key, "")])

    def run(flags, commands=""):
        child = env if commands else {**env, "CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1"}
        return subprocess.run([args.exe.resolve(), *flags], env=child, cwd=cfg.get("cwd"),
                              input=commands, capture_output=True, text=True, errors="replace", timeout=300)

    # Check argument handling without loading a model.
    option = ["--logit-bias-file", "unused.f32"]
    help_run = run(["--serve", *option, "--help"])
    assert help_run.returncode == 0, help_run.stderr[:200]
    single = run([*option, "--tokens", "1,2,3"])
    assert single.returncode == 2 and any(s.startswith("strata generate:") and "--serve" in s and option[0] in s
                                          for s in single.stderr.splitlines()), single.stderr[:200]
    print("CLI passed")
    if not args.config:
        print("Model checks skipped (supply --config and --vocab)")
        return

    flags = ["--serve", *cfg["args"], "--batch", "2"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "defaults.f32"
        env["STRATA_LOGIT_BIAS_FILE"] = str(path)
        path.write_bytes(b"short")
        bad = run(flags, "QUIT\n")
        assert bad.returncode != 0 and "READY " not in bad.stdout and "ERR logit_bias:" in bad.stdout, bad.stderr[-300:]

        # Hard exclusions leave one legal token, independently of the model's scores.
        table = bytearray(struct.pack("<f", -100) * args.vocab)
        struct.pack_into("<f", table, 4 * 42, 0)
        path.write_bytes(table)
        # Wait for the slot to continue past admission. Sending QUIT early can end it before the first BT.
        with tempfile.TemporaryFile() as log, subprocess.Popen(
            [args.exe.resolve(), *flags], env=env, cwd=cfg.get("cwd"), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log, text=True, errors="replace"
        ) as engine:
            seen = []
            # A blocked read on a Windows pipe must also have a deadline.
            deadline = Timer(300, engine.kill)
            deadline.start()
            try:
                for line in engine.stdout:
                    if line.startswith("READY "):
                        path.unlink()  # a request must not reopen the file
                        engine.stdin.write("BGEN 0 2 4,5,6\n")
                        engine.stdin.flush()
                    if line.startswith(("T ", "BADM ", "BT ")):
                        seen.append(line.strip())
                    if line.startswith(("BDONE ", "ERR ", "BADM 0 0")):
                        seen.append(" ".join(line.split()[:3]))
                        break
            finally:
                try:
                    if engine.poll() is None:
                        engine.communicate("QUIT\n")
                finally:
                    deadline.cancel()
            assert engine.returncode == 0 and seen == ["T 42", "BADM 0 1", "BT 0 42", "BDONE 0 2"], seen

        # The CLI must override the now-missing environment file. A rejected request must not poison the next.
        override = Path(tmp) / "override.f32"
        struct.pack_into("<f", table, 4 * 43, 0)
        override.write_bytes(table)
        replies = run([*flags, "--logit-bias-file", override],
                      "GEN 1 logit_bias=42:-100,43:-100 1,2,3\n"
                      "GEN 1 logit_bias=42:-100 1,2,3\n"
                      "GEN 1 logit_bias=43:-100 4,5,6\nQUIT\n")
        assert replies.returncode == 0, replies.stderr[-300:]
        seen = [s.split()[:2] for s in replies.stdout.splitlines() if s.startswith(("T ", "ERR "))]
        assert seen == [["ERR", "logit_bias:"], ["T", "43"], ["T", "42"]], seen
        print("Startup, GEN and BGEN passed")


if __name__ == "__main__":
    main()
