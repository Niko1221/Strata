"""Run both CPU regression cases from the directory containing the probes."""

import argparse
import subprocess
import sys
from pathlib import Path


def run(*cmd):
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    tokens = "3 1 4 2 6 5".split()
    for name, layers, width, ref in (
        ("f32", 52, 32, "dense"),
        ("q4", 8, 256, "reference"),
    ):
        folder = args.output / name
        flags = ["--q4"] if name == "q4" else []
        run(sys.executable, here / "fixture.py", folder, *flags)
        for probe, model, out in (
            ("llama", ref, "ref"),
            ("strata", "dense", "dense"),
            ("strata", "moe", "moe"),
        ):
            run(
                Path.cwd() / (probe + "_trace.exe"),
                folder / (model + ".gguf"),
                folder / (out + ".bin"),
                *tokens,
            )
        run(
            sys.executable,
            here / "compare.py",
            folder,
            "--layers",
            str(layers),
            "--hidden",
            str(width),
            "--vocab",
            str(width),
            "--tokens",
            str(len(tokens)),
        )


if __name__ == "__main__":
    main()
