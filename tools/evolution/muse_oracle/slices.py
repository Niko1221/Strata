"""Replay a Muse prompt in bounded CUDA layer groups, with a host handoff."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        help="PyTorch ref0.npy to ref51.npy and oracle.npy, corrected variant at index 0",
    )
    parser.add_argument("--devices", type=int, nargs=2, default=[0, 1])
    parser.add_argument("--cut", type=int, default=20)
    args = parser.parse_args()
    ids = [str(int(x)) for x in args.ids.read_text().strip().split(",")]
    if not 0 < args.cut < 52 or args.cut % 4:
        raise ValueError("cut must be a multiple of four")
    root = args.output
    root.mkdir(parents=True)
    prev = Path("unused")
    failed = []
    for first in range(0, 52, 4):
        last = first + 4
        dev = args.devices[int(first >= args.cut)]
        folder = root / str(first)
        folder.mkdir()
        out = folder / "output.bin"
        env = dict(os.environ)
        if args.reference:
            env["STRATA_MUSE_GLIMMER_DUMP"] = str(folder.resolve())
        else:
            env.pop("STRATA_MUSE_GLIMMER_DUMP", None)
        subprocess.run(
            [
                Path.cwd() / "cuda_trace.exe",
                args.model,
                str(dev),
                str(first),
                str(last),
                prev,
                out,
                *ids,
            ],
            check=True,
            env=env,
        )
        data = np.fromfile(out, "<f4")
        if (
            data.size != (202048 if last == 52 else len(ids) * 6656)
            or not np.isfinite(data).all()
            or not data.any()
        ):
            raise ValueError(out)
        report = dict(first=first, device=dev)
        if args.reference:
            for layer in range(first, last):
                ref = np.load(args.reference / f"ref{layer}.npy", mmap_mode="r")[
                    0
                ].astype("d")
                x = np.stack(
                    [
                        np.fromfile(folder / f"step{i}_layer{layer}.f32", "<f4")
                        for i in range(len(ids))
                    ]
                ).astype("d")
                if x.shape != ref.shape:
                    raise ValueError(x.shape)
                cos = (
                    (x * ref).sum(-1)
                    / np.linalg.norm(x, axis=-1)
                    / np.linalg.norm(ref, axis=-1)
                )
                report[str(layer)] = dict(
                    min_cos=float(cos.min()), max_abs=float(abs(x - ref).max())
                )
                if not np.isfinite(cos).all():
                    raise ValueError(report)
                if cos.min() < 0.999:
                    failed.append(layer)
        if last == 52:
            report["top"] = int(data.argmax())
            if args.reference:
                ref = np.load(args.reference / "oracle.npy")[0].astype("d")
                report["max_logit_error"] = float(abs(data - ref).max())
                report["reference_top"] = int(ref.argmax())
                if ref.argmax() != data.argmax():
                    failed.append("top1")
        line = json.dumps(report, allow_nan=False)
        print(line, flush=True)
        (folder / "result.json").write_text(line, encoding="utf8")
        prev = out
    if failed:
        raise SystemExit(f"Comparison failed at {failed}")


if __name__ == "__main__":
    main()
