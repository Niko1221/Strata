"""Stream a Julietta top-3 checkpoint to a layer-zero Muse CUDA sidecar."""
import argparse
import hashlib
from pathlib import Path
import zipfile

import numpy as np


def export(checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    with zipfile.ZipFile(checkpoint) as archive:
        with archive.open("active.npy") as stream:
            active = np.load(stream, allow_pickle=False)
            if active.shape != () or active.item() != 3:
                raise ValueError("expected a top-3 router")
        digest = hashlib.sha256()
        with output.open("xb") as target:
            for name, shape in (("router.npy", (4, 6656)), ("down.npy", (6656, 19968))):
                with archive.open(name) as f:
                    version = np.lib.format.read_magic(f)
                    if version != (1, 0):
                        raise ValueError("expected NumPy 1.0 header")
                    dims, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                    if dims != shape or fortran or dtype != np.dtype("<f4"):
                        raise ValueError(name)
                    remaining = 4 * shape[0] * shape[1]
                    while remaining:
                        block = f.read(min(1 << 20, remaining))
                        if not block or not np.isfinite(np.frombuffer(block, "<f4")).all():
                            raise ValueError("invalid weights")
                        target.write(block)
                        digest.update(block)
                        remaining -= len(block)
                    if f.read(1):
                        raise ValueError("trailing data")
            # Finalize only after both ZIP member CRCs have been checked.
            target.write(b"MGJT0001")
            digest.update(b"MGJT0001")
    with output.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").digest() != digest.digest():
            raise ValueError("export readback mismatch")
    return digest.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    print(export(args.checkpoint, args.output))
