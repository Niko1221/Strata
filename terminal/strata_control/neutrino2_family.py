"""Neutrino-2: one family of the model list Strata sets up (setup.py) and the Terminal lists (strata_cli/launch/catalog.py).

Neutrino-2 runs on Strata's Inkling-2 shape engine (`strata-inkling`) in its FV51 native source format: one `.weights` file beside
its sidecar files (`-rotations.f16`, `-codebooks.f32`, `-vocab.bf16`). Nothing is downloaded: the files are the person's own, placed
either beside Strata's model folder or named with `--gguf-dir`. The engine places the trunk on the graphics card and the experts in
RAM (or on the SSD), so the family runs on every card and on the CPU; the KV cache goes to fp8 with host offload, which keeps a long
context affordable on 4 GB of graphics memory and 16 GB of RAM.

Pure data and pure path logic, no engine code: setup.py imports it like inkling_family / ling32_family. See docs/NEUTRINO2.md.
"""

from __future__ import annotations

import os
from pathlib import Path

FAMILY = "neutrino-2"
TAG = "neutrino-2-"
NAME = FAMILY
ARCH = "inkling2_loop"                    # the Inkling-2 shape's loop the strata-inkling engine runs (the same engine as Inkling-2-Mini)
SHAPE = "inkling2"                        # the shape key of SHAPE_ENGINE (terminal/strata_control/shape_engine.py)
COMPONENT = "strata-inkling"              # the engine component that reads the FV51 format
EXE = "strata-inkling.exe" if os.name == "nt" else "strata-inkling"
TITLE = "Neutrino-2"
BY = "Neutrino-2 in Strata's FV51 native source format"
LICENSE_NOTE = "the licence of the publisher of your FV51 files (Strata ships no files of its own for this family)"

WEIGHTS_SUFFIX = ".weights"
SIDECAR_SUFFIXES = ("-rotations.f16", "-codebooks.f32", "-vocab.bf16")

BUILD = "fv51"                            # the one build: the FV51 native source format
DEFAULT_CONTEXT = 32768
CONTEXTS = (16384, 32768, 65536, 131072)  # the engine's KV cache goes to fp8 with host offload, so 128K stays affordable


def weights_in(folder: Path) -> Path | None:
    """The first `.weights` file of a Neutrino-2 folder, None when there is none."""
    for p in sorted(Path(folder).glob(f"*{WEIGHTS_SUFFIX}")):
        if p.is_file():
            return p
    return None


def sidecars_missing(weights: Path) -> list[str]:
    """The sidecar file names that are not beside `weights` yet (the engine runs with its defaults for those)."""
    return [s for s in SIDECAR_SUFFIXES if not weights.with_name(weights.stem + s).is_file()]


def find_source(target: Path) -> tuple[Path | None, list[str]]:
    """(the `.weights` file, the missing sidecar names) in `target` (a folder or the file itself); (None, []) when there is none."""
    target = Path(target)
    if target.is_file() and target.name.lower().endswith(WEIGHTS_SUFFIX):
        return target, sidecars_missing(target)
    if target.is_dir():
        w = weights_in(target)
        if w is not None:
            return w, sidecars_missing(w)
    return None, []