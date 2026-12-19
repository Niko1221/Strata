"""The Muse-Glimmer 1.5 30B family: its name, its architecture, and why it is listed but cannot run yet.

AtomicChat's Muse-Glimmer 1.5 30B (GGUF architecture ``muse-glimmer``): a dense 28B-parameter
decoder of 52 blocks with 32 Q / 2 KV heads x 128, q/k RMSNorm, an output gate and a 3 sliding : 1
full attention pattern.  The Strata engine reads and checks its metadata and tensor layout
(engine/include/strata/artifact/gguf_reader.hpp, engine/include/strata/core/family_layout.hpp) and
carries a reference forward for it (engine/src/muse_glimmer); no serving path is distributed yet,
so the family is listed with UNAVAILABLE_REASON until it is announced.
"""

from __future__ import annotations

FAMILY = "muse-glimmer"
TAG = "muse-glimmer-"                    # run config file prefix, the usual strata-<tag><model>.json
ARCH = "muse-glimmer"                   # the GGUF's general.architecture, and the run config's "arch"
TITLE = "Muse-Glimmer 1.5 30B"
BY = "AtomicChat's GGUF quantization of meta-models' Muse-Glimmer 1.5 30B"
REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
CONTEXT = 1_048_576                     # the file's own maximum (context_length)
DEFAULT_CONTEXT = 32768
LICENSE_NOTE = "Apache 2.0: https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
#: Shown beside the family everywhere it is listed (setup, the Terminal, the app) instead of a size list.
UNAVAILABLE_REASON = ("Muse-Glimmer has no serving engine yet: its model file is recognised and the engine has a "
                      "reference module for it, but this Strata version cannot serve it")
UNAVAILABLE_ADVICE = ("use a model this Strata version runs (strata --families lists them); Muse-Glimmer support "
                      "comes in a later version")
