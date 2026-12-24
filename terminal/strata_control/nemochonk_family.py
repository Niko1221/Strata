"""The NemoChonk-Nano-95B-A7B family: its files (exact sizes and SHA-256), its engine component, its defaults, its tokens and its sources.  Pure data and small helpers; the fit rule is nemochonk_fit.py.

Mistral 5 Nano "NemoChonk" (95.2B total, 6.7B active; 72 logical sublayers in 44 Megatron blocks: 32 GDP recurrent mixers, 8 NoPE sparse-MQA/DSA layers, 28 latent-768 shortcut-MoE layers of 512
experts with top-10 routing, 4 dense FFN; Tekken v15 tokenizer, 262,144 ids) as Strata's own `.strata` quantization.  Two builds, both read pictures with the one Vision shard and draft with the one
DMTP5 shard: Ultra (47.22 GiB) and Compact (35.53 GiB).  ONE file runs on every machine: the engine puts the experts on the card, in RAM or on the SSD by what the PC has (nemochonk_fit.py).

Where the numbers come from: sizes and SHA-256 of the four packs and of the tokenizer files are those of the Hugging Face repo strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata (revision d3b31049,
the SHA256SUMS.txt files of the repo and of its tokenizer/ folder, checked against the LFS hashes the Hub reports).  The token ids are those of the model's own tekken.json (mistralai/NemoChonk-Nano-95B-A7B-Preview),
NOT those of the integration pack's text (its table puts [THINK] at 32/33; the real file has [ARGS] 32, [CALL_ID] 33, [THINK] 34, [/THINK] 35).

Download sources: data/nemochonk-sources.json.  `released` there is THE release switch (false until the owner makes the repository public): not released = the family is offered only for files on the disk,
a source set by hand (config key "nemochonk_source", environment STRATA_NEMOCHONK_SOURCE) or STRATA_NEMOCHONK_SHOW=1.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

#: ONE family module: this file replaces PR #10138's strata_control/nemochonk_family.py and keeps its public names (FAMILY, TAG, ARCH, SHAPE, COMPONENT, EXE, TITLE, BY, REPO, DEFAULT_CONTEXT, MAX_CONTEXT,
#: is_nemochonk_path); the run-config builder stays in nemochonk_fit.py / the launcher.
FAMILY = "nemochonk"
TAG = "nemochonk-"                          # run config file: strata-nemochonk-ultra.json (the usual strata-<tag><model>.json); model ids nemochonk-ultra / nemochonk-compact
MODEL_NAME = "NemoChonk-Nano-95B-A7B"        # what people read
ARCH = "nemochonk"                          # the run config's "arch"; serve and Control decide the engine kind by it
SHAPE = "nemochonk"                         # the engine component is shape `nemochonk`: component:strata-nemochonk (strata_control/shape_engine.py)
COMPONENT = "strata-nemochonk"
EXE = "strata-nemochonk.exe" if os.name == "nt" else "strata-nemochonk"
TITLE = "Mistral 5 Nano NemoChonk-Nano-95B-A7B"
BY = "Strata's own quantization of Mistral AI's model"
HF_REPO = "strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata"
HF_REVISION = "d3b310494081437ae27c6617e733d733ce43a098"      # the repository revision the pins below were taken from
ORIGINAL_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REPO = ORIGINAL_REPO                        # PR #10138's name for the original (BF16 + MXFP4 safetensors) model
FILE_PREFIX = "NemoChonk-Nano-95B-A7B-"
OFFICIAL_BUILDS = ("Ultra", "Compact")
CHIPS_BUILDS = ("CHiPS-Ultra", "CHiPS-Compact")
BUILDS = OFFICIAL_BUILDS + CHIPS_BUILDS
DEFAULT_BUILD = "Ultra"
MODEL_FILES = {
    "Ultra": "NemoChonk-Nano-95B-A7B-Ultra.strata",
    "Compact": "NemoChonk-Nano-95B-A7B-Compact.strata",
    "CHiPS-Ultra": "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata",
    "CHiPS-Compact": "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Compact.strata",
}
DMTP5_FILE = "NemoChonk-Nano-95B-A7B-DMTP5.strata"
VISION_FILE = "NemoChonk-Nano-95B-A7B-Vision.strata"
#: the tokenizer folder next to the packs (what serve and the engine read): tekken.json is the engine's tokenizer, tokenizer.json + chat_template.jinja the Python side's
TOKENIZER_DIR = "tokenizer"
TEKKEN_FILE = "tekken.json"
TOKENIZER_JSON_FILE = "tokenizer.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"
GENERATION_CONFIG_FILE = "generation_config.json"

#: Kujirachan CHiPS-Abliterated .strata packs (Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata @ 4df19563).
#: Remote filenames on Hugging Face match official Ultra/Compact; locally stored under distinct CHiPS-Abliterated filenames so both coexist cleanly and share DMTP5, Vision, and tokenizer/.
CHIPS_REPO = "Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-Strata"
CHIPS_REVISION = "4df19563a6ffb0e1cb9b54263d86ecca28671766"
CHIPS_MODEL_FILES = {
    "CHiPS-Ultra": "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata",
    "CHiPS-Compact": "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Compact.strata",
}
CHIPS_FILES = {
    "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata": (50_699_124_736, "e4ed55bb3d7fd320cef9a0674c7431bdd3842f381643051fd40aabfc1d42c28c"),
    "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Compact.strata": (38_153_666_560, "ff4e94d1bb4841fcc9a6a0d54c1f51a2e7158b4be9e69e042d498ab87cdb10a4"),
}
#: Map non-colliding local filename -> upstream repository filename for HTTP download URLs.
REMOTE_FILENAMES = {
    "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata": "NemoChonk-Nano-95B-A7B-Ultra.strata",
    "NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Compact.strata": "NemoChonk-Nano-95B-A7B-Compact.strata",
}

#: file name -> (bytes, sha256).  The packs live at the repo root, the tokenizer files under tokenizer/ (keys here are the bare names; TOKENIZER_FILES says which are the second kind).
FILES = {
    "NemoChonk-Nano-95B-A7B-Ultra.strata": (50_699_124_736, "ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c"),
    "NemoChonk-Nano-95B-A7B-Compact.strata": (38_153_666_560, "27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812"),
    **CHIPS_FILES,
    "NemoChonk-Nano-95B-A7B-DMTP5.strata": (1_075_544_064, "af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a"),
    "NemoChonk-Nano-95B-A7B-Vision.strata": (1_742_110_720, "61441ddcea8bba6e78495407f3e85ce6b2d04b9c15a16012b664d32c4b7259bf"),
}
#: Exact routed-expert Section 4 byte totals of the pinned .strata packs (sum of all 14,336 Section 3 entries; #10948).
EXPERT_BYTES = {
    "Ultra": 45_325_910_016,         # 42.213043 GiB -> 42.22 GiB covers 100% of routed experts
    "Compact": 32_981_778_432,       # 30.716675 GiB -> 30.72 GiB covers 100% of routed experts
    "CHiPS-Ultra": 45_325_910_016,   # Kujirachan CHiPS leaves Section 4 routed experts untouched
    "CHiPS-Compact": 32_981_778_432,
}
TOKENIZER_FILES = {
    "tekken.json": (33_528_416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"),
    "tokenizer.json": (22_176_222, "d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"),
    "chat_template.jinja": (3_117, "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"),
    "tokenizer_config.json": (237, "2d171e0b4de9e8064a80bd6a4e3b50e419d32dff0bc2b1a84581bfda941e9347"),
    "generation_config.json": (168, "cb53cc295b30798eca63e152db641fd89ef51bc06908fb1d99327d1a90998906"),
    "config.json": (3_408, "3fd9a94bfee93cfed66adb442b2913a5d5e63e38f86b3abd17476aa395ce4ef6"),
    "params.json": (3_908, "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"),
    "preprocessor_config.json": (424, "68d5667bc45bbb31d39b02bd73f6a566e16876c082246c10c9dda89b66da125e"),
}
#: what a start needs from tokenizer/ (the rest is for people and for the Vision reader)
TOKENIZER_NEEDED = ("tekken.json", "tokenizer.json", "chat_template.jinja", "generation_config.json")

BUILD_ABOUT = {
    "Ultra": "the full-quality build (47.22 GiB): the experts keep their 4.25-bit MXFP4; best quality, needs about 47 GiB of video memory + RAM together for full speed",
    "Compact": "the small build (35.53 GiB): part of the experts are re-coded to 3 and 2 bits; fits a PC with 40 GiB of video memory + RAM together at close to Ultra's quality",
    "CHiPS-Ultra": "Kujirachan CHiPS-Abliterated Ultra (47.22 GiB): abliterated Strata pack (62 trunk tensors edited, MXFP4 experts untouched, exact same size as Ultra); shares official DMTP5, Vision, and tokenizer",
    "CHiPS-Compact": "Kujirachan CHiPS-Abliterated Compact (35.53 GiB): abliterated compact Strata pack (62 trunk tensors edited, exact same size as Compact); shares official DMTP5, Vision, and tokenizer",
}
BUILD_CREDIT = {
    "Ultra": "Strata quantization of Mistral AI's NemoChonk-Nano-95B-A7B",
    "Compact": "Strata quantization of Mistral AI's NemoChonk-Nano-95B-A7B",
    "CHiPS-Ultra": "Kujirachan CHiPS-Abliterated",
    "CHiPS-Compact": "Kujirachan CHiPS-Abliterated",
}

# ---- GSQ-RCO GGUF builds (official ISTA-DASLab non-uniform GGUFs; unified ncx runtime) ----
#: Published at ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF @ 113bcf6123ac (URL pinned in data/nemochonk-sources.json).
GSQRCO_RELEASED = True
GSQRCO_SOURCE_BASE = ""
GSQRCO_REPO = "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
GSQRCO_REVISION = "113bcf6123acaa456a3cba0e9427f029387358e4"
GSQRCO_SHOW_ENV = "STRATA_NEMOCHONK_GSQRCO_SHOW"
GSQRCO_SOURCE_ENV = "STRATA_NEMOCHONK_GSQRCO_SOURCE"
#: Recommended GGUFs for NemoChonk, ordered smartest (IQ3_S, 99.9%) -> smallest (IQ2_XXS, 26.21 GiB).
GSQRCO_BUILDS = (
    "GSQ-RCO-IQ3_S",
    "GSQ-RCO-IQ3_XXS",
    "GSQ-RCO-IQ2_S",
    "GSQ-RCO-IQ2_XS",
    "GSQ-RCO-IQ2_XXS",
)
GSQRCO_SMARTEST_BUILD = "GSQ-RCO-IQ3_S"
GSQRCO_SMALLEST_BUILD = "GSQ-RCO-IQ2_XXS"
GSQRCO_MODEL_FILES = {
    "GSQ-RCO-IQ3_S": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf",
    "GSQ-RCO-IQ3_XXS": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf",
    "GSQ-RCO-IQ2_S": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
    "GSQ-RCO-IQ2_XS": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf",
    "GSQ-RCO-IQ2_XXS": "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf",
}
#: Exact verified byte sizes & SHA-256 hashes from ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF @ 113bcf6123ac.
GSQRCO_FILES = {
    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf": (39_965_122_144, "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409"),
    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf": (37_009_231_456, "2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276"),
    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf": (34_051_706_464, "b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d"),
    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf": (31_086_095_968, "4ad38de37c7f537aa6ee4d23699a890f2b1fd05d9c91f53325353e8ebc15997a"),
    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf": (28_141_301_344, "b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906"),
}
#: Backward-compatible aliases (old staging names & gsq/rco shorthands -> canonical official ISTA-DASLab build ID; bare IQ* stays in COMMUNITY_SIZES).
GSQRCO_ALIASES = {
    "gsq-3.25": "GSQ-RCO-IQ3_S",
    "gsq-rco-3.25": "GSQ-RCO-IQ3_S",
    "gsq-iq3_s": "GSQ-RCO-IQ3_S",
    "rco-iq3_s": "GSQ-RCO-IQ3_S",
    "gsq-3.0": "GSQ-RCO-IQ3_XXS",
    "gsq-3.00": "GSQ-RCO-IQ3_XXS",
    "gsq-rco-3.0": "GSQ-RCO-IQ3_XXS",
    "gsq-rco-3.00": "GSQ-RCO-IQ3_XXS",
    "gsq-iq3_xxs": "GSQ-RCO-IQ3_XXS",
    "rco-iq3_xxs": "GSQ-RCO-IQ3_XXS",
    "gsq-2.75": "GSQ-RCO-IQ2_S",
    "gsq-rco-2.75": "GSQ-RCO-IQ2_S",
    "gsq-iq2_s": "GSQ-RCO-IQ2_S",
    "rco-iq2_s": "GSQ-RCO-IQ2_S",
    "gsq-2.5": "GSQ-RCO-IQ2_XS",
    "gsq-2.50": "GSQ-RCO-IQ2_XS",
    "gsq-rco-2.5": "GSQ-RCO-IQ2_XS",
    "gsq-rco-2.50": "GSQ-RCO-IQ2_XS",
    "gsq-iq2_xs": "GSQ-RCO-IQ2_XS",
    "rco-iq2_xs": "GSQ-RCO-IQ2_XS",
    "gsq-2.25": "GSQ-RCO-IQ2_XXS",
    "gsq-rco-2.25": "GSQ-RCO-IQ2_XXS",
    "gsq-iq2_xxs": "GSQ-RCO-IQ2_XXS",
    "rco-iq2_xxs": "GSQ-RCO-IQ2_XXS",
}
#: Verified GGUF header memory breakdown (GiB): compact trunk in VRAM, BF16 token_embd in host RAM, routed MoE experts.
GSQRCO_LAYOUT = {
    "GSQ-RCO-IQ3_S": {"trunk_gib": 2.56, "embd_ram_gib": 1.50, "experts_gib": 33.16},
    "GSQ-RCO-IQ3_XXS": {"trunk_gib": 2.48, "embd_ram_gib": 1.50, "experts_gib": 30.49},
    "GSQ-RCO-IQ2_S": {"trunk_gib": 2.36, "embd_ram_gib": 1.50, "experts_gib": 27.86},
    "GSQ-RCO-IQ2_XS": {"trunk_gib": 2.20, "embd_ram_gib": 1.50, "experts_gib": 25.25},
    "GSQ-RCO-IQ2_XXS": {"trunk_gib": 2.18, "embd_ram_gib": 1.50, "experts_gib": 22.54},
}
GSQRCO_BUILD_ABOUT = {
    "GSQ-RCO-IQ3_S": "Recommended GGUF (Smartest, 37.22 GiB): 99.9% base quality; compact 2.56 GiB trunk + 1.50 GiB RAM embeddings + 33.16 GiB MoE; shares official DMTP5 & Vision",
    "GSQ-RCO-IQ3_XXS": "Recommended GGUF (Near-lossless, 34.47 GiB): 99.8% base quality; compact 2.48 GiB trunk + 1.50 GiB RAM embeddings + 30.49 GiB MoE; high VRAM residency on 24–32 GB cards",
    "GSQ-RCO-IQ2_S": "Recommended GGUF (Balanced, 31.71 GiB): 98.7% base quality; compact 2.36 GiB trunk + 1.50 GiB RAM embeddings + 27.86 GiB MoE; ~95% in VRAM on 32 GB cards",
    "GSQ-RCO-IQ2_XS": "Recommended GGUF (Compact, 28.95 GiB): 95.0% base quality; compact 2.20 GiB trunk + 1.50 GiB RAM embeddings + 25.25 GiB MoE; fits 100% in VRAM on 32 GB cards",
    "GSQ-RCO-IQ2_XXS": "Recommended GGUF (Smallest, 26.21 GiB): 95.8% base quality; compact 2.18 GiB trunk + 1.50 GiB RAM embeddings + 22.54 GiB MoE; fits 32 GB VRAM easily & high 24 GB residency",
}
GSQRCO_BUILD_CREDIT = {
    b: "ISTA-DASLab GSQ-RCO"
    for b in GSQRCO_BUILDS
}
BUILD_CREDIT.update(GSQRCO_BUILD_CREDIT)
GSQRCO_VISION_GPU_MIN_GIB = 40.0    # match VISION_GPU_MIN_GIB (40 GiB): Vision defaults CPU (0 VRAM) on <=32 GB discrete cards to eliminate pool-mode GPU vision OOMs & maximize hot experts; >=40 GB workstation & UMA default GPU
ALL_BUILDS = GSQRCO_BUILDS + BUILDS
ALL_MODEL_FILES = {**GSQRCO_MODEL_FILES, **MODEL_FILES}
ALL_FILES = {**GSQRCO_FILES, **FILES}
ALL_BUILD_ABOUT = {**GSQRCO_BUILD_ABOUT, **BUILD_ABOUT}
BUILD_ABOUT.update(GSQRCO_BUILD_ABOUT)
LICENSE_NOTE = "Mistral 5 Ecosystem Open-Weight License (the model card of mistralai/NemoChonk-Nano-95B-A7B-Preview)"

# ---- the model's own numbers ----
LAYERS = 72                     # logical sublayers (44 Megatron blocks)
MOE_LAYERS = 28
EXPERTS = 512
EXPERTS_PER_TOKEN = 10
VOCAB = 262_144
SPECIAL_TOKENS = 1000           # ids 0..999 are control tokens; byte-level BPE ranks start at 1000
#: KV: the 8 DSA layers keep 640 bytes per token each in FP8 (K 256 + V 256 + indexer key 128): 5120 B/token.  The 32 GDP layers keep a fixed state per conversation slot (12.00 MiB state + 3.09 MiB conv, BF16).
KV_BYTES_PER_TOKEN = 5120
GDP_STATE_MIB_PER_SLOT = 15.09
DEFAULT_CONTEXT = 131_072
MAX_CONTEXT = 1_048_576
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
PARALLEL_CHOICES = (1,)
PARALLEL_MAX = 1                # the PR engine has no slot flag: one request at a time until the engine batches (then raise this and fit.ENGINE_FLAGS["slots"])
DEFAULT_PARALLEL = 1

# ---- Tekken v15 control tokens, from the model's own tekken.json ----
BOS_ID, EOS_ID, PAD_ID, UNK_ID = 1, 2, 11, 0
INST_ID, INST_END_ID = 3, 4
AVAILABLE_TOOLS_ID, AVAILABLE_TOOLS_END_ID = 5, 6
TOOL_RESULTS_ID, TOOL_RESULTS_END_ID = 7, 8
TOOL_CALLS_ID = 9
IMG_ID, IMG_BREAK_ID, IMG_END_ID = 10, 12, 13
SYSTEM_PROMPT_ID, SYSTEM_PROMPT_END_ID = 17, 18
ARGS_ID, CALL_ID_ID = 32, 33
THINK_ID, THINK_END_ID = 34, 35
MODEL_SETTINGS_ID, MODEL_SETTINGS_END_ID = 36, 37
TOKEN_TEXTS = {
    1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]",
    10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]",
    36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]",
}
END_TEXTS = ("</s>",)

# ---- sampling and reasoning (the model card's contract: temperature 1.0, top_p 1.0, min_p 0.005; no repetition penalty, ever) ----
SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": 0, "repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0}
#: the three levels the template knows (tekken.json model_settings_builder: low / high / max, default high, `none` leaves the block out)
REASONING_LEVELS = ("low", "high", "max")
DEFAULT_REASONING = "high"
REASONING_ALIASES = {"none": None, "off": None, "false": None, "disabled": None, "no": None, "minimal": "low", "low": "low", "medium": "high", "med": "high", "high": "high", "on": "high",
                     "true": "high", "xhigh": "max", "max": "max", "maximum": "max"}
#: `--script-filter off|auto|strict` of the engine (Tekken script guard); auto is the family default
SCRIPT_FILTERS = ("off", "auto", "strict")
DEFAULT_SCRIPT_FILTER = "auto"
#: `--tier auto|vram|hybrid|nvme` of the engine
TIERS = ("auto", "vram", "hybrid", "nvme")
TIER_ABOUT = {"auto": "Strata chooses from your video memory, RAM and disk", "vram": "everything in video memory", "hybrid": "the hot experts in video memory, the rest in RAM",
              "nvme": "hot experts in video memory, a warm part in RAM, the rest read from the SSD (slow)"}
KV_FORMATS = ("bf16", "q8_0", "q4_0")        # what strata-nemochonk --kv takes (PR #10138 engine, nc_main.cpp); the pack ABI's fp8 / k8v4 are not parsed by it
DEFAULT_KV = "bf16"
BACKENDS = ("cuda", "hip", "metal", "sycl")
#: The Metal engine (nc/metal 0048114509, frozen): its own program `strata-nemochonk-metal` (`--version` says "strata-nemochonk-metal <version>", which shape_engine's check accepts: it starts with
#: strata-nemochonk), the kernel library nc_kernels.metallib beside it.  It speaks serve's `--serve` line protocol only (INFO ... backend=metal, READY <ctx> stop, GEN / STOP / QUIT; no HTTP --port), reads
#: NO pictures (no --mmproj, no image= key), has no logprobs; one memory pool (a Mac's unified memory).  Since sp/metal (12-19) its --serve drafts with the DMTP5 shard when it is given
#: `--spec-pack DMTP5.strata` (greedy, the answer is the plain answer; it backs off to plain decoding when drafting loses).  Its flags: nemochonk_fit.METAL_ENGINE_FLAGS.
METAL_EXE = "strata-nemochonk-metal"
METAL_NO_PICTURES_WORDS = "pictures are not on the Mac yet"
METAL_NO_DRAFTING_WORDS = "drafting is off (--mtp on turns it on; it needs the 1 GiB DMTP5 file)"
METAL_DRAFTING_WORDS = "drafting (DMTP5) is on: the 1 GiB DMTP5 file drafts, the answers stay the same (--mtp off turns it off)"
#: THE switch (coordinator, 2026-12-18): which engine backends this release SHIPS a package for, per platform row of the feed.  Control, the launcher, setup, the model table (strata_mcp.py) and the app's fit
#: offer NemoChonk on a computer only where its backend is True here; anywhere else the model is listed as "no engine here yet", never recommended, never downloaded.  rc0235 flips a value from the frozen
#: notes (one edit); STRATA_NEMOCHONK_BACKENDS=all (or a list: cuda,hip) lifts it for a developer's run and for tests.
#: The ship set planned for 0.2.35 (rc0235 flips the values from the frozen notes; today only NVIDIA on windows / linux x86_64 is True):
#:   windows-x86_64: cuda, hip        linux-x86_64: cuda, hip        linux-aarch64: cuda (DGX Spark)        macos-arm64: metal (no pictures: nemochonk_family.METAL_NO_PICTURES_WORDS)
#: sycl (Intel Arc) is False on EVERY row in 0.2.35 and says SYCL_LATER_WORDS.
SHIPPED_BACKENDS = {
    "windows-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False},       # 0.2.35: AMD (HIP, RDNA2-4 + Strix Halo) and Intel Arc B70 (SYCL, ncsy engine); each is still offered only where the feed has the engine row
    "linux-x86_64": {"cuda": True, "hip": True, "sycl": False, "metal": False},        # 0.2.35: AMD (HIP) when the feed has the Linux row (engine_offered); Intel Arc on Linux is a later version
    "linux-aarch64": {"cuda": True, "hip": False, "sycl": False, "metal": False},      # DGX Spark (0.2.35: the GB10 row, golden-checked on the release build)
    "macos-arm64": {"cuda": False, "hip": False, "sycl": False, "metal": True},        # 0.2.35: Apple Silicon (Metal 4 kernels: macOS METAL_MIN_MACOS or newer)
}
BACKENDS_ENV = "STRATA_NEMOCHONK_BACKENDS"
#: The Metal kernel library is Metal 4 (AIR v28): it loads on macOS 26 and later; 27 is the oldest release that was tested (27.3, 27.4).  An older Mac is not offered NemoChonk.
METAL_MIN_MACOS = 27
#: What a Mac can give the Metal engine (rc0235 measurement, m1002 M5 Max 128 GiB / m1001 M4 32 GiB, 12-19): Metal's recommendedMaxWorkingSetSize is 0.78 to 0.84 of the RAM and the engine's whole pack (Ultra 47.2 GiB,
#: Compact 35.5 GiB) plus the drafter, KV and scratch (peak 54 to 57 GiB for Ultra, 42 to 45 GiB for Compact) has to sit under it; the engine maps each pack section as ONE Metal buffer (Ultra's expert section is
#: 42.2 GiB, Compact's 30.7 GiB) and maxBufferLength is 0.585 to 0.63 of the RAM.  So a Mac's pool is at most this fraction of its RAM less this headroom: Ultra from 96 GB, Compact from 64 GB.
METAL_WORKING_SET_FRACTION = 0.75
METAL_HEADROOM_GIB = 3.0
NOT_SHIPPED_WORDS = ("NemoChonk-Nano-95B-A7B has no engine for {backend} on {platform} in this release yet; it is coming in a later version. "
                     "It runs on an NVIDIA or AMD card (Windows or Linux), an Intel Arc B70 (Windows), a DGX Spark or an Apple Silicon Mac.")


def platform_key(platform: str | None = None, machine: str | None = None) -> str:
    """The feed row of this computer: windows-x86_64, linux-x86_64, linux-aarch64, macos-arm64 (anything else: its own words, never shipped)."""
    import platform as _platform
    import sys as _sys
    plat = str(platform or _sys.platform).lower()
    arch = str(machine or _platform.machine() or "").lower()
    cpu = "aarch64" if arch in ("aarch64", "arm64") else "x86_64" if arch in ("amd64", "x86_64", "x64", "") else arch
    if plat.startswith("win"):
        return f"windows-{cpu}"
    if plat == "darwin" or plat.startswith("mac"):
        return "macos-arm64" if cpu == "aarch64" else f"macos-{cpu}"
    return f"linux-{cpu}"


def backend_shipped(backend: str | None, platform: str | None = None, machine: str | None = None, env: dict | None = None) -> bool:
    """Does this release ship a NemoChonk engine package for `backend` (cuda | hip | sycl | metal) on this platform row."""
    word = str((os.environ if env is None else env).get(BACKENDS_ENV) or "").strip().lower()
    if word == "all":
        return True
    b = str(backend or "cuda").strip().lower()
    if word:
        return b in [x.strip() for x in word.split(",")]
    if not bool(SHIPPED_BACKENDS.get(platform_key(platform, machine), {}).get(b, False)):
        return False
    if b == "metal" and platform is None:
        return macos_major() >= METAL_MIN_MACOS               # this computer: an older macOS cannot load the Metal 4 kernels
    return True


def macos_major() -> int:
    """The major version of the macOS this process runs on (0 when it is not a Mac or the version is unreadable)."""
    import platform as _platform
    try:
        return int(str(_platform.mac_ver()[0] or "0").split(".")[0] or 0)
    except ValueError:
        return 0


NO_FEED_ROW_WORDS = "NemoChonk-Nano-95B-A7B has no engine for this computer in the update feed yet."


def feed_has_engine(feed, backend: str | None, platform: str | None = None, machine: str | None = None) -> bool | None:
    """Does a loaded feed carry a `strata-nemochonk` engine row (feed member shape_engines, shape "nemochonk") for this platform and backend.  None when no feed is loaded (the static switch and a locally
    installed engine decide); True / False when one is.  Never raises."""
    if feed is None:
        return None
    try:
        row = platform_key(platform, machine)
        want = str(backend or "cuda").strip().lower()
        return any(str(getattr(p, "shape", "")) == SHAPE and str(getattr(p, "platform", "")) == row and str(getattr(p, "backend", "")).lower() == want
                   for p in (getattr(feed, "shape_engines", None) or ()))
    except Exception:                                    # noqa: BLE001 - a feed this reads wrongly is no feed
        return None


def engine_offered(backend: str | None, feed=None, platform: str | None = None, machine: str | None = None, env: dict | None = None) -> bool:
    """THE owner rule: a NemoChonk model is offered only where this release ships a strata-nemochonk engine for the computer's OS and backend (no row = no offer): the static switch
    (SHIPPED_BACKENDS) AND, when a feed is loaded, an engine row of that feed for this platform and backend.  A developer's STRATA_NEMOCHONK_BACKENDS lifts the feed check too."""
    if not backend_shipped(backend, platform, machine, env):
        return False
    if str((os.environ if env is None else env).get(BACKENDS_ENV) or "").strip():
        return True
    return feed_has_engine(feed, backend, platform, machine) is not False


def not_offered_words(backend: str | None, feed=None, platform: str | None = None, machine: str | None = None, env: dict | None = None) -> str | None:
    """The plain reason a NemoChonk row is not offered on this backend, None when it is offered."""
    if engine_offered(backend, feed, platform, machine, env):
        return None
    return not_shipped_words(backend, platform, machine) if not backend_shipped(backend, platform, machine, env) else NO_FEED_ROW_WORDS


def shipped_backends(platform: str | None = None, machine: str | None = None, env: dict | None = None) -> tuple[str, ...]:
    return tuple(b for b in BACKENDS if backend_shipped(b, platform, machine, env))


#: Intel Arc (sycl) ships in 0.2.35 on Windows only (the ncsy engine has --serve since sp/sycl 1395958227; the B70); every other row says False and the reason is this one sentence, in the launcher, setup, the model
#: table's row (backend_words / offered_note, so the app too) and the installer's refusal.  STRATA_NEMOCHONK_BACKENDS=sycl stays the only developer's way in.
SYCL_LATER_WORDS = "Coming in a later version."


def not_shipped_words(backend: str | None, platform: str | None = None, machine: str | None = None) -> str:
    if str(backend or "").lower() == "sycl":
        return SYCL_LATER_WORDS
    names = {"cuda": "an NVIDIA card", "hip": "an AMD card", "sycl": "an Intel Arc card", "metal": "a Mac"}
    return NOT_SHIPPED_WORDS.format(backend=names.get(str(backend or "cuda"), str(backend)), platform=platform_key(platform, machine))
#: DMTP-5 drafting (the 1.00 GiB DMTP5 shard) is OFF by default: the release decision of 2026-12-18 21:15 (coordinator): drafting is net slower on every measured device (RTX PRO 6000 131.6 -> 109.6 tok/s,
#: RTX 3060 27.1 -> 14.0).  So the shard is not downloaded, not counted in the memory plan and no `--mtp` flag is written, until the person opts in (`--mtp on`, the launcher / app setting); then setup fetches the
#: shard and ncx gets `--dmtp5 FILE` (nemochonk_fit.PACK_ENGINE_FLAGS; a community GGUF takes the PR engine's `--mtp 1 --mtp-dir FILE`).  Since 0.2.35.1 the rule below (default_dmtp5: the drafting cards, draft_arch) turns it on where it helps.
DEFAULT_DMTP5 = False
#: The Mac (Metal engine) is the exception, ON by default (rc0235 lead, 12-19): sp/metal's DMTP5 drafting inside --serve is net positive on the M5 Max (serve Compact 66-68 -> 73-79.5 tok/s, Ultra +11-17 %),
#: greedy and lossless, and it backs off to plain decoding when it loses.  A Mac install fetches the shard and the start gets `--spec-pack FILE` (nemochonk_fit.METAL_ENGINE_FLAGS); `--mtp off` leaves it out.
DEFAULT_DMTP5_METAL = True
#: 0.2.35.1 (owner, 12-19 after the 0.2.35 publish; rule narrowed by the coordinator 15:3x from live-qa-lin's runs on the live engines): drafting is ON by default only on the cards whose engine
#: arch table drafts with the DMTP-5 chain (ncx_arch.hpp `spec_mtp = true`): BW_BIG (sm_120 with 160 SMs or more: RTX 5090, RTX PRO 6000 Blackwell) and RDNA4 (gfx1200 / gfx1201: R9700, RX 9070 /
#: 9060), discrete, and only when the plan keeps DRAFT_MIN_RESIDENT (40 %) of the experts in video memory (ncx serve turns speculative decoding off below that, ncx_main.cu g_serve_spec).  Measured
#: there on the final 0.2.35 engines, greedy and lossless (the same tokens at temperature 0): RTX PRO 6000 +16 %, RTX 5090 +11-18 %, R9700 +15-20 %.  Everywhere else a loaded DMTP-5 never drafts
#: (Ampere / Ada / BW_SMALL / GB10 / RDNA3 / RDNA3.5 / RDNA2: spec_mtp false; the 3090 OOMed with it) - so OFF, and an explicit `--mtp on` there is said plainly and the shard is not loaded
#: (DRAFT_NOT_ON_THIS_CARD_WORDS): no download, no video memory, no crash.  Strix Halo (RDNA3.5, measured +4 %) and DGX Spark (GB10) are off; Intel Arc (sycl, no drafter) is off and never
#: downloads the shard; the Mac is unchanged (on).  `--mtp off` and the person's saved Off always win.  DEFAULT_DMTP5 above stays False: it is the answer when the card is not known, and the
#: app's mirror of it (app/host NEMOCHONK_DEFAULT_DMTP5) shows a config without the key as off, which is what it runs (serve makes --dmtp5 from the key only).
DRAFT_DEFAULT_BACKENDS = ("cuda", "hip", "sycl")
DRAFT_ARCHES = ("bw_big", "bw_small", "ada", "ampere", "volta", "gb10", "rdna4", "rdna3", "rdna35", "sycl")     # classes with Fast Partial-MTP DMTP-5 support
#: 0.2.36: Fast Partial-MTP (0.31-0.34 GiB VRAM) is ON by default across all verified winning classes (BW_BIG, BW_SMALL 16 GB+, Ada 24 GB+, Ampere 24 GB+, Volta 16 GB+, GB10 DGX Spark, RDNA4, RDNA3 20 GB+, RDNA3.5 Strix Halo, Intel Arc B70 SYCL, and Metal Mac); explicit --mtp off/on always wins.
DRAFT_DEFAULT_ARCHES = ("bw_big", "bw_small", "ada", "ampere", "volta", "gb10", "rdna4", "rdna3", "rdna35", "sycl")
DRAFT_DEFAULT_MIN_VRAM_GIB = {
    "bw_big": 15.0,
    "bw_small": 15.0,   # 16 GB+ Blackwell (RTX 5080 / 5070 Ti / 5060 Ti 16G)
    "ada": 23.0,        # 24 GB+ Ada (RTX 4090 / RTX 6000 Ada)
    "ampere": 23.0,     # 24 GB+ Ampere (RTX 3090 / A6000)
    "volta": 15.0,      # 16 GB+ Volta (V100 / Quadro GV100)
    "gb10": 0.0,        # DGX Spark unified pool
    "rdna4": 15.0,      # R9700 / RX 9070 XT 16 GB+
    "rdna3": 19.0,      # RX 7900 XT 20 GB / 7900 XTX 24 GB
    "rdna35": 0.0,      # Strix Halo unified pool
    "sycl": 15.0,       # Intel Arc Pro B70 (ncsy Fast Partial-MTP)
}
DRAFT_BW_BIG_MIN_SMS = 160                       # ncx_arch.hpp classify_arch: sm_120 with >= 160 SMs is BW_BIG
DRAFT_BW_BIG_NAMES = ("rtx 5090", "rtx pro 6000")   # the GB202 cards (170 / 188 SMs): nvidia-smi gives no SM count, the name does
DRAFT_MIN_RESIDENT = 0.40                        # legacy plain-start speculative vision hold threshold
#: the video memory a drafting start keeps free beside the engine's own plan: Fast Partial-MTP (0.31-0.34 GiB) -> 0.35 GiB, and when pictures are read on the card, 1.9 GiB.
DRAFT_HOLD_DMTP5_GIB = 0.35
DRAFT_HOLD_VISION_GIB = 1.9
#: what a start says when drafting would be on by default but the shard is not on the disk (a model installed by 0.2.35, before drafting was a default): it starts plain, never fails
DRAFT_NOT_DOWNLOADED_WORDS = ("Drafting: off for this start - this model was set up before drafting was on by default on this card; "
                              "`strata launch --mtp on` (or installing the model again) turns it on and downloads the 1 GiB drafter file once if it is not there.")
#: what `--mtp on` says on a card whose engine does not draft with DMTP-5 (the shard is not downloaded or loaded)
DRAFT_NOT_ON_THIS_CARD_WORDS = ("Drafting: off - this graphics card does not draft with DMTP-5 (supported on NVIDIA Volta / Ampere / Ada / Blackwell / DGX Spark, "
                                "AMD RDNA 3 / RDNA 4 / Strix Halo, Intel Arc B70 and Apple Silicon), so the 1 GiB drafter file is not loaded.")


def _arch_number(card: dict) -> int:
    raw = str(card.get("arch") or card.get("compute_cap") or card.get("cc") or "").strip().lower()
    if raw.startswith("sm_"):
        raw = raw[3:]
    try:
        return int(round(float(raw) * 10)) if "." in raw else int(raw)
    except ValueError:
        return 0


def _card_vram(card: dict | None) -> float | None:
    if not isinstance(card, dict):
        return None
    for k in ("vram_gb", "vram_gib", "memory_gb", "gb"):
        v = card.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


def draft_arch(card: dict | None, backend: str | None = None) -> str | None:
    """The engine's drafting class of one card ("bw_big", "bw_small", "ada", "ampere", "gb10", "rdna4", "rdna3", "rdna35", "sycl"), or None for a card whose engine does not draft with DMTP-5."""
    if not isinstance(card, dict):
        return None
    b = str(backend or "").strip().lower()
    vendor = str(card.get("vendor") or "").lower()
    name = str(card.get("name") or "").lower()
    text = " ".join(str(card.get(k) or "") for k in ("arch", "gfx", "gpu_arch", "name")).lower()
    if b == "sycl" or vendor == "intel" or "intel" in name or "arc " in name or "bmg" in text:
        if vendor in ("nvidia", "amd") or "nvidia" in name or "geforce" in name or "radeon" in name or "gfx" in text:
            return None
        return "sycl"
    if b in ("hip", "rocm") or vendor == "amd" or "gfx" in text or "radeon" in name:
        if "gfx1200" in text or "gfx1201" in text or any(n in name for n in ("rx 9070", "rx 9060", "r9700", "ai pro r9700")):
            return "rdna4"
        if "gfx1151" in text or any(n in name for n in ("strix halo", "8060s", "8050s")):
            return "rdna35"
        if any(g in text for g in ("gfx1100", "gfx1101", "gfx1102")) or any(n in name for n in ("rx 7900", "rx 7800", "rx 7700", "rx 7600", "w7900", "w7800")):
            return "rdna3"
        return None
    if b not in ("", "cuda") or vendor not in ("", "nvidia"):
        return None
    cc = _arch_number(card)
    if cc == 121 or "gb10" in name or "dgx spark" in name:
        return "gb10"
    if card.get("uma") or card.get("unified_gb") or card.get("integrated"):
        return None
    if cc == 120 or (cc == 0 and any(n in name for n in ("rtx 50", "rtx pro 6000", "rtx pro 5000", "rtx pro 4500", "rtx pro 4000"))):
        sms = card.get("sm_count") or card.get("multiprocessors") or card.get("sms")
        try:
            if sms:
                return "bw_big" if int(sms) >= DRAFT_BW_BIG_MIN_SMS else "bw_small"
        except (TypeError, ValueError):
            pass
        if "laptop" in name or "mobile" in name or ("max-q" in name and "pro 6000" not in name):
            return "bw_small"
        return "bw_big" if any(n in name for n in DRAFT_BW_BIG_NAMES) else "bw_small"
    if cc == 89 or (cc == 0 and any(n in name for n in ("rtx 40", "6000 ada", "5000 ada", "4500 ada", "4000 ada", "l40", "l4 "))):
        return "ada"
    if cc in (80, 86) or (cc == 0 and any(n in name for n in ("rtx 30", "a6000", "a5000", "a4500", "a4000", "a100", "a40", "a10"))):
        return "ampere"
    if cc == 70 or (cc == 0 and any(n in name for n in ("v100", "gv100", "titan v"))):
        return "volta"
    return None


def default_dmtp5(backend: str | None = None, card: dict | None = None, unified: bool = False, resident: float | None = None, vram_gib: float | None = None) -> bool:
    """The drafting default of a start (nothing said, or `auto`): ON for Metal Mac and all verified Fast Partial-MTP winning classes (bw_big, bw_small 16 GB+, ada 24 GB+, ampere 24 GB+,
    gb10 DGX Spark, rdna4 16 GB+, rdna3 20 GB+, rdna35 Strix Halo, sycl Arc Pro B70); OFF for smaller/untested cards or unknown discrete cards."""
    b = str(backend or "").strip().lower()
    if b == "metal":
        return DEFAULT_DMTP5_METAL
    if b == "rocm":
        b = "hip"
    if b not in DRAFT_DEFAULT_BACKENDS:
        return DEFAULT_DMTP5
    if unified and card is None:
        return b in ("cuda", "hip")
    arch = draft_arch(card, b)
    if arch not in DRAFT_DEFAULT_ARCHES:
        return DEFAULT_DMTP5
    min_vram = DRAFT_DEFAULT_MIN_VRAM_GIB.get(arch, 0.0)
    card_vram = float(vram_gib) if vram_gib is not None else _card_vram(card)
    if not unified and min_vram > 0.0 and card_vram is not None and card_vram < min_vram:
        return DEFAULT_DMTP5
    return True


def drafting_hold_gib(vision_on_gpu: bool = False) -> float:
    """The video memory a drafting start keeps free beside the engine's plan (DRAFT_HOLD_*): DMTP-5's, and the picture reader's when pictures are read on the card."""
    return DRAFT_HOLD_DMTP5_GIB + (DRAFT_HOLD_VISION_GIB if vision_on_gpu else 0.0)


# ---- the memory the person's "Computer use" choice keeps free (owner rule 2026-12-19 03:40, the same rule as Qwen4: qwen4_family.RAM_RESERVE_* / VRAM_RESERVE_WORK_MIB) ----
#: "Full performance" (the default): ALL video memory goes to experts (the engine keeps its own small driver margin, ENGINE_VRAM_MARGIN_GIB), the rest of the experts are pinned in RAM and the system keeps
#: RAM_RESERVE_SYSTEM_MIB.  "Leave room for my work": a fifth of the RAM stays free (RAM_KEEP_MIN_GIB to RAM_KEEP_MAX_GIB, as the app's ramKeepGib in native-resources.mjs) and NO video memory is held back
#: (VRAM_RESERVE_WORK_MIB = 0).  Video memory is held back ONLY by the person's own "GPU memory for other apps" number (`vram_reserve_mib`).  The person's own RAM reserve (STRATA_RAM_KEEP_GIB) wins over
#: both profiles.  app/host/server/nemochonk.mjs mirrors the numbers (the host test parses this file and pins them).
RAM_RESERVE_SYSTEM_MIB = 2048
RAM_RESERVE_WORK_FRACTION = 0.2
RAM_KEEP_MIN_GIB = 5
RAM_KEEP_MAX_GIB = 8
VRAM_RESERVE_WORK_MIB = 1536
VRAM_RESERVE_WORK_LARGE_MIB = 1024
RAM_KEEP_ENV = "STRATA_RAM_KEEP_GIB"                   # the person's own RAM reserve (GiB; the app's work profile writes its number here too)
RESOURCE_PROFILE_KEY = "ui_resource_profile"           # the run config's Computer use choice: "work" | "performance"
RAM_PROFILES = ("performance", "work")
DEFAULT_RESOURCE_PROFILE = "performance"               # no choice written (a Terminal start): Full performance
ENGINE_VRAM_MARGIN_GIB = 0.375                         # ncx NCX_RESERVE_GIB (ncx_arch.hpp reserve_gib): the only video memory the engine keeps free of experts; not ours to add to
IDLE_OS_USE_GIB = 3.0                                  # the RAM a PC uses with nothing running: the guess of the free RAM when it cannot be read
VRAM_CAP_MIN_GIB = 1.0                                 # a "GPU memory for other apps" number that would leave less than this on the card is not passed (the engine would have no room to start)


def resource_profile(value) -> str:
    """"performance" or "work": the word of a run config; anything else (none written) is DEFAULT_RESOURCE_PROFILE."""
    w = str(value or "").strip().lower()
    return w if w in RAM_PROFILES else DEFAULT_RESOURCE_PROFILE


def vram_reserve_mib(profile=None, vram_gib: float | None = None, user_mib: float | None = None, *,
                     headless: bool = False, unified: bool = False) -> int:
    """Display-aware VRAM reserve (MiB) for NemoChonk (#10666): explicit user_mib wins; 'work' holds back
    1536 MiB on <= 16 GB display GPUs (1024 MiB above 16 GB); 'performance', headless, and unified hold 0."""
    if user_mib is not None:
        try:
            u = float(user_mib)
            if u > 0:
                return int(round(u))
        except (TypeError, ValueError):
            pass
    if resource_profile(profile) != "work" or headless or unified:
        return 0
    if vram_gib is not None and float(vram_gib) > 16.5:
        return VRAM_RESERVE_WORK_LARGE_MIB
    return VRAM_RESERVE_WORK_MIB


def ram_reserve_gib(profile=None, ram_gib=None, user_gib=None) -> float:
    """The RAM (GiB) the system keeps while NemoChonk runs: the person's own reserve (`user_gib`, STRATA_RAM_KEEP_GIB, a number above 0) when set; else 2 GiB for "performance"; else a fifth of the
    physical RAM (`ram_gib`) rounded up, never under RAM_KEEP_MIN_GIB or over RAM_KEEP_MAX_GIB for "work" (the app's ramKeepGib).  0.0 when "work" is asked and the RAM is not known."""
    try:
        if user_gib is not None and float(user_gib) > 0:
            return float(user_gib)
    except (TypeError, ValueError):
        pass
    if resource_profile(profile) == "performance":
        return RAM_RESERVE_SYSTEM_MIB / 1024.0
    try:
        ram = float(ram_gib or 0.0)
    except (TypeError, ValueError):
        ram = 0.0
    if ram <= 0:
        return 0.0
    return float(min(RAM_KEEP_MAX_GIB, max(RAM_KEEP_MIN_GIB, -(-ram * RAM_RESERVE_WORK_FRACTION // 1))))


def free_ram_gib(total_gib, available_gib=None) -> float:
    """The RAM that is free to use now: the live figure when it is known, else the total less what an idle PC uses (IDLE_OS_USE_GIB)."""
    try:
        total = float(total_gib or 0.0)
    except (TypeError, ValueError):
        total = 0.0
    try:
        avail = float(available_gib) if available_gib not in (None, "") else None
    except (TypeError, ValueError):
        avail = None
    if avail is not None and avail > 0:
        return avail
    return max(0.0, total - IDLE_OS_USE_GIB)


def pinned_ram_gib(experts_gib, total_gib, available_gib=None, *, profile=None, user_reserve_gib=None, extra_gib: float = 0.0) -> float:
    """The RAM (GiB) the engine may pin for the experts that do not fit in video memory (ncx `--ram-gib`): the free RAM less the profile's reserve (and `extra_gib`, e.g. the picture reader's weights
    when it runs on the processor), never below 0 and never more than the experts need.  ncx's own default (the free RAM less 20 GiB) is the conservative rule the owner does not want."""
    free = free_ram_gib(total_gib, available_gib)
    keep = ram_reserve_gib(profile, total_gib, user_reserve_gib)
    room = max(0.0, free - keep - float(extra_gib or 0.0))
    need = max(0.0, float(experts_gib or 0.0))
    # Round up to the next 0.01 GiB when room covers it so the last few MiB of experts are not left pageable (#10948).
    need_ceil = math.ceil(need * 100.0 - 1e-9) / 100.0
    if need_ceil <= room + 1e-9:
        return round(need_ceil, 2)
    return round(min(need, room), 2)


def vram_cap_gib(card_gib, reserve_mib=None, hold_gib=0.0):
    """ncx's `--vram-gib` for a card of `card_gib` GiB when the person typed "GPU memory for other apps" (`reserve_mib`, MiB) or a drafting start keeps room (`hold_gib`, drafting_hold_gib): the card
    less both.  None (pass no flag: ALL the card) for neither, or a number that would leave less than VRAM_CAP_MIN_GIB."""
    try:
        card = float(card_gib or 0.0)
        mib = float(reserve_mib) if reserve_mib not in (None, "") else 0.0
        hold = float(hold_gib or 0.0)
    except (TypeError, ValueError):
        return None
    if card <= 0 or (mib <= 0 and hold <= 0):
        return None
    cap = card - max(0.0, mib) / 1024.0 - max(0.0, hold)
    return round(cap, 2) if cap >= VRAM_CAP_MIN_GIB else None
#: Where the Vision shard (the Pixtral picture encoder, 1.62 GiB) runs (0.2.36 policy): discrete cards under VISION_GPU_MIN_GIB (40 GB) read pictures on the processor
#: (saving ~1.6-2.0 GiB VRAM = +700-900 hot experts on 20/24/32 GB cards and eliminating GPU-vision OOMs), while unified-memory PCs (Strix Halo, Mac, DGX Spark) and 40-96 GB workstation cards
#: default to GPU.  A person's own choice (`--vision gpu|cpu`, `--vision-mode gpu|cpu`, config key `nemochonk_vision_device` / `vision_device`, or STRATA_NEMOCHONK_VISION_DEVICE) always wins.
VISION_DEVICES = ("auto", "cpu", "gpu")
VISION_GPU_MIN_GIB = 40.0
VISION_DEVICE_KEY = "nemochonk_vision_device"          # the run config's word: "cpu" | "gpu" (what the plan decided or the person chose; the app reads it)
VISION_RAM_KEY = "nemochonk_vision_ram_gib"            # the RAM the picture reader takes on the processor (0 on the card)
VISION_DEVICE_ENV = "STRATA_NEMOCHONK_VISION_DEVICE"   # cpu | gpu: overrides the plan's choice for a start
DMTP5_CONFIG_KEY = "nemochonk_dmtp5"
VISION_CONFIG_KEY = "nemochonk_vision"


def backend_of(*, hip: bool = False, darwin: bool = False, sycl: bool = False) -> str:
    """The engine backend of this computer: "metal" on a Mac, "sycl" for Intel, "hip" with an AMD card, else "cuda"."""
    return "metal" if darwin else "sycl" if sycl else "hip" if hip else "cuda"


def reasoning_level(value) -> str | None:
    """A client's reasoning word -> "low" | "high" | "max", or None for none/off (no [MODEL_SETTINGS] block).  An unknown word is the default level."""
    if value is None:
        return DEFAULT_REASONING
    if isinstance(value, bool):
        return DEFAULT_REASONING if value else None
    word = str(value).strip().lower()
    if word in REASONING_ALIASES:
        return REASONING_ALIASES[word]
    return DEFAULT_REASONING


def is_chips_build(build: str | None) -> bool:
    """True when `build` names one of Kujirachan's CHiPS-Abliterated `.strata` packs (CHiPS-Ultra, CHiPS-Compact)."""
    return build in CHIPS_BUILDS


def is_chips_file(name: str | os.PathLike | None) -> bool:
    """True when `name` names one of Kujirachan's local CHiPS-Abliterated `.strata` pack files."""
    base = _base(name)
    return base in {f.lower() for f in CHIPS_FILES}


def resolve_build(name: str | None) -> str | None:
    """Resolve canonical build ID (GSQ-RCO-IQ3_S..IQ2_XXS, Ultra, Compact, CHiPS-Ultra, CHiPS-Compact) case-insensitively, including legacy aliases."""
    if not name:
        return None
    s = str(name).strip()
    if s in ALL_BUILDS:
        return s
    low = s.lower()
    for b in ALL_BUILDS:
        if b.lower() == low:
            return b
    if low in GSQRCO_ALIASES:
        return GSQRCO_ALIASES[low]
    if low in ("chips-abliterated-ultra", "kujirachan-ultra"):
        return "CHiPS-Ultra"
    if low in ("chips-abliterated-compact", "kujirachan-compact"):
        return "CHiPS-Compact"
    return build_of_model_name(s)


def is_gsqrco_build(build: str | None) -> bool:
    """True when `build` names one of the 5 official ISTA-DASLab GSQ-RCO GGUF builds."""
    return build in GSQRCO_BUILDS


def is_gsqrco_path(path) -> bool:
    """True when `path` names one of the GSQ-RCO GGUF builds that run on the unified `ncx` runtime."""
    name = _base(path)
    if not name.endswith(".gguf") or name.startswith(("mtp-", "mmproj-")):
        return False
    if name in {f.lower() for f in GSQRCO_MODEL_FILES.values()}:
        return True
    return name.startswith("nemochonk") and "gsq-rco" in name


def is_ncx_model_path(path) -> bool:
    """True for any NemoChonk model loaded by the unified `ncx` / `strata-nemochonk` pack runtime: `.strata` packs (excluding DMTP5/Vision companions) or GSQ-RCO `.gguf` builds."""
    return (is_nemochonk_model_path(path) and not is_companion_path(path)) or is_gsqrco_path(path)


def build_file(build: str = DEFAULT_BUILD) -> str:
    try:
        return ALL_MODEL_FILES[build]
    except KeyError:
        raise KeyError(build) from None


def files_of(build: str | None = None, vision: bool = True, dmtp5: bool = DEFAULT_DMTP5) -> list[str]:
    """The model + companion files one choice needs, in download order: the model (.strata or GSQ-RCO .gguf), the Vision shard and the DMTP5 shard when wanted (`dmtp5`: the start's drafting, default_dmtp5(backend, card) when nothing is said)."""
    b = build or DEFAULT_BUILD
    return [build_file(b)] + ([VISION_FILE] if vision else []) + ([DMTP5_FILE] if dmtp5 else [])


def size_of(name: str) -> int | None:
    got = ALL_FILES.get(name) or TOKENIZER_FILES.get(str(name).rsplit("/", 1)[-1])
    return got[0] if got else None


def sha256_of(name: str) -> str | None:
    got = ALL_FILES.get(name) or TOKENIZER_FILES.get(str(name).rsplit("/", 1)[-1])
    return (got[1] or None) if got else None


def gib_of(name: str) -> float | None:
    s = size_of(name)
    return None if s is None else s / 2 ** 30


def model_key(build: str = DEFAULT_BUILD) -> str:
    """"Ultra" -> the lower-case model id in a config's model_name: nemochonk-ultra; "GSQ-2.75" -> nemochonk-gsq-2.75."""
    return TAG + build.lower()


def build_of_model_name(model_name: str | None) -> str | None:
    """"nemochonk-nano-95b-a7b-compact" -> "Compact"; "nemochonk-chips-ultra" -> "CHiPS-Ultra"; "nemochonk-gsq-rco-iq3_s" -> "GSQ-RCO-IQ3_S"; the bare family name is the default build; None for any other model."""
    low = str(model_name or "").strip().lower()
    if low in (FAMILY, "nemochonk-nano-95b-a7b", "nemochonk-nano-95b-a7b-preview"):
        return DEFAULT_BUILD
    for prefix in ("nemochonk-nano-95b-a7b-preview-", "nemochonk-nano-95b-a7b-", "nemochonk-"):
        if low.startswith(prefix):
            tail = low[len(prefix):]
            if tail in GSQRCO_ALIASES:
                return GSQRCO_ALIASES[tail]
    for b in ALL_BUILDS:
        bl = b.lower()
        if low in (model_key(b), f"nemochonk-nano-95b-a7b-{bl}", f"nemochonk-nano-95b-a7b-preview-{bl}"):
            return b
        if b in CHIPS_BUILDS:
            suffix = bl.removeprefix("chips-")
            if low in (f"nemochonk-chips-abliterated-{suffix}", f"nemochonk-nano-95b-a7b-chips-abliterated-{suffix}"):
                return b
        if b in GSQRCO_BUILDS:
            suffix = bl.removeprefix("gsq-rco-")
            if low in (f"nemochonk-{suffix}", f"nemochonk-gsq-{suffix}", f"nemochonk-nano-95b-a7b-{suffix}", f"nemochonk-nano-95b-a7b-preview-{suffix}"):
                return b
    return None


def build_of_file(path) -> str | None:
    """"…/NemoChonk-Nano-95B-A7B-Compact.strata" -> "Compact"; "…/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf" -> "GSQ-RCO-IQ3_S"."""
    name = _base(path)
    for b, f in ALL_MODEL_FILES.items():
        if name == f.lower():
            return b
    # Backward-compatible staging filename recognition
    for old_suffix, target_b in (("gsq-rco-3.25.gguf", "GSQ-RCO-IQ3_S"), ("gsq-rco-3.0.gguf", "GSQ-RCO-IQ3_XXS"), ("gsq-rco-2.75.gguf", "GSQ-RCO-IQ2_S"), ("gsq-rco-2.5.gguf", "GSQ-RCO-IQ2_XS"), ("gsq-rco-2.25.gguf", "GSQ-RCO-IQ2_XXS")):
        if name.endswith(old_suffix):
            return target_b
    return None


def _base(path) -> str:
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_nemochonk_model_path(path) -> bool:
    """True when a path names a NemoChonk-Nano-95B-A7B `.strata` pack (a build, the DMTP5 shard or the Vision shard)."""
    name = _base(path)
    return name.startswith("nemochonk-nano-95b-a7b") and name.endswith(".strata")


def is_nemochonk_path(path) -> bool:
    """True for anything the engine can load as NemoChonk: one of our `.strata` packs, a NemoChonk GGUF file (not an MTP or mmproj companion), or the original safetensors folder (params.json + tekken.json)."""
    p = Path(str(path))
    name = p.name.lower()
    if is_nemochonk_model_path(name):
        return not is_companion_path(name)
    try:
        if p.is_file() and name.endswith(".gguf"):
            return "nemochonk" in name and not name.startswith(("mtp-", "mmproj-"))
        if p.is_dir() and (p / "params.json").is_file() and (p / "tekken.json").is_file():
            return "nemochonk" in name or "mistral" in name
    except OSError:
        return False
    return False


def is_companion_path(path) -> bool:
    """True for the DMTP5 and Vision shards: they are never a model by themselves."""
    return _base(path) in (DMTP5_FILE.lower(), VISION_FILE.lower())


# ---- download sources (data/nemochonk-sources.json; `released` is the switch) ----

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "nemochonk-sources.json"
SOURCE_ENV = "STRATA_NEMOCHONK_SOURCE"
SHOW_ENV = "STRATA_NEMOCHONK_SHOW"


def sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """The download sources in the order they are tried: the config's "nemochonk_source", the environment's STRATA_NEMOCHONK_SOURCE (a base URL), then the shipped list when `released` is
    true.  Each is {"kind": "http", "base": url, "site": name?, "files": {name: url}?}.  A file nobody lists falls back to base + "/" + name.  Never raises on a bad file."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("nemochonk_source"))
    if env.get(SOURCE_ENV):
        out += _normalise(env[SOURCE_ENV])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("released") is True:
            out += _normalise(data.get("sources"))
    except (OSError, ValueError):
        pass
    return out


def released(shipped: Path | None = None) -> bool:
    """Is the family released: the one switch in data/nemochonk-sources.json (`"released": true`).  Not released: it is listed only when a source is configured by hand, its files are on the disk,
    or STRATA_NEMOCHONK_SHOW=1 (tests)."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("released") is True
    except (OSError, ValueError):
        return False


def shown(env: dict | None = None, cfg: dict | None = None, folder: str | os.PathLike | None = None) -> bool:
    """Should the family be in the model lists: released, or a source by hand, or the show switch, or a pack already in `folder`."""
    env = os.environ if env is None else env
    if released() or sources(env, cfg) or str(env.get(SHOW_ENV) or "").strip() not in ("", "0"):
        return True
    return bool(folder and local_files(folder))


def _normalise(item) -> list[dict]:
    if isinstance(item, str):
        return [{"kind": "http", "base": item.rstrip("/"), "files": {}}] if item.startswith(("http://", "https://", "file://")) else []
    if isinstance(item, dict):
        base = str(item.get("base") or "").rstrip("/")
        files = item.get("files") if isinstance(item.get("files"), dict) else {}
        if base.startswith(("http://", "https://", "file://")) or files:
            out = {"kind": "http", "base": base, "files": files}
            if item.get("site"):
                out["site"] = str(item["site"])
            return [out]
        return []
    if isinstance(item, list):
        return [x for sub in item for x in _normalise(sub)]
    return []


def urls_for(name: str, source: dict) -> list[str]:
    """The URL of one file at one source (a tokenizer file lives under tokenizer/ at the repository; a pack at its root; CHiPS packs map to their upstream Ultra/Compact filenames)."""
    listed = (source.get("files") or {}).get(name)
    if listed:
        return [listed] if isinstance(listed, str) else list(listed)
    base = source.get("base") or ""
    if not base:
        return []
    sub = f"{TOKENIZER_DIR}/" if name in TOKENIZER_FILES else ""
    remote_name = REMOTE_FILENAMES.get(name, name)
    return [f"{base}/{sub}{remote_name}"]


def local_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The pack and GSQ-RCO model files already in `folder` (by name; a size that is not the pinned one is left out): the family is offered for these even with no source."""
    found: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in ALL_FILES.items():
        p = base / name
        try:
            if p.is_file() and p.stat().st_size == size:
                found[name] = p
        except OSError:
            continue
    return found


def local_gsqrco_files(folder: str | os.PathLike) -> dict[str, Path]:
    """The GSQ-RCO GGUF files already in `folder` matching their verified byte sizes."""
    found: dict[str, Path] = {}
    base = Path(folder)
    for name, (size, _sha) in GSQRCO_FILES.items():
        p = base / name
        try:
            if p.is_file() and p.stat().st_size == size:
                found[name] = p
        except OSError:
            continue
    return found


def gsqrco_released(shipped: Path | None = None) -> bool:
    """Is the GSQ-RCO GGUF set published: True when GSQRCO_RELEASED is True (default sources) or data/nemochonk-sources.json has `"gsqrco_released": true`."""
    if shipped is None and GSQRCO_RELEASED:
        return True
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("gsqrco_released") is True
    except (OSError, ValueError):
        return False


def gsqrco_sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """Download sources for GSQ-RCO GGUF builds: config's `nemochonk_gsqrco_source`, env STRATA_NEMOCHONK_GSQRCO_SOURCE,
    then GSQRCO_SOURCE_BASE / data/nemochonk-sources.json `gsqrco_sources` when `gsqrco_released` is true."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("nemochonk_gsqrco_source"))
    if env.get(GSQRCO_SOURCE_ENV):
        out += _normalise(env[GSQRCO_SOURCE_ENV])
    if gsqrco_released(shipped):
        if shipped is None and GSQRCO_SOURCE_BASE:
            out += _normalise(GSQRCO_SOURCE_BASE)
        try:
            data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("gsqrco_released") is True:
                out += _normalise(data.get("gsqrco_sources"))
        except (OSError, ValueError):
            pass
    return out


def gsqrco_shown(env: dict | None = None, cfg: dict | None = None, folder: str | os.PathLike | None = None, shipped: Path | None = None) -> bool:
    """Should the GSQ-RCO GGUF builds be offered: released, custom source, STRATA_NEMOCHONK_GSQRCO_SHOW=1, or a local GSQ-RCO GGUF file in `folder`."""
    env = os.environ if env is None else env
    if gsqrco_released(shipped) or gsqrco_sources(env, cfg, shipped) or str(env.get(GSQRCO_SHOW_ENV) or "").strip() not in ("", "0"):
        return True
    return bool(folder and local_gsqrco_files(folder))


def offered_builds(env: dict | None = None, cfg: dict | None = None, folder: str | os.PathLike | None = None, shipped: Path | None = None) -> tuple[str, ...]:
    """The builds offered right now: Ultra + Compact, plus GSQ-2.75 / GSQ-3.0 / GSQ-3.25 when `gsqrco_shown` is true."""
    return ALL_BUILDS if gsqrco_shown(env, cfg, folder, shipped) else BUILDS


def chips_released(shipped: Path | None = None) -> bool:
    """Is Kujirachan's CHiPS-Abliterated .strata set published: True when data/nemochonk-sources.json has `"chips_released": true`."""
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("chips_released") is True
    except (OSError, ValueError):
        return False


def chips_sources(env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """Download sources for Kujirachan's CHiPS-Abliterated .strata packs: config's `nemochonk_chips_source`, env STRATA_NEMOCHONK_CHIPS_SOURCE,
    then data/nemochonk-sources.json `chips_sources` when `chips_released` is true."""
    env = os.environ if env is None else env
    out: list[dict] = []
    out += _normalise((cfg or {}).get("nemochonk_chips_source"))
    if env.get("STRATA_NEMOCHONK_CHIPS_SOURCE"):
        out += _normalise(env["STRATA_NEMOCHONK_CHIPS_SOURCE"])
    try:
        data = json.loads((shipped or SOURCES_FILE).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("chips_released") is True:
            out += _normalise(data.get("chips_sources"))
    except (OSError, ValueError):
        pass
    return out


def sources_for_file(name: str, env: dict | None = None, cfg: dict | None = None, shipped: Path | None = None) -> list[dict]:
    """The download sources for a single file: CHiPS-Abliterated .strata packs use `chips_sources`; GSQ-RCO GGUF files use `gsqrco_sources`; official .strata packs and tokenizer files use `sources`."""
    if is_chips_file(name):
        env_map = os.environ if env is None else env
        out = chips_sources(env_map, cfg, shipped)
        if not out:
            out += _normalise((cfg or {}).get("nemochonk_source"))
            if env_map.get(SOURCE_ENV):
                out += _normalise(env_map[SOURCE_ENV])
        return out
    if name in GSQRCO_FILES or is_gsqrco_path(name):
        env_map = os.environ if env is None else env
        out = gsqrco_sources(env_map, cfg, shipped)
        if not out:
            # custom manual base URL (config nemochonk_source / STRATA_NEMOCHONK_SOURCE) also works for local mirrors
            out += _normalise((cfg or {}).get("nemochonk_source"))
            if env_map.get(SOURCE_ENV):
                out += _normalise(env_map[SOURCE_ENV])
        return out
    return sources(env, cfg, shipped)


#: The folder serve reads for a NemoChonk .strata pack: the converted tokenizer (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja) that serve writes at its start
#: from the downloaded files in `tokenizer/`.  It must be ANOTHER folder than `tokenizer/`: the conversion writes a tokenizer.json of its own and refuses to overwrite the Hugging Face one
#: (0.2.35 clean-machine test: with the run config pointing at `tokenizer/` serve stopped with "the model's tokenizer is missing").
SERVE_TOKENIZER_DIR = "tokenizer-serve"


def _dir_writable(path: Path) -> bool:
    """True when `path` (or its nearest existing parent) can be created and written to (False on read-only Docker :ro mounts, #10337)."""
    cur = path
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            return False
        cur = parent
    if not cur.is_dir():
        return False
    probe = cur / f".strata-tok-probe-{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def serve_tokenizer_dir(model_path, data_dir=None) -> Path:
    """Where serve reads/writes the converted tokenizer (`tokenizer-serve`).
    Uses `<model_path parent>/tokenizer-serve` when it already holds `vocab.json` or its parent is writable; falls back to a writable `--data-dir` (or STRATA_DATA_DIR / temp dir) when the model volume is read-only (:ro in Docker, #10337)."""
    beside = Path(str(model_path)).parent / SERVE_TOKENIZER_DIR
    if (beside / "vocab.json").is_file() or _dir_writable(beside):
        return beside
    import tempfile
    base = data_dir or os.environ.get("STRATA_DATA_DIR") or os.environ.get("STRATA_HOME")
    if base:
        cand = Path(str(base)) / "models" / FAMILY / SERVE_TOKENIZER_DIR
        if _dir_writable(cand):
            return cand
    return Path(tempfile.gettempdir()) / "strata" / FAMILY / SERVE_TOKENIZER_DIR


def tokenizer_dir_of(model_path) -> Path | None:
    """The tokenizer folder that goes with a pack: `<pack folder>/tokenizer` with every needed file in it, else None."""
    d = Path(str(model_path)).parent / TOKENIZER_DIR
    return d if all((d / n).is_file() for n in TOKENIZER_NEEDED) else None


def companion_of(model_path, name: str) -> Path | None:
    """A shard (DMTP5 or Vision) next to the pack, at its pinned size; None when it is not there."""
    p = Path(str(model_path)).parent / name
    try:
        return p if p.is_file() and p.stat().st_size == FILES[name][0] else None
    except (OSError, KeyError):
        return None


# ---- files a person already has: community GGUF builds and the original safetensors folder (the formats PR #10138's engine reads) ----

GGUF_UNSUPPORTED_WORDS = (
    "Unsupported community NemoChonk GGUF file: strata-nemochonk runs ISTA-DASLab's official GSQ-RCO GGUFs "
    "(GSQ-RCO-IQ3_S 37.2 GiB smartest .. GSQ-RCO-IQ2_XXS 26.2 GiB smallest) and Strata's .strata packs (Ultra / Compact). "
    "Install one from the Models tab, or `strata launch --family nemochonk --model GSQ-RCO-IQ3_S` / `GSQ-RCO-IQ2_XXS`."
)
CHIPS_GGUF_UNSUPPORTED_WORDS = (
    "Unsloth/Kujirachan NemoChonk GGUF files use quantization types (Q5_K/Q6_K/Q2_K/Q3_K/IQ1_S/MXFP4) and 2-shard splits that "
    "strata-nemochonk does not load directly. Use Kujirachan's native CHiPS-Abliterated .strata packs instead — "
    "they carry the exact same CHiPS edit and run natively in Strata "
    "(install CHiPS-Ultra or CHiPS-Compact from the Models tab, or `strata launch --family nemochonk --model CHiPS-Ultra` / `CHiPS-Compact`)."
)


def gguf_unsupported_words(path=None) -> str:
    """Plain refusal message for unsupported community NemoChonk GGUFs (points CHiPS-Abliterated GGUFs to Kujirachan's native CHiPS .strata packs)."""
    name = _base(path) if path is not None else ""
    if "chips" in name or "abliterated" in name or "kujirachan" in name:
        return CHIPS_GGUF_UNSUPPORTED_WORDS
    return GGUF_UNSUPPORTED_WORDS
SAFETENSORS_SIZE = "BF16-MXFP4"
#: names setup, the launcher and the model lists know for such files (never offered for download; the quant word of a GGUF file name, GGUF when it has none we know)
COMMUNITY_SIZES = (
    SAFETENSORS_SIZE, "Q4_K_M", "MXFP4_MOE", "UD-Q4_K_XL", "Q3_K_M", "Q8_0",
    "UD-IQ2_XXS", "UD-IQ3_XXS", "UD-IQ4_XS", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_XS", "IQ4_XS", "IQ4_NL",
    "GGUF",
)
_QUANT_WORD = None


def community_size(path) -> str | None:
    """The size name of a file of the person's own: the original safetensors folder is BF16-MXFP4, a GGUF is its quant word (Q4_K_M, MXFP4_MOE, UD-Q4_K_XL, IQ2_XXS, UD-IQ2_XXS ...), else GGUF; None for anything else."""
    import re
    p = Path(str(path))
    name = p.name
    try:
        if p.is_dir():
            return SAFETENSORS_SIZE if ((p / "params.json").is_file() and (p / "tekken.json").is_file()) else None
    except OSError:
        return None
    if not name.lower().endswith(".gguf"):
        return None
    gsq = build_of_file(p)
    if gsq in GSQRCO_BUILDS:
        return gsq
    up = name.upper()
    m = re.search(r"(UD-(?:IQ\d|Q\d_K)_[A-Z]+|MXFP4_MOE|IQ\d_[A-Z]+|Q\d_K_[MSL]|Q\d_\d|BF16)", up)
    return m.group(1) if m else "GGUF"


def local_model_in(folder, build: str | None = None) -> Path | None:
    """The one model a folder of the person's own holds: an explicit model file (even when Ultra, Compact and GSQ-RCO live together), one of our packs or GSQ-RCO builds (disambiguated by `build` when several live in one folder), else a community GGUF (the first shard of a split one), else the folder itself when it is the original safetensors folder."""
    d = Path(str(folder))
    try:
        if d.is_file():
            if (is_nemochonk_model_path(d) or is_nemochonk_path(d)) and not is_companion_path(d):
                return d
            return None
        packs = [q for q in sorted(d.glob("*.strata")) if is_nemochonk_model_path(q) and not is_companion_path(q)]
        gsqs = [q for q in sorted(d.glob("*.gguf")) if is_gsqrco_path(q)]
        ncx_models = packs + gsqs
        if build:
            matched = [q for q in ncx_models if build_of_file(q) == build]
            if len(matched) == 1:
                return matched[0]
        if len(ncx_models) == 1:
            return ncx_models[0]
        if len(ncx_models) > 1:
            return None
        ggufs = [q for q in sorted(d.glob("*.gguf")) if is_nemochonk_path(q)]
        if ggufs:
            firsts = [q for q in ggufs if "-00001-of-" in q.name.lower()]
            return (firsts or ggufs)[0]
        if (d / "params.json").is_file() and (d / "tekken.json").is_file():
            return d
    except OSError:
        return None
    return None


# ---- the run-config builder of PR #10138 (kept: its runner and tests call it), extended for our packs ----

def _gguf_has_embedded_mtp(path: Path) -> bool:
    from tools.gguf_reader import GGUFFile

    try:
        metadata = GGUFFile(path).metadata
    except (OSError, ValueError):
        return False
    nextn = metadata.get("nemochonk.nextn_predict_layers")
    blocks = metadata.get("nemochonk.block_count")
    return type(nextn) is int and nextn == 1 and type(blocks) is int and blocks > nextn


def _find_companion_gguf(model_path: Path, prefixes: tuple[str, ...]) -> str | None:
    parent = model_path.parent if model_path.is_file() else model_path
    if not parent.is_dir():
        return None
    for cand in sorted(parent.glob("*.gguf")):
        low = cand.name.lower()
        if any(low.startswith(p) for p in prefixes) and cand != model_path:
            if "mmproj" in prefixes:
                try:
                    from strata_control.gguf_preflight import inspect_metadata
                    pt = inspect_metadata(cand).get("projector_type")
                    if pt and pt != "pixtral":
                        continue
                except Exception:                                  # noqa: BLE001 - a file that cannot be read as a projector is taken as it is
                    pass
            return str(cand)
    return None


def build_run_config(
    model_path: str | Path,
    exe_path: str | Path,
    gpus: list[dict],
    ram_gb: float = 64.0,
    *,
    ctx: int = DEFAULT_CONTEXT,
    mtp: bool = True,
    promote: int = 3,
    lookup: int = 0,
    elastic: bool = False,
    expert_profile: str | None = None,
    mtp_gguf: str | Path | None = None,
    mmproj: str | Path | None = None,
) -> dict:
    """The run config of a NemoChonk start (arch nemochonk, exe component:strata-nemochonk or a path, args `--model PATH ...`): for our `.strata` packs the plan of nemochonk_fit.launch_plan (with
    the DMTP5 and Vision shards that sit beside the pack), for a community GGUF or the original safetensors folder PR #10138's plan_nemochonk as it was."""
    from strata_control import nemochonk_fit
    p = Path(model_path)
    if is_ncx_model_path(p):
        build = build_of_file(p) or ("GSQ-RCO-IQ3_XXS" if is_gsqrco_path(p) else DEFAULT_BUILD)
        dm = companion_of(p, DMTP5_FILE) if mtp else None
        vis = companion_of(p, VISION_FILE)
        plan = nemochonk_fit.launch_plan(build, gpus, ram_gb, ctx=ctx, dmtp5=("on" if mtp else "off"), dmtp5_path=str(mtp_gguf or dm) if (mtp_gguf or dm) else None,
                                         vision_path=str(mmproj or vis) if (mmproj or vis) else None, vision=bool(mmproj or vis), lookup=lookup, expert_profile=expert_profile, promote=promote)
    else:
        is_gguf = p.suffix.lower() == ".gguf"
        eff_mtp_gguf = str(mtp_gguf) if mtp_gguf else (_find_companion_gguf(p, ("mtp",)) if (is_gguf and mtp) else None)
        eff_mmproj = str(mmproj) if mmproj else _find_companion_gguf(p, ("mmproj",))
        plan = nemochonk_fit.plan_nemochonk(
            gpus, ram_gb, ctx=ctx, mtp=mtp, promote=promote, gguf=is_gguf,
            gguf_has_mtp=mtp and is_gguf and _gguf_has_embedded_mtp(p),
            lookup=lookup, elastic=elastic, expert_profile=expert_profile,
            mtp_gguf=eff_mtp_gguf, mmproj=eff_mmproj,
        )
    return {
        "arch": ARCH,
        "family": FAMILY,
        "title": TITLE,
        "exe": str(exe_path),
        "model": str(p),
        "args": ["--model", str(p), *plan["args"]],
        "ctx": plan["ctx"],
        "mtp": plan["mtp"],
        "mode": plan["mode"],
        "note": plan["note"],
    }


# ---- the fork's local-engine helpers (the one-engine layout) ----
CONTEXT = 1_048_576


UNAVAILABLE_REASON = "NemoChonk has no Strata engine yet: its model file is recognised, but it cannot run"


UNAVAILABLE_ADVICE = "use a model this Strata version runs (strata --families lists them); the NemoChonk engine comes in a later version"


EXE_ENV = "STRATA_NEMOCHONK_EXE"


MODEL_ENV = "STRATA_NEMOCHONK_MODEL"


ENGINE_DIR = "engine-nemochonk"


EXE_NAMES = ("strata.exe", "strata", "strata-nemochonk.exe", "strata-nemochonk")


def _exe_in(folder: Path) -> Path | None:
    for name in EXE_NAMES:
        p = Path(folder) / name
        if p.is_file():
            return p
    return None


def local_engine(engine_dir: Path | None = None) -> Path | None:
    """The engine program that runs NemoChonk, or None: STRATA_NEMOCHONK_EXE (a file or its folder), then a `strata`
    (or old `strata-nemochonk`) build beside the engine or in its engine-nemochonk folder, then the installed Strata
    engine component, then PATH.  NemoChonk is dispatched inside the one Strata engine now, so the main engine is the
    program: the release switch (`released`) stays false until the family is announced, but a build the person has runs."""
    own = (os.environ.get(EXE_ENV) or "").strip()
    if own:
        p = Path(own)
        found = _exe_in(p) if p.is_dir() else p
        return found if found is not None and Path(found).is_file() else None
    roots = ([Path(engine_dir)] if engine_dir else []) + [Path(__file__).resolve().parents[1] / "engine"]
    for root in roots:
        found = _exe_in(root) or _exe_in(Path(root) / ENGINE_DIR)
        if found is not None:
            return found
    try:                                                  # the installed engine package (what serve and the app start)
        from strata_control import engine_component
        newest = engine_component.newest_installed_version()
        found, _ = engine_component.scan()
        installed = next((item for item in found if item.version == newest), None)
        if installed is not None and installed.exe.is_file():
            return installed.exe
    except Exception:                                     # noqa: BLE001 - no component folder, no engine
        pass
    import shutil
    which = shutil.which("strata.exe") if os.name == "nt" else shutil.which("strata")
    return Path(which) if which else None


def local_model(models_dir: Path | None = None) -> Path | None:
    """The person's own NemoChonk GGUF, or None: STRATA_NEMOCHONK_MODEL (a file or a folder), then the first .gguf
    in <models>/nemochonk.  Nothing is downloaded: no source is offered until the family is released."""
    own = (os.environ.get(MODEL_ENV) or "").strip()
    if own:
        p = Path(own)
        if p.is_file() and p.suffix.lower() == ".gguf":
            return p
        if p.is_dir():
            return next(iter(sorted(p.glob("*.gguf"))), None)
        return None
    if models_dir:
        return next(iter(sorted((Path(models_dir) / FAMILY).glob("*.gguf"))), None)
    return None


def gguf_at(path: Path | str | None) -> Path | None:
    """The NemoChonk GGUF at a file or in a folder as given (no family subfolder is added): the model file, or the first
    .gguf of the folder.  None when there is none.  local_model is the same for the models folder's own nemochonk/."""
    if not path:
        return None
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return p
    if p.is_dir():
        return next(iter(sorted(p.glob("*.gguf"))), None)
    return None


def available(engine_dir: Path | None = None) -> bool:
    """Can this family run here: it is released, or the person has an engine that carries it (local_engine).  The reason
    below is for the other case; never a download source on its own."""
    return released() or local_engine(engine_dir) is not None


def availability(engine_dir: Path | None = None) -> tuple[bool, str]:
    """(can it run, the plain line for the catalog): the local engine's own words when one is here."""
    engine = local_engine(engine_dir)
    if engine is not None:
        return True, f"NemoChonk runs on the local engine build {engine.name} ({engine.parent}); no download is offered."
    if released():
        return True, UNAVAILABLE_REASON
    return False, UNAVAILABLE_REASON
