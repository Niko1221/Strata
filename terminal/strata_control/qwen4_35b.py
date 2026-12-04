"""MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF: a Qwen4-35B-A3B build of the q4_lite shape.

The files carry ``general.architecture = qwen4exp`` but their geometry is not
Qwen3.8-Flash-Next's: 40 layers, 2048 hidden, 16 query heads and 2 KV heads,
256 routed experts (top 8), 512-wide expert FFN and hyper-connections of rank
256.  That is exactly the shape Strata's ``q4_lite`` compiled geometry
(engine/include/strata/core/geometries/q4_lite.hpp), so the model runs on the
``strata-q4-lite`` component rather than the shipped Flash-Next engine.

Files are pinned to one Hugging Face commit by exact byte size; the SHA-256 of
the content is only a pin once it has been measured on a downloaded copy (see
``_docs/2026-12-04_qwen4-35b-gguf-support_OpenCode.md`` for why).  The source
GGUFs are text only: this repository carries no vision projector.
"""
from __future__ import annotations

REPO = "MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF"
REVISION = "2adc2540c2be23aa2180bfea407ff71f4e19e829"   # 2026-12-04
SHAPE = "q4_lite"
FAMILY = "qwen4exp_q4_lite"                              # the feed family id for this shape (strata_control/shape_engine.py)
ARCH = "qwen4exp"
TITLE = "Qwen4-35B-A3B (Uncensored)"
BY = "OpenUncensored (refusal-ablated Qwen4-35B-A3B); GGUF by MouseWurX"
LICENCE = "Apache 2.0: https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF"
TAG = "qwen4-35b-"

ABOUT = (
    "35B mixture of experts with 3B active (256 experts, top-8), refusal-ablated. "
    "The GGUFs carry the n-gram table and the MTP head in each file; they run on "
    "the q4_lite engine shape. Text only (no vision projector in this repository)."
)

#: The quantisation names a person picks, in display order (smallest first).
ORDER = ("Q3_K_M", "Q4_K_M", "IQ4_XS", "Q5_K_M", "Q6_K", "Q8_0", "BF16")

#: file name -> (exact bytes, SHA-256). The SHA-256 is the Git LFS oid of the file
#: at REVISION, as published by the Hugging Face tree API on 2026-12-04.
FILES = {
    "Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf": (28927238624, "0b0638e26e409b1a2de1968d12075f5b40a8ab5a732287575d74c2ca948d4d7f"),
    "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf": (36078192608, "b8ef2b39de95dabd07476ff05de69d81e941298b8982b10e8ca0f739f0998974"),
    "Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf": (30969957088, "57b1455a9ba12d828fcb4f55c7627d1b43635650dd7874790b70ea4059bbe10e"),
    "Qwen4-35B-A3B-Uncensored-Q5_K_M.gguf": (41019017184, "f51dae0d03818f8c5593f5fc0d11d035f09a4d0d08ff7d1e76bf68e5f53c3683"),
    "Qwen4-35B-A3B-Uncensored-Q6_K-00001-of-00002.gguf": (45006191040, "524e2058bb4c399a64351a22691820605603d39ef25d5e8e5eaf492c14d24312"),
    "Qwen4-35B-A3B-Uncensored-Q6_K-00002-of-00002.gguf": (6302565344, "7c984e6264bdafcf43d1370390cb82576572ef3c707cf1264423f103a50584f2"),
    "Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf": (44911526880, "15f31e1f7b290ae7579010921e959638280f022874b39963c22ce2f24d965380"),
    "Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf": (15081705184, "997fa536eb6b8f3467f406aa98d70c2fc620f6d9ae2bafe2cab45a7aa8a0d1d9"),
    "Qwen4-35B-A3B-Uncensored-BF16-00001-of-00003.gguf": (44729995840, "70f2e6a332721056710c29f86f489653984162e621cf33e10da3b40081bf4bac"),
    "Qwen4-35B-A3B-Uncensored-BF16-00002-of-00003.gguf": (44568844736, "0123e108eb3b298070f52cd339c89b15498bde48b03c07644b01db43973e0c9b"),
    "Qwen4-35B-A3B-Uncensored-BF16-00003-of-00003.gguf": (23512147776, "d1637431963900132ff1b733b740f00f9a54325e5973f96fb972a05e510ec769"),
}

#: quant -> (file template, number of shards, planning RAM in GB, one-line description)
BUILDS = {
    "Q3_K_M": ("Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf", 1, 29, "3-bit K-quant (imatrix), the smallest"),
    "Q4_K_M": ("Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", 1, 36, "4-bit K-quant with Unsloth's imatrix, the recommended size"),
    "IQ4_XS": ("Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf", 1, 31, "4-bit i-quant, between Q3_K_M and Q4_K_M"),
    "Q5_K_M": ("Qwen4-35B-A3B-Uncensored-Q5_K_M.gguf", 1, 41, "5-bit K-quant, closer to the full model"),
    "Q6_K": ("Qwen4-35B-A3B-Uncensored-Q6_K-0000{i}-of-00002.gguf", 2, 52, "6-bit, closer to the full model"),
    "Q8_0": ("Qwen4-35B-A3B-Uncensored-Q8_0-0000{i}-of-00002.gguf", 2, 61, "8-bit, the closest to the full model"),
    "BF16": ("Qwen4-35B-A3B-Uncensored-BF16-0000{i}-of-00003.gguf", 3, 114, "full precision; three shards"),
}


class ByQuant(str):
    """A catalog string whose ``format(q=...)`` answers from the per-quant table."""

    def __new__(cls, table):
        obj = super().__new__(cls, next(iter(table.values()))[0])
        obj.table = {q: v[0] for q, v in table.items()}
        return obj

    def format(self, *args, **kw):  # noqa: A003 - the override is the point
        return self.table[kw["q"]]


def file_template(quant: str) -> str:
    return BUILDS[quant][0]


def file_names(quant: str) -> list[str]:
    tpl = file_template(quant)
    return [tpl.format(i=i) for i in range(1, BUILDS[quant][1] + 1)] if "{i}" in tpl else [tpl]


def total_bytes(quant: str) -> int:
    return sum(FILES[n][0] for n in file_names(quant))


def family_entry(endpoint: str) -> dict:
    """The ``FAMILIES`` entry: a shaped (q4_lite) qwen4exp model, fetched and downloaded like a built-in one."""
    base = f"{endpoint}/{REPO}/resolve/{REVISION}/"
    return {
        "title": TITLE, "by": BY, "about": ABOUT, "arch": ARCH, "shape": SHAPE,
        "hf": base, "file": ByQuant(BUILDS), "shards": 3, "tag": TAG,
        "name": FAMILY, "vision": False, "pack_args": ["--compat-bf16"],
        "sha256": dict(FILES), "license": LICENCE, "drafter": "none", "feed": True,
    }


def model_entries() -> dict:
    """The ``MODELS`` entries (one per quant), without any engine-version compare: this model uses its shape engine."""
    out = {}
    for q in ORDER:
        tpl, shards, ram, about = BUILDS[q]
        gb = round(total_bytes(q) / 1e9, 1)
        out[q] = {"about": about, "download_gb": gb, "ram_gb": ram,
                  "arena_gb": round(gb * 0.93, 1), "families": (FAMILY,),
                  "shards": shards, "file": tpl, "quant": q, "vision": False,
                  "budget": True}
    return out
