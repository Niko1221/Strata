"""The Swift builds are Qwen4 GSQ-RCO sizes like ISTA's, from UkisAI's own repository.

**What this pins.** UkisAI's Swift fine-tune of Qwen4-35B-A3B is built on ISTA-DASLab's GSQ-RCO per-tensor
allocation, so it is the same kind of GGUF the four ISTA rows describe — the same kernels, the same blk.40
drafter, the same split. What differs is where shard 1 comes from (`ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF`,
whose files are named `Swift-…`), and the bytes (100 attention tensors re-quantized). The four rows below name
that repository, pin its revision, and carry the file's own size and digest, so a download is checked against
the file the family says it is.

**Why a test rather than a comment.** The rows are data, and a data mistake here is a download of the wrong
file or a hash that never matches: `shard1` is (name, bytes, sha256) for the file at the repo root, and the
revision is pinned so a later re-upload cannot change what a given build means.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata_control import qwen4_family as F  # noqa: E402

SWIFT = ("UkisAI-GSQ-RCO-IQ2_S", "UkisAI-GSQ-RCO-Q2_K_XL", "UkisAI-GSQ-RCO-IQ3_XXS", "UkisAI-GSQ-RCO-IQ3_S")


def test_every_swift_build_is_offered_and_is_a_gsq_build() -> None:
    for build in SWIFT:
        assert build in F.GGUF_BUILDS, f"{build} is not an offered GGUF build"
        assert F.is_gsq_build(build), f"{build} is a GSQ-RCO file but the predicate says otherwise"


def test_a_unsloth_quant_is_not_a_gsq_build() -> None:
    assert not F.is_gsq_build("UD-Q4_K_XL")


def test_each_swift_build_names_ukisais_repository_and_pins_it() -> None:
    for build in SWIFT:
        row = F.GGUF_QUANTS[build]
        assert row["repo"] == "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF"
        assert len(row["revision"]) == 40 and all(c in "0123456789abcdef" for c in row["revision"])
        assert row["mtp_in_file"] is True, "the Swift files carry their draft layer (blk.40)"


def test_each_shard1_is_the_swift_file_with_its_own_size_and_digest() -> None:
    for build in SWIFT:
        name, size, sha = F.GGUF_QUANTS[build]["shard1"]
        assert name.startswith("Swift-Qwen4-35B-A3B-GSQ-RCO-")
        assert name.endswith("-00001-of-00002.gguf")
        assert size > 13_000_000_000, "a shard 1 of this model is 13-17 GB"
        assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
        assert F.GGUF_QUANTS[build]["remote"] == name


def test_the_swift_rows_do_not_carry_a_patch_they_never_needed() -> None:
    """`mtp_patch` brings an earlier published ISTA file to the Dec-7 one; the Swift files always had blk.40."""
    for build in SWIFT:
        assert "mtp_patch" not in F.GGUF_QUANTS[build]


def test_no_qwen4_build_id_starts_with_a_flash_next_family_tag() -> None:
    """W1-11: UkisAI's Swift files are named Swift-Qwen4-..., and `swift-` is the tag of the Qwen3.8-Flash-Next Swift 1.5 family (setup.FAMILIES, custom_models.FAMILY_TAGS, the app's short names).
    The Qwen4 builds are therefore named UkisAI-GSQ-RCO-<quant> (not Swift-GSQ-RCO-<quant>), so no build id, no model id (qwen4-35b-a3b-<build>) and no config name can ever read as a Flash-Next one."""
    import setup
    from strata_control import custom_models
    tags = {t.lower() for t in custom_models.FAMILY_TAGS.values() if t} | {str(f.get("tag", "")).lower() for f in setup.FAMILIES.values() if f.get("tag")}
    tags.discard("qwen4-35b-a3b-")                                    # the family's own tag
    assert "swift-" in tags
    for build in F.ALL_BUILDS:
        assert not build.lower().startswith(tuple(tags)), build
        key = F.model_key(build)
        assert key.startswith("qwen4-35b-a3b-") and not key.startswith(tuple(tags)), key
        assert F.build_of_model_name(key) == build
    assert not any(b.lower().startswith("swift") for b in F.ALL_BUILDS)
    assert set(F.UKIS_BUILDS) == set(SWIFT) and all(b in F.GSQ_BUILDS for b in SWIFT)
    assert all(F.GGUF_QUANTS[b]["shard1"][0].startswith("Swift-Qwen4-35B-A3B-GSQ-RCO-") for b in SWIFT)          # the files keep UkisAI's names
    assert all(F.is_qwen4_model_path(F.GGUF_QUANTS[b]["shard1"][0]) for b in SWIFT)
