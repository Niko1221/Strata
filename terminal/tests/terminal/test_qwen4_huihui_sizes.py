"""Huihui's abliterated UD-Q4_K_XL is a Qwen4 GGUF size with Unsloth's layout, from Huihui's own repository.

**What this pins.** `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF` keeps, in its folder `unsloth/`, Unsloth's
UD quants with refusals lowered. Its UD-Q4_K_XL shard 1 has the same 911 tensors, types, offsets and metadata as
Unsloth's current file (87 writers of layers 3-31 changed, the draft layer blk.40 untouched where it was sampled),
and its shard 2 is Unsloth's own IQ4_NL table. So the row reuses Unsloth's UD-Q4_K_XL numbers, fetches only shard 1 from Huihui at a
pinned revision, and is an Unsloth-layout build: never a GSQ-RCO one, never recommended.

**Why the local name differs.** Huihui publishes the file under Unsloth's exact name, and every Qwen4 build shares
one model folder: under that name it would overwrite (or be taken for) Unsloth's UD-Q4_K_XL, the default pick. The row keeps the
file as `...-UD-Q4_K_XL-abliterated-00001-of-00002.gguf` and fetches it from its path in Huihui's repository.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata_control import drafter_source, qwen4_family as F, qwen4_fit  # noqa: E402

BUILD = "UD-Q4_K_XL-abliterated"
BASE = "UD-Q4_K_XL"
REPO = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"
LAYOUT = ("trunk_view", "pack", "vram_min_gib", "extra_gb")


def test_it_is_the_last_gguf_build_and_not_a_gsq_one() -> None:
    assert F.GGUF_BUILDS[-1] == BUILD and F.HUIHUI_BUILDS == (BUILD,)
    assert qwen4_fit.GGUF_QUANT_NAMES == F.GGUF_BUILDS
    assert not F.is_gsq_build(BUILD) and BUILD not in F.GSQ_BUILDS
    assert F.GSQ_BUILDS == F.GGUF_BUILDS[7:-1], "the GSQ-RCO builds are still every build between Unsloth's seven and Huihui's"


def test_the_row_is_unsloths_q4_layout_with_huihuis_file() -> None:
    row, base = F.GGUF_QUANTS[BUILD], F.GGUF_QUANTS[BASE]
    for key in LAYOUT:
        assert row[key] == base[key], key
    assert F.gguf_ple_kind(BUILD) == F.gguf_ple_kind(BASE) == "IQ4_NL"
    assert row["base"] == BASE and F.gguf_base(BUILD) == BASE and F.gguf_base(BASE) == BASE
    assert row["top1"] is None and row["kl"] is None, "no golden probe was run on Huihui's file"
    assert not row.get("mtp_in_file"), "an Unsloth-layout build: the BF16-route drafter, as Unsloth's UD-Q4_K_XL"
    assert "mtp_patch" not in row and "backends" not in row and "run_env" not in row
    name, size, sha = row["shard1"]
    assert size == base["shard1"][1] == 24_719_106_144, "the same number of bytes as Unsloth's shard 1: only values changed"
    assert sha == "b0c91ab0199b50748a499ec539b38b30be6cdf03e14939d217406c8ce2d30c3c" and sha != base["shard1"][2]
    assert name == "Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-00001-of-00002.gguf" != base["shard1"][0]
    assert F.is_qwen4_model_path(name)


def test_only_shard1_comes_from_huihuis_repository_at_a_pinned_revision() -> None:
    row = F.GGUF_QUANTS[BUILD]
    assert len(row["revision"]) == 40 and all(c in "0123456789abcdef" for c in row["revision"])
    assert F.gguf_source(BUILD) == (REPO, row["revision"])
    assert F.gguf_remote(BUILD)["shard1"] == "unsloth/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    for role in ("shard2", "mmproj"):
        assert F.gguf_source(BUILD, role) == (F.GGUF_REPO, F.GGUF_REVISION), role
        assert F.gguf_remote(BUILD)[role] == F.gguf_remote(BASE)[role], role
    assert F.gguf_files(BUILD)["shard2"] == F.gguf_files(BASE)["shard2"], "the same IQ4_NL table as Unsloth's UD-Q4_K_XL: one file on disk"


def test_its_prepared_files_and_names_never_meet_unsloths() -> None:
    assert F.gguf_trunk_view(BUILD) == "trunk40-UD-Q4_K_XL-abliterated.gguf" != F.gguf_trunk_view(BASE) == "trunk40.gguf"
    assert F.gguf_pack_name(BUILD) != F.gguf_pack_name(BASE)
    assert F.build_of_gguf_file(F.gguf_files(BUILD)["shard1"][0]) == BUILD
    assert F.build_of_gguf_file(F.gguf_trunk_view(BUILD)) == BUILD
    assert F.build_of_gguf_file(F.gguf_files(BASE)["shard1"][0]) == BASE, "Unsloth's own file is still Unsloth's build (the default pick)"
    key = F.model_key(BUILD)
    assert key == "qwen4-35b-a3b-ud-q4_k_xl-abliterated" and F.build_of_model_name(key) == BUILD
    assert F.build_of_model_name(F.model_key(BASE)) == BASE
    assert drafter_source.expected(BUILD) == drafter_source.expected(BASE), "the same draft layer source as Unsloth's UD-Q4_K_XL"
    assert F.gguf_mtp_rt_name(BUILD) == F.gguf_mtp_rt_name(BASE)


def test_it_is_labelled_uncensored_and_credited() -> None:
    assert F.gguf_title(BUILD) == "UD-Q4_K_XL uncensored (Huihui GGUF)"
    assert "Huihui" in F.gguf_about(BUILD) and "abliterated" in F.gguf_about(BUILD)
    assert "Huihui" in F.BUILD_ABOUT[BUILD]
    assert BUILD not in F.METAL_NEW_ENGINE_QUANTS and BASE not in F.METAL_NEW_ENGINE_QUANTS, "on a Mac it follows Unsloth's Q4 rule"
    assert F.gguf_earlier_shas(BUILD) == (), "no earlier file of Huihui's is taken for it (Unsloth's earlier shard 1 is Unsloth's, not Huihui's)"


def test_an_app_older_than_0_2_34_is_not_shown_it_the_terminal_and_a_new_app_are() -> None:
    with mock.patch.object(F, "installed_engine_version", lambda components=None: None):
        for app in ("0.2.29", "0.2.31", "0.2.32", "0.2.33", "0.2.33.9", "garbage"):
            with mock.patch.dict("os.environ", {"STRATA_APP_VERSION": app}):
                assert F.gsq_hidden(BUILD, "cuda") == "UD-Q4_K_XL uncensored (Huihui GGUF) needs Strata app 0.2.34 or newer", app
                assert BUILD not in F.offered_builds("cuda"), app
                assert BASE in F.offered_builds("cuda"), app
        for env in ({"STRATA_APP_VERSION": "0.2.34"}, {"STRATA_APP_VERSION": "0.3.0"}, {}):
            with mock.patch.dict("os.environ", env, clear=not env):
                assert F.gsq_hidden(BUILD, "cuda") is None, env
                assert F.offered_builds("cuda")[-1] == BUILD, env
                assert F.offered_builds("hip")[-1] == BUILD, env


def test_the_rule_never_recommends_it() -> None:
    for vram, ram in ((8.0, 16), (16.0, 32), (24.0, 64), (32.0, 128), (96.0, 256)):
        assert qwen4_fit.recommend(vram, ram)["build"] != BUILD


def test_a_persons_own_folder_gives_it_unsloths_q6_table() -> None:
    """setup.qwen4_gguf_own_file: when the pinned shard 2 is not there under its name, the build's own quant wins; for Huihui's build that is UD-Q4_K_XL's (IQ4_NL) table, not the first UD table sorted."""
    import setup
    with tempfile.TemporaryDirectory() as d:
        for quant in ("UD-IQ3_XXS", "UD-IQ4_XS", "UD-Q4_K_XL"):
            (Path(d) / f"Qwen4-35B-A3B-{quant}-00002-of-00002.gguf").write_bytes(b"x")
        found = setup.qwen4_gguf_own_file("shard2", Path(d), BUILD)
        assert found is not None and found.name == "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
        assert setup.qwen4_gguf_own_file("shard2", Path(d), BASE).name == found.name
