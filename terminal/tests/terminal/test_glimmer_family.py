"""Unit tests for Meta Muse-Glimmer 1.5 family catalog, 1-line HF flip, fit planner, and serve adapters."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import glimmer_family as fam  # noqa: E402
from strata_control import glimmer_fit as fit  # noqa: E402
from strata_control import models as ctrl_models  # noqa: E402
from strata_control import shape_engine  # noqa: E402
from serve import glimmer_dialect, glimmer_images, glimmer_kind  # noqa: E402


def test_single_line_repo_constants_and_catalog():
    assert fam.GSQ_REPO == "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
    assert fam.GSQ_REVISION == "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1"
    assert fam.gsq_repo() == fam.GSQ_REPO
    assert fam.gsq_revision() == fam.GSQ_REVISION
    assert fam.UNSLOTH_REPO == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    assert fam.COMPANION_REPO == "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    assert fam.GSQ_BUILDS == ("GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
    assert fam.DFLASH_FILE == "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
    assert fam.MMPROJ_FILE == "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
    # Ordering policy: ISTA-DASLab GSQ-RCO -> Unsloth -> Meta official
    assert fam.BUILDS[:4] == fam.GSQ_BUILDS
    assert "NVFP4" in fam.UNSLOTH_BUILDS
    assert "UD-Q4_K_XL" in fam.UNSLOTH_BUILDS
    assert "UD-Q5_K_XL" in fam.UNSLOTH_BUILDS
    assert "UD-Q6_K_XL" in fam.UNSLOTH_BUILDS
    assert "UD-IQ4_XS" in fam.UNSLOTH_BUILDS
    assert "Q8_0" in fam.UNSLOTH_BUILDS
    # Friendly aliases (bpw, legacy GSQ-RCO-2.5..3.25, short IQ IDs, Unsloth) resolve cleanly
    assert fam.resolve_build("UD-Q4_K_M") == "UD-Q4_K_XL"
    assert fam.resolve_build("UD-Q8_K_XL") == "Q8_0"
    assert fam.resolve_build("2.5") == "GSQ-RCO-IQ2_XS"
    assert fam.resolve_build("2.75") == "GSQ-RCO-IQ2_S"
    assert fam.resolve_build("3.0") == "GSQ-RCO-IQ3_XXS"
    assert fam.resolve_build("3.25") == "GSQ-RCO-IQ3_S"
    assert fam.resolve_build("GSQ-RCO-2.5") == "GSQ-RCO-IQ2_XS"
    assert fam.resolve_build("GSQ-RCO-3.25") == "GSQ-RCO-IQ3_S"
    assert fam.resolve_build("IQ3_XXS") == "GSQ-RCO-IQ3_XXS"
    # Repo lookup & pinned download URLs route every tier + companions to their official repos
    assert fam.build_repo("GSQ-RCO-IQ3_S") == (fam.GSQ_REPO, fam.GSQ_REVISION, "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf")
    assert fam.build_repo("UD-Q4_K_XL")[0] == fam.UNSLOTH_REPO
    assert fam.build_repo("INT4-Q4_K")[0] == fam.COMPANION_REPO
    assert fam.urls_for(fam.DFLASH_FILE) == [
        f"https://huggingface.co/{fam.GSQ_REPO}/resolve/{fam.GSQ_REVISION}/{fam.DFLASH_FILE}"
    ]
    assert fam.urls_for(fam.MMPROJ_FILE) == [
        f"https://huggingface.co/{fam.GSQ_REPO}/resolve/{fam.GSQ_REVISION}/{fam.MMPROJ_FILE}"
    ]
    assert fam.pin_of(fam.DFLASH_FILE) == (1_645_665_280, "c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076")
    assert fam.pin_of(fam.MMPROJ_FILE) == (2_055_298_080, "8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107")
    assert fam.pin_of(fam.MMPROJ_BF16_FILE) == (3_852_786_720, "e2d4f01783e217eae84af452d05ffbaf069dedd753752cdf75d47b3f607867a1")


def test_control_tokens_and_sampling():
    assert fam.BOS_ID == 200_000
    assert fam.EOS_ID == 200_001
    assert fam.EOM_ID == 200_007
    assert fam.EOT_ID == 200_008
    assert "<|eom|>" not in fam.END_TEXTS
    assert fam.SAMPLING_DEFAULTS == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert fam.REASONING_LEVELS == ("low", "medium", "high", "xhigh")
    assert fam.DEFAULT_REASONING == "xhigh"
    assert glimmer_dialect.effort_of("max") == "xhigh"


def test_fit_tiers_and_12gb_draft_gate():
    p8 = fit.plan(8, 32)
    assert p8.build == "GSQ-RCO-IQ2_XS" and not p8.use_dflash and p8.vision_mode == "gpu"

    p12_25 = fit.plan(12, 32, build="GSQ-RCO-IQ2_XS")
    assert p12_25.use_dflash is True and p12_25.vision_mode == "gpu" and p12_25.host_selector == "1"

    p12_325 = fit.plan(12, 32, build="GSQ-RCO-IQ3_S")
    assert p12_325.use_dflash is False  # 12 GB gate: IQ3_S + draft spills FFN

    p16 = fit.plan(16, 32)
    assert p16.build == "GSQ-RCO-IQ3_XXS" and p16.use_dflash is True and p16.vision_mode == "gpu"

    p24 = fit.plan(24, 64)
    assert p24.build == "GSQ-RCO-IQ3_S" and p24.use_dflash is True and p24.vision_mode == "gpu"

    p32 = fit.plan(32, 64)
    assert p32.build == "UD-Q6_K_XL" and p32.use_dflash is True and p32.vision_mode == "gpu"

    p119 = fit.plan(119, 119, is_uma=True)
    assert p119.build == "Q8_0" and p119.use_dflash is True and p119.vision_mode == "gpu"

    p_cpu_only = fit.plan(0, 32)
    assert p_cpu_only.vision_mode == "cpu"


def test_shape_engine_and_serve_adapters():
    assert shape_engine.GLIMMER_SHAPE in shape_engine.CUSTOM_SHAPES
    assert shape_engine.exe_name("glimmer", target="linux-x86_64") == "strata-glimmer"
    assert shape_engine.exe_name("glimmer", target="windows-x86_64") == "strata-glimmer.exe"
    assert ctrl_models.context_flags("muse-glimmer")[0] == "--ctx"
    assert glimmer_kind.is_glimmer({"exe": "component:strata-glimmer"})
    assert glimmer_kind.is_glimmer({"arch": "muse-glimmer"})
    assert glimmer_kind.is_glimmer_exe("C:\\bin\\strata-glimmer.exe")
    assert glimmer_kind.is_glimmer_model_path("C:\\models\\glimmer\\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf")
    assert glimmer_kind.is_glimmer_model_path("C:\\models\\glimmer\\2.5.gguf")
    assert glimmer_kind.is_glimmer_model_path("/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")


def test_glimmer_images_no_double_wrap():
    # Bare <|patch|> -> wrapped once
    assert glimmer_images.markers([1, 200092, 2], 1) == [1, 200080, 200092, 200081, 2]
    # Already wrapped <|image_start|><|image|><|image_end|> -> NOT double-wrapped
    assert glimmer_images.markers([1, 200080, 200090, 200081, 2], 1) == [1, 200080, 200092, 200081, 2]
    # Multiple images mixed wrapped & bare
    assert glimmer_images.markers([200080, 200092, 200081, 9, 200090], 2) == [
        200080, 200092, 200081, 9, 200080, 200092, 200081
    ]


def test_sources_release_gate_and_override(monkeypatch):
    monkeypatch.delenv("STRATA_GLIMMER_SHOW", raising=False)
    monkeypatch.delenv("STRATA_GLIMMER_SOURCE", raising=False)
    # Released out of the box with zero env vars!
    assert fam.released() is True
    assert fam.shown() is True
    assert fam.offered() is True
    # All 4 backends ship in 0.2.38
    assert fam.backend_shipped("cuda", "windows-x86_64") is True
    assert fam.backend_shipped("hip", "windows-x86_64") is True
    assert fam.backend_shipped("sycl", "windows-x86_64") is True
    assert fam.backend_shipped("cuda", "linux-x86_64") is True
    assert fam.backend_shipped("hip", "linux-x86_64") is True
    assert fam.backend_shipped("sycl", "linux-x86_64") is True
    assert fam.backend_shipped("cuda", "linux-aarch64") is True
    assert fam.backend_shipped("metal", "macos-arm64") is True
    assert fam.backend_shipped("metal") is True
    monkeypatch.setenv("STRATA_GLIMMER_SOURCE", "https://example.invalid/glimmer")
    assert fam.sources("GSQ-RCO-IQ2_XS") == ["https://example.invalid/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf"]
    assert fam.sources("2.5") == ["https://example.invalid/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf"]


def test_primary_unsloth_quants_and_vision_device_rule(tmp_path):
    # All 4 GSQ-RCO + base Unsloth quants are directly in primary BUILDS
    for q in ("GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "NVFP4", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0"):
        assert q in fam.BUILDS
    # v0.2.47+ Universal ALL-GPU Dynamic Elastic Vision: GPU default on all discrete GPUs (6-96 GB) and UMA; CPU only when no GPU or explicit --vision-mode cpu.
    assert fam.vision_device(6) == "gpu"
    assert fam.vision_device(8) == "gpu"
    assert fam.vision_device(12) == "gpu"
    assert fam.vision_device(16) == "gpu"
    assert fam.vision_device(20) == "gpu"
    assert fam.vision_device(22) == "gpu"
    assert fam.vision_device(24) == "gpu"
    assert fam.vision_device(16, unified=True) == "gpu"
    assert fam.vision_device(0) == "cpu"
    assert fam.vision_device(None) == "cpu"
    assert fam.vision_device(12, choice="gpu") == "gpu"
    assert fam.vision_device(32, choice="cpu") == "cpu"
    # Verify RTX 5070 12 GB launch plan emits --vision-mode gpu (NOT cpu)
    model_file = tmp_path / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf"
    mmproj_file = tmp_path / fam.MMPROJ_FILE
    model_file.write_bytes(b"gguf")
    mmproj_file.write_bytes(b"mmproj")
    pl12 = fit.plan(12.0, 64.0, build="GSQ-RCO-IQ2_XS")
    assert pl12.vision_mode == "gpu"
    args12 = fit.launch_plan(model_file, 12.0, 64.0, build="GSQ-RCO-IQ2_XS", mmproj_path=mmproj_file, vision_mode=pl12.vision_mode)
    assert args12[args12.index("--vision-mode") + 1] == "gpu"
    # Verify Catalog treats glimmer as a v0.2.47+ Elastic GPU Vision family
    from strata_cli.launch.catalog import Catalog
    hw12 = {"ram_gb": 64.0, "gpus": [{"index": 0, "name": "RTX 5070", "vram_gb": 12.0, "usable": True, "vendor": "nvidia", "arch": "120"}], "cpu": {"avx2": True}}
    cat = Catalog(src=ROOT, root=tmp_path / "home", hardware=hw12)
    assert cat.reader_state("glimmer") == "present"
    assert cat.picture_default(True, "glimmer") == "on"
    assert cat.pictures_not_on_card("glimmer") is False


def test_glimmer_kind_extra_prompt_tokens_forwards_patch_count_and_info():
    from serve import glimmer_kind, muse_kind
    assert glimmer_kind.extra_prompt_tokens([], patch_count=3, info=None) == muse_kind.extra_prompt_tokens([], patch_count=3, info=None)


def test_mcp_catalog_pictures_and_cli_integration(tmp_path, monkeypatch):
    import importlib.util
    from strata_control import pictures
    from strata_cli.launch import settings as LS

    monkeypatch.delenv("STRATA_GLIMMER_SHOW", raising=False)
    assert pictures.family_of({"arch": "muse-glimmer", "exe": "component:strata-glimmer"}, None) == "glimmer"
    assert LS.max_parallel("glimmer") == 64
    assert "nvfp4" in LS.KV_MODES and "q4_1" in LS.KV_MODES and "q5_0" in LS.KV_MODES

    mcp_path = ROOT / "tools" / "strata_mcp.py"
    spec = importlib.util.spec_from_file_location("strata_mcp_glimmer_test", mcp_path)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    s = M.Strata(tmp_path, ROOT)
    assert s.glimmer_visible() is True
    assert "glimmer" in s.own_families()
    hw24 = {"ram_gb": 64.0, "gpus": [{"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "usable": True, "vendor": "nvidia", "arch": "89"}], "cpu": {"avx2": True}}
    table = s.model_table(hw24)
    g_fam = next((f for f in table if f["family"] == "glimmer"), None)
    assert g_fam is not None
    models = [x["model"] for x in g_fam["sizes"]]
    for expected in ("GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S", "NVFP4", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0"):
        assert expected in models
    row_iq3s = next(x for x in g_fam["sizes"] if x["model"] == "GSQ-RCO-IQ3_S")
    assert row_iq3s["glimmer"]["recommended"] is True
    assert row_iq3s["glimmer"]["vision_device"] == "gpu"
    assert row_iq3s["glimmer"]["default_effort"] == "xhigh"
    assert row_iq3s["glimmer"]["parallel_max"] == 64
    assert "IST Austria DASLab" in (row_iq3s.get("credit") or "")


def test_packaging_glimmer_dry_run_all_platforms():
    import importlib.util
    repo_root = ROOT.parent
    build_py = repo_root / "tools" / "packaging" / "glimmer" / "build.py"
    spec = importlib.util.spec_from_file_location("glimmer_pkg_build", build_py)
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)

    combos = [
        ("cuda", "windows-x86_64", "cuda13"),
        ("cuda", "windows-x86_64", "cuda12"),
        ("cuda", "linux-x86_64", "cuda13"),
        ("cuda", "linux-x86_64", "cuda12"),
        ("cuda", "linux-aarch64", "cuda13"),
        ("hip", "windows-x86_64", None),
        ("hip", "linux-x86_64", "rx9070"),
        ("sycl", "windows-x86_64", None),
        ("sycl", "linux-x86_64", None),
        ("metal", "macos-arm64", None),
    ]
    for backend, plat, variant in combos:
        pl = B.make_plan(backend=backend, platform=plat, variant=variant, repo=repo_root, commit="a722845c7e00")
        assert pl["backend"] == backend
        assert pl["platform"] == plat
        assert pl["build_json"]["shape"] == "glimmer"
        assert pl["program"] == ("strata-glimmer.exe" if plat.startswith("windows") else "strata-glimmer")
        assert "--shape" in pl["package"] and "glimmer" in pl["package"]
        assert B.BUILD_ID_RE.match(pl["build_id"])


def test_install_glimmer_multi_gpu_writes_gpu_list_matching_gpus_2(tmp_path, monkeypatch):
    # #10990: multi-GPU install_glimmer must write cfg["gpu"] as a list matching --gpus 2
    # so serve/server_parts/engines.child_env exposes both cards via CUDA_VISIBLE_DEVICES.
    import json
    import types
    import setup as S
    from serve import server as serve_mod
    from serve.server_parts import engines

    home_dir = tmp_path / "home"
    data_dir = tmp_path / "data"
    eng_dir = tmp_path / "eng"
    model_file = tmp_path / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
    tok_dir = tmp_path / "tok"
    home_dir.mkdir()
    data_dir.mkdir()
    eng_dir.mkdir()
    tok_dir.mkdir()
    model_file.write_bytes(b"GGUF")

    monkeypatch.setattr(S, "home", lambda: home_dir)
    monkeypatch.setattr(S, "data_folder_for", lambda a: (data_dir, False))
    monkeypatch.setattr(S, "pip_install", lambda *a, **k: None)
    monkeypatch.setattr(S, "engine_step", lambda *a, **k: (None, eng_dir, {}, [], a[1], "none"))
    monkeypatch.setattr(S, "glimmer_fetch", lambda *a, **k: model_file)
    monkeypatch.setattr(S, "glimmer_fetch_optional", lambda *a, **k: None)
    monkeypatch.setattr(S, "glimmer_tokenizer_dir", lambda *a, **k: tok_dir)
    monkeypatch.setattr(S, "write_run_script", lambda *a, **k: home_dir / "run.bat")
    monkeypatch.setattr(S, "say", lambda *a, **k: None)
    monkeypatch.setattr(S, "ok", lambda *a, **k: None)
    monkeypatch.setattr(S, "step", lambda *a, **k: None)

    cards = [
        {"index": 0, "name": "RTX 3050 Ti", "vram_gb": 4.0, "arch": "86"},
        {"index": 1, "name": "RTX 5060 Ti", "vram_gb": 16.0, "arch": "120"},
        {"index": 2, "name": "RTX 4060 Ti", "vram_gb": 16.0, "arch": "89"},
    ]
    monkeypatch.setattr(S, "gpus", lambda: cards)

    a = types.SimpleNamespace(
        model="GSQ-RCO-IQ3_XXS", context=65536, parallel=1, kv="auto", vision="no",
        vision_mode=None, mtp="off", effort=None, yes=True, gpu=None, host=None,
        api_key=None, browser=False, backend=None, gguf_dir=None, models_dir=str(data_dir / "models"),
        tag=None,
    )
    gpu = {**cards[2], "count": 3}

    # Case 1: int index list [2, 1] (as passed by setup.main())
    rc = S.install_glimmer(a, "glimmer", gpu, False, [], None, [2, 1], 8080, 64.0, None)
    assert rc == 0
    cfg_files = list(home_dir.glob("strata-*.json"))
    assert len(cfg_files) == 1
    cfg = json.loads(cfg_files[0].read_text(encoding="utf-8"))
    assert "--gpus" in cfg["args"] and cfg["args"][cfg["args"].index("--gpus") + 1] == "2"
    assert cfg["gpu"] == [2, 1]
    assert cfg["gpu_order"] == "as_given"
    assert cfg["gpus_asked"] is True
    assert engines.gpu_list(cfg) == [2, 1]
    env = serve_mod.child_env(cfg)
    assert env["CUDA_VISIBLE_DEVICES"] == "2,1"

    # Case 2: single GPU on multi-GPU host keeps scalar index
    cfg_files[0].unlink()
    rc = S.install_glimmer(a, "glimmer", gpu, False, [], None, [], 8080, 64.0, None)
    assert rc == 0
    cfg1 = json.loads(list(home_dir.glob("strata-*.json"))[0].read_text(encoding="utf-8"))
    assert "--gpus" not in cfg1["args"]
    assert cfg1["gpu"] == 2
    assert engines.gpu_list(cfg1) == [2]


def test_glimmer_slot_cache_mib_forwarding(tmp_path):
    exe_with = tmp_path / "strata-glimmer"
    exe_with.write_bytes(b"\x7fELF ... --slot-cache-mib ... end")
    exe_without = tmp_path / "strata-glimmer-old"
    exe_without.write_bytes(b"\x7fELF ... old binary ... end")

    cfg = {"arch": fam.ARCH, "slot_cache_mib": 2048, "args": ["--model", "m.gguf"]}
    # Supported binary receives --slot-cache-mib 2048
    out = glimmer_kind.engine_args(cfg, str(exe_with), announce=False)
    assert out == ["--model", "m.gguf", "--slot-cache-mib", "2048"]
    # Older binary without flag is untouched
    assert glimmer_kind.engine_args(cfg, str(exe_without), announce=False) == ["--model", "m.gguf"]
    # Explicit CLI arg wins over runconfig key
    cfg_exp = {"arch": fam.ARCH, "slot_cache_mib": 2048, "args": ["--model", "m.gguf", "--slot-cache-mib", "512"]}
    assert glimmer_kind.engine_args(cfg_exp, str(exe_with), announce=False) == [
        "--model", "m.gguf", "--slot-cache-mib", "512"
    ]
    # Zero / bool / non-int ignored
    for bad in (0, -1, True, "1024", None):
        c = {"arch": fam.ARCH, "args": ["--model", "m.gguf"]}
        if bad is not None:
            c["slot_cache_mib"] = bad
        assert glimmer_kind.engine_args(c, str(exe_with), announce=False) == ["--model", "m.gguf"]
    # glimmer_fit.launch_plan forwards slot_cache_mib when > 0
    m = tmp_path / "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
    m.write_bytes(b"GGUF")
    lp = fit.launch_plan(m, 24.0, 64.0, slot_cache_mib=4096, vision=False)
    assert lp[lp.index("--slot-cache-mib") + 1] == "4096"
    lp_off = fit.launch_plan(m, 24.0, 64.0, slot_cache_mib=0, vision=False)
    assert "--slot-cache-mib" not in lp_off
