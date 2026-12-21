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
    assert fam.GSQ_REPO == "ca92cfea/tmp-dec-26-muse"
    assert fam.UNSLOTH_REPO == "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    assert fam.COMPANION_REPO == "meta-models/Muse-Glimmer-1.5-30B-GGUF"
    assert fam.GSQ_BUILDS == ("GSQ-RCO-2.5", "GSQ-RCO-2.75", "GSQ-RCO-3.0", "GSQ-RCO-3.25")
    # Ordering policy: ISTA-DASLab GSQ-RCO -> Unsloth -> Meta official
    assert fam.BUILDS[:4] == fam.GSQ_BUILDS
    assert "NVFP4" in fam.UNSLOTH_BUILDS
    assert "UD-Q4_K_XL" in fam.UNSLOTH_BUILDS
    assert "UD-Q5_K_XL" in fam.UNSLOTH_BUILDS
    assert "UD-Q6_K_XL" in fam.UNSLOTH_BUILDS
    assert "UD-IQ4_XS" in fam.UNSLOTH_BUILDS
    assert "Q8_0" in fam.UNSLOTH_BUILDS
    # Friendly aliases resolve cleanly
    assert fam.resolve_build("UD-Q4_K_M") == "UD-Q4_K_XL"
    assert fam.resolve_build("UD-Q8_K_XL") == "Q8_0"
    assert fam.resolve_build("2.5") == "GSQ-RCO-2.5"
    # Repo lookup routes every tier to its own HF repo
    assert fam.build_repo("GSQ-RCO-3.25")[0] == fam.GSQ_REPO
    assert fam.build_repo("UD-Q4_K_XL")[0] == fam.UNSLOTH_REPO
    assert fam.build_repo("INT4-Q4_K")[0] == fam.COMPANION_REPO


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
    assert p8.build == "GSQ-RCO-2.5" and not p8.use_dflash and p8.vision_mode == "cpu"

    p12_25 = fit.plan(12, 32, build="GSQ-RCO-2.5")
    assert p12_25.use_dflash is True and p12_25.vision_mode == "cpu" and p12_25.host_selector == "1"

    p12_325 = fit.plan(12, 32, build="GSQ-RCO-3.25")
    assert p12_325.use_dflash is False  # 12 GB gate: 3.25 + draft spills FFN

    p16 = fit.plan(16, 32)
    assert p16.build == "GSQ-RCO-3.0" and p16.use_dflash is True and p16.vision_mode == "cpu"

    p24 = fit.plan(24, 64)
    assert p24.build == "GSQ-RCO-3.25" and p24.use_dflash is True and p24.vision_mode == "gpu"

    p32 = fit.plan(32, 64)
    assert p32.build == "UD-Q6_K_XL" and p32.use_dflash is True and p32.vision_mode == "gpu"

    p119 = fit.plan(119, 119, is_uma=True)
    assert p119.build == "Q8_0" and p119.use_dflash is True and p119.vision_mode == "gpu"


def test_shape_engine_and_serve_adapters():
    assert shape_engine.GLIMMER_SHAPE in shape_engine.CUSTOM_SHAPES
    assert shape_engine.exe_name("glimmer", target="linux-x86_64") == "strata-glimmer"
    assert shape_engine.exe_name("glimmer", target="windows-x86_64") == "strata-glimmer.exe"
    assert ctrl_models.context_flags("muse-glimmer")[0] == "--ctx"
    assert glimmer_kind.is_glimmer({"exe": "component:strata-glimmer"})
    assert glimmer_kind.is_glimmer({"arch": "muse-glimmer"})
    assert glimmer_kind.is_glimmer_exe("C:\\bin\\strata-glimmer.exe")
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
    assert fam.released() is False
    assert fam.shown() is False
    monkeypatch.setenv("STRATA_GLIMMER_SHOW", "1")
    assert fam.shown() is True
    monkeypatch.setenv("STRATA_GLIMMER_SOURCE", "https://example.invalid/glimmer")
    assert fam.sources("GSQ-RCO-2.5") == ["https://example.invalid/glimmer/2.5.gguf"]
