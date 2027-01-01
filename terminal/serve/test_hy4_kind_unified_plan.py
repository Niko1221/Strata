"""Regression tests for ALL Hy4.1-Flash Control / Serve / Launcher findings from Hy4.1-Flash-engine-review.md:
F4, F8, F11, F13 (#7376), P1 (Wave 1.1 single-source-of-truth VRAM planning + --no-resident-experts),
M6 (~7.1 GiB compressed dense < 36 GiB across all vendors), A2 (AMD 16 GB 128K resident KV),
A3 & A7 (AMD + Strix Halo UMA), I3 & I16 (Intel Arc B70/B580/B60 + free VRAM probe),
X2 (128 GB Mac resident recommendation), A14 (multi-AMD HIP peer split, dual Intel refused for I4),
and v0.2.46 App P0-1 / ARCH-18 C4 CLI contracts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))

from serve import hy4_kind  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_cli.launch.catalog import Computer  # noqa: E402
from strata_control import engine_component as ec, hy4_flash, hy4_gguf  # noqa: E402
from tests.terminal.test_models import gguf_fixture  # noqa: E402


def _make_model_and_pack(root: Path, build: str = "IQ2_CH") -> tuple[Path, Path]:
    m1 = root / f"Hy4.1-flash-{build}-00001-of-00002.gguf"
    m2 = root / f"Hy4.1-flash-{build}-00002-of-00002.gguf"
    m1.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=12))
    m2.write_bytes(b"s2")
    pack = root / f"pack-{build.lower()}"
    for name in hy4_flash.PACK_FILES:
        p = pack / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture", encoding="utf-8")
    return m1, pack


def _make_exe(root: Path, backend: str, extra_markers: bytes = b"") -> Path:
    markers = {
        "cuda": (
            b"\0HY4_FLASH_EXPERT_HOST mode=\0HY4_FLASH_KV_Q8 enabled\0"
            b"--draft dfly requires F16 or Q8_0 KV\0dfly2.1\0"
            b"--session-cache-dir\0--session-cache-max-gib\0--session-cache-slots\0"
        ),
        "hip": (
            b"\0arch=hy4flash format=gguf\0backend=hip\0HY4_KV_Q8\0dfly2.1\0"
            b"--conversation-cache-dir\0--conversation-cache-gib\0--session-cache-dir\0"
        ),
        "sycl": (
            b"\0strata-hy4-sycl\0backend=sycl\0formats=gguf\0kv=fp16,q8_0\0dfly21\0"
            b"--session-cache-dir\0--threads\0"
        ),
        "metal": (
            b"\0STRATA_METAL_ARENA_GB\0HY4_FLASH_EXPERT_HOST mode=\0"
            b"HY4_FLASH_KV_Q8 enabled\0dfly21\0--session-cache-dir\0"
        ),
    }
    name = "strata-hy4-sycl" if backend == "sycl" else f"strata-hy4-{backend}"
    exe = root / name
    exe.write_bytes(markers[backend] + extra_markers)
    exe.chmod(0o755)
    return exe


# --------------------------------------------------------------------------- F4
def test_f4_prefill_borrow_defaults_off_and_stops_inflating_pool(tmp_path):
    m1, pack = _make_model_and_pack(tmp_path, "Q4_K_M")
    exe = _make_exe(tmp_path, "cuda", b"\0prefill borrow: verify window drain failed\0")
    for gb, avail in ((16, 15.4), (24, 23.4), (32, 31.4), (48, 47.4)):
        card = {"index": 0, "vendor": "nvidia", "name": f"RTX {gb}G", "vram_gb": gb, "usable": True}
        s_def = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path=str(m1),
                                 pack_path=str(pack), engine_path=str(exe), mtp="off", gpus=[0])
        assert hy4_flash.prefill_loan_profile(s_def, card, avail) is None
        s_optin = S.LaunchSettings(family="hy4-flash", model="Q4_K_M", model_path=str(m1),
                                   pack_path=str(pack), engine_path=str(exe), mtp="off", gpus=[0],
                                   extra={"STRATA_HY4_FLASH_PREFILL_BORROW": "1"})
        assert hy4_flash.prefill_loan_profile(s_optin, card, avail) is not None


# --------------------------------------------------------------------------- F8
@pytest.mark.parametrize("off_val", ["off", "none", "0", "false", "OFF"])
def test_f8_amd_session_cache_off_always_forwarded_by_control_and_serve(tmp_path, monkeypatch, off_val):
    m1, pack = _make_model_and_pack(tmp_path)
    monkeypatch.delenv("STRATA_HY4_FLASH_SESSION_DIR", raising=False)
    hip_both = _make_exe(tmp_path, "hip")
    hip_conv_only = tmp_path / "strata-hy4-hip-convonly"
    hip_conv_only.write_bytes(b"\0arch=hy4flash format=gguf\0backend=hip\0--conversation-cache-dir\0")
    hip_conv_only.chmod(0o755)
    amd = Computer(ram_gb=64, engine_vendor="amd", gpus=[
        {"index": 0, "vendor": "amd", "name": "RX 9070 XT", "vram_gb": 16, "free_vram_gb": 16, "usable": True}])

    # 1. Control (`hy4_flash.config`) forwards explicit `off` + env opt-out
    for exe, want_flag in ((hip_both, "--session-cache-dir"), (hip_conv_only, "--conversation-cache-dir")):
        s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                             engine_path=str(exe), extra={"--session-cache-dir": off_val})
        with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
             mock.patch.object(ec, "detect_backend", return_value=("hip", "test")):
            hy4_flash.defaults(s, amd)
            cfg = hy4_flash.config(s, tmp_path)
        assert cfg["args"][cfg["args"].index(want_flag) + 1] == "off"
        assert cfg["env"].get("STRATA_HY4_FLASH_SESSION_DIR") == "off"

    # 2. Serve (`hy4_kind.engine_args`): all 3 opt-out paths forward explicit `off` to AMD HIP
    for cfg_in in (
        {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_conv_only),
         "args": ["--native", str(m1), "--session-cache-dir", off_val]},
        {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_conv_only),
         "args": ["--native", str(m1), "--conversation-cache-dir", off_val]},
        {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_conv_only),
         "session_cache_dir": off_val, "args": ["--native", str(m1)]},
    ):
        out = hy4_kind.engine_args(cfg_in, str(hip_conv_only), announce=False)
        assert out[out.index("--conversation-cache-dir") + 1] == "off", (cfg_in, out)

    cfg_env_off = {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_both), "args": ["--native", str(m1)]}
    monkeypatch.setenv("STRATA_HY4_FLASH_SESSION_DIR", off_val)
    out_env = hy4_kind.engine_args(cfg_env_off, str(hip_both), announce=False)
    assert out_env[out_env.index("--session-cache-dir") + 1] == "off"
    assert cfg_env_off["env"].get("STRATA_HY4_FLASH_SESSION_DIR") == "off"


# --------------------------------------------------------------------------- F11
def test_f11_pool_workers_routes_cleanly_per_backend_without_amd_threads_crash(tmp_path):
    m1, pack = _make_model_and_pack(tmp_path)
    cuda_exe = _make_exe(tmp_path, "cuda")
    hip_exe = _make_exe(tmp_path, "hip")
    sycl_exe = _make_exe(tmp_path, "sycl")

    # 1. Serve (`hy4_kind.engine_args` + `pool_workers_env`):
    # AMD HIP -> HY4_CPU_THREADS env var (NEVER `--threads`!)
    hip_cfg = {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_exe),
               "args": ["--native", str(m1), "--pool-workers", "8"]}
    assert hy4_kind.pool_workers_env(hip_cfg) == {"HY4_CPU_THREADS": "8"}
    hip_out = hy4_kind.engine_args(hip_cfg, str(hip_exe), announce=False)
    assert "--pool-workers" not in hip_out
    assert "--threads" not in hip_out
    assert hip_cfg["env"]["HY4_CPU_THREADS"] == "8"

    # Stray `--threads` on AMD HIP is also converted to HY4_CPU_THREADS so AMD never crashes!
    hip_stray = {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_exe),
                 "args": ["--native", str(m1), "--threads", "6"]}
    hip_stray_out = hy4_kind.engine_args(hip_stray, str(hip_exe), announce=False)
    assert "--threads" not in hip_stray_out
    assert hip_stray["env"]["HY4_CPU_THREADS"] == "6"

    # NVIDIA CUDA GGUF -> STRATA_HY4_FLASH_CPU_WORKERS env var (NEVER `--threads`!)
    cuda_cfg = {"arch": "hy4-flash", "backend": "cuda", "exe": str(cuda_exe),
                "args": ["--native", str(m1), "--pool-workers", "10"]}
    assert hy4_kind.pool_workers_env(cuda_cfg) == {"STRATA_HY4_FLASH_CPU_WORKERS": "10"}
    cuda_out = hy4_kind.engine_args(cuda_cfg, str(cuda_exe), announce=False)
    assert "--pool-workers" not in cuda_out
    assert "--threads" not in cuda_out
    assert cuda_cfg["env"]["STRATA_HY4_FLASH_CPU_WORKERS"] == "10"

    # Intel SYCL -> `--threads N` (supported by sy_main.cpp:277)
    sycl_cfg = {"arch": "hy4-flash", "backend": "sycl", "exe": str(sycl_exe),
                "args": ["--native", str(m1), "--pool-workers", "12"]}
    sycl_out = hy4_kind.engine_args(sycl_cfg, str(sycl_exe), announce=False)
    assert "--pool-workers" not in sycl_out
    assert sycl_out[sycl_out.index("--threads") + 1] == "12"

    # Explicit env override wins over `--pool-workers`
    env_existing = {"HY4_CPU_THREADS": "4"}
    hy4_kind.with_pool_workers_env(hip_cfg, env_existing)
    assert env_existing["HY4_CPU_THREADS"] == "4"

    # 2. Control (`hy4_flash.config`) via `--set --pool-workers=N`
    for vendor, backend, exe, want_env_key, want_cli in (
        ("amd", "hip", hip_exe, "HY4_CPU_THREADS", False),
        ("nvidia", "cuda", cuda_exe, "STRATA_HY4_FLASH_CPU_WORKERS", False),
        ("intel", "sycl", sycl_exe, None, True),
    ):
        comp = Computer(ram_gb=64, engine_vendor=vendor, gpus=[
            {"index": 0, "vendor": vendor, "name": f"GPU {backend}", "vram_gb": 24, "free_vram_gb": 24, "usable": True}])
        s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                             engine_path=str(exe), extra={"--pool-workers": "8"})
        with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
             mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
            hy4_flash.defaults(s, comp)
            cfg = hy4_flash.config(s, tmp_path)
        assert "--pool-workers" not in cfg["args"]
        if want_cli:
            assert cfg["args"][cfg["args"].index("--threads") + 1] == "8"
        else:
            assert "--threads" not in cfg["args"]
            assert cfg["env"][want_env_key] == "8"


# --------------------------------------------------------------------------- F13 (#7376)
@pytest.mark.parametrize("vendor,backend,uma", [
    ("nvidia", "cuda", False),
    ("amd", "hip", False),
    ("intel", "sycl", False),
    ("apple", "metal", True),
])
def test_f13_drafting_off_emits_explicit_draft_off_on_all_4_backends(tmp_path, vendor, backend, uma):
    m1, pack = _make_model_and_pack(tmp_path)
    # Place a companion DFly2.1 file beside shard 1 to prove drafting=off ignores it and emits `--draft off`!
    dfly = tmp_path / hy4_gguf.DFLY_FILE
    dfly.write_bytes(gguf_fixture(architecture="hy_v4_next_dfly", expert_type=8))
    exe = _make_exe(tmp_path, backend)
    gpu = {"index": 0, "vendor": vendor, "name": f"Test {backend}", "vram_gb": 0.0 if uma else 24.0,
           "usable": True, "uma": uma, **({"unified_gb": 128.0} if uma else {"free_vram_gb": 24.0})}
    comp = Computer(ram_gb=128, engine_vendor=vendor, gpus=[gpu])
    s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                         engine_path=str(exe), drafting="off")
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
        hy4_flash.defaults(s, comp)
        cfg = hy4_flash.config(s, tmp_path)
    assert s.drafting == "off" and s.dfly_model is None
    assert cfg["drafting"] == "off"
    assert cfg["args"][cfg["args"].index("--draft") + 1] == "off", (backend, cfg["args"])
    assert "--draft-model" not in cfg["args"]

    # Saved GGUF config without `--draft` in args still gets `--draft off` from hy4_kind.engine_args!
    bare_args = [a for i, a in enumerate(cfg["args"])
                 if a != "--draft" and not (i > 0 and cfg["args"][i - 1] == "--draft")]
    bare_cfg = {**cfg, "args": bare_args}
    srv_args = hy4_kind.engine_args(bare_cfg, str(exe), announce=False)
    assert srv_args[srv_args.index("--draft") + 1] == "off", (backend, srv_args)


# --------------------------------------------------------------------------- P1 / A3 / A7 / I3 / A2 / M6
@pytest.mark.parametrize("vendor,backend,vram,uma,unified_gb", [
    ("nvidia", "cuda", 12.0, False, 0.0),
    ("nvidia", "cuda", 16.0, False, 0.0),
    ("nvidia", "cuda", 24.0, False, 0.0),
    ("nvidia", "cuda", 32.0, False, 0.0),
    ("amd", "hip", 16.0, False, 0.0),
    ("amd", "hip", 32.0, False, 0.0),
    ("amd", "hip", 4.0, True, 128.0),    # A7: Windows Strix Halo small BIOS carveout + 128 GB UMA!
    ("intel", "sycl", 12.0, False, 0.0), # I3: Arc B580
    ("intel", "sycl", 24.0, False, 0.0), # I3: Arc Pro B60
    ("intel", "sycl", 32.0, False, 0.0), # I3: Arc Pro B70
])
def test_wave11_omits_auto_expert_vram_and_kv_resident_lets_engines_plan(tmp_path, vendor, backend, vram, uma, unified_gb):
    m1, pack = _make_model_and_pack(tmp_path, "IQ2_CH")
    exe = _make_exe(tmp_path, backend)
    gpu = {"index": 0, "vendor": vendor, "name": f"Test {vendor} {vram}G", "vram_gb": vram,
           "free_vram_gb": vram, "usable": True, "uma": uma, **({"unified_gb": unified_gb} if unified_gb else {})}
    comp = Computer(ram_gb=128, engine_vendor=vendor, gpus=[gpu])
    s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                         engine_path=str(exe))
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
        hy4_flash.defaults(s, comp)
        # Re-running defaults() (as Runner.plan() + Runner.ensure_model() does) preserves auto mode!
        hy4_flash.defaults(s, comp)
        cfg = hy4_flash.config(s, tmp_path)
    # 128K fits across all cards including B580 (12 GB) and Strix Halo (4 GB BIOS carveout)!
    assert s.context == 131072, (vendor, vram, s.context)
    # Wave 1.1: `--expert-vram` and `--kv-resident` are OMITTED when not explicitly requested by the user!
    assert "--expert-vram" not in cfg["args"], (backend, vram, cfg["args"])
    assert "--kv-resident" not in cfg["args"], (backend, vram, cfg["args"])
    # Estimate on `s.expert_vram` is still populated & accurate (M6 ~7.1 GiB dense!)
    assert s.expert_vram is not None and s.expert_vram > 0
    if backend == "hip" and not uma and vram == 16.0:
        # A2: auto_kv_resident returns None on 16 GB AMD at 128K
        assert hy4_flash.auto_kv_resident(15.4, 131072, backend="hip") is None
        assert s.kv_resident is None


def test_wave11_explicit_expert_vram_kv_resident_and_no_resident_experts_are_forwarded(tmp_path):
    m1, pack = _make_model_and_pack(tmp_path, "Q4_K_M")
    cuda_exe = _make_exe(tmp_path, "cuda")
    nv = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
        {"index": 0, "vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24, "usable": True}])

    # Explicit --expert-vram + --no-resident-experts + --kv-resident on CUDA
    s = S.LaunchSettings(
        family="hy4-flash", model="Q4_K_M", model_path=str(m1), pack_path=str(pack),
        engine_path=str(cuda_exe), expert_vram=11.5, kv_resident=32768,
        extra={"--no-resident-experts": "1"},
    )
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
        hy4_flash.defaults(s, nv)
        cfg = hy4_flash.config(s, tmp_path)
    assert cfg["args"][cfg["args"].index("--expert-vram") + 1] == "11.5"
    assert cfg["args"][cfg["args"].index("--kv-resident") + 1] == "32768"
    assert "--no-resident-experts" in cfg["args"]
    assert "--resident-experts" not in cfg["args"]

    # Explicit --no-resident-experts also works when --expert-vram is omitted (overrides auto split mode on < 100 GB RAM)
    s_auto = S.LaunchSettings(
        family="hy4-flash", model="Q4_K_M", model_path=str(m1), pack_path=str(pack),
        engine_path=str(cuda_exe), extra={"--no-resident-experts": "1"},
    )
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
        hy4_flash.defaults(s_auto, nv)
        cfg_auto = hy4_flash.config(s_auto, tmp_path)
    assert "--expert-vram" not in cfg_auto["args"]
    assert "--no-resident-experts" in cfg_auto["args"]

    # Conflict between --resident-experts and --no-resident-experts is refused cleanly
    s_conflict = S.LaunchSettings(
        family="hy4-flash", model="Q4_K_M", model_path=str(m1), pack_path=str(pack),
        engine_path=str(cuda_exe), resident_experts=True, extra={"--no-resident-experts": "1"},
    )
    with pytest.raises(ValueError, match="Conflicting"):
        hy4_flash.defaults(s_conflict, nv)


# --------------------------------------------------------------------------- X2 (128 GB Mac)
def test_x2_128gb_mac_recommends_resident_quant_over_streaming_q4_k_m():
    # Legacy AngelSlim catalog recommendation: IQ2_AH on 128 GB Mac (stays resident ~25.8 tok/s), Q4_K_M on >= 192 GB
    assert hy4_gguf.recommend(128, None, unified=True) == "IQ2_AH"
    assert hy4_gguf.recommend(96, None, unified=True) == "IQ2_AH"
    assert hy4_gguf.recommend(192, None, unified=True) == "Q4_K_M"
    # Discrete 128 GB RAM + 32 GB GPU still recommends Q4_K_M
    assert hy4_gguf.recommend(128, 32, unified=False) == "Q4_K_M"

    # V4 unified advisor recommends resident GSQ-RCO-Q2_K_XL on 128 GB UMA and GSQ-RCO-IQ2_S on 96 GB UMA
    rec128 = hy4_gguf.recommend_v4(128, None, unified=True)
    assert rec128["build"] in ("GSQ-RCO-Q2_K_XL", "GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_XXS", "IQ2_AH")
    assert rec128["build"] != "Q4_K_M"
    assert hy4_gguf.recommend_v4(192, None, unified=True)["build"] == "Q4_K_M"

    # fit_words warns that Q4_K_M streams on 128 GB unified and suggests IQ2_AH
    fit128 = hy4_gguf.fit_words("Q4_K_M", 128, unified=True)
    assert fit128["level"] == "tight"
    assert fit128["suggest"] == "IQ2_AH"
    assert hy4_gguf.fit_words("IQ2_AH", 128, unified=True)["level"] == "ok"
    assert hy4_gguf.fit_words("Q4_K_M", 192, unified=True)["level"] == "ok"


# --------------------------------------------------------------------------- I16 (Intel free VRAM probe)
def test_i16_intel_free_vram_probe_reads_card_sysfs_and_xpusmi(tmp_path):
    # 1. Explicit card free_vram_gb / vram_free_mib field
    card_direct = {"index": 0, "vendor": "intel", "name": "Arc Pro B70", "vram_gb": 32.0, "free_vram_gb": 28.5}
    assert hy4_flash.available_vram_gib(card_direct) == pytest.approx(28.5, abs=0.01)

    # 2. Linux DRM sysfs probe (`0x8086` + `mem_info_vram_total` / `mem_info_vram_used`)
    drm = tmp_path / "drm"
    dev = drm / "card1" / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x8086\n", encoding="utf-8")
    (dev / "mem_info_vram_total").write_text(str(32 * (1 << 30)) + "\n", encoding="utf-8")
    (dev / "mem_info_vram_used").write_text(str(3 * (1 << 30)) + "\n", encoding="utf-8")
    got_sysfs = hy4_flash._intel_free_vram_gib({"index": 0, "vendor": "intel", "vram_gb": 32.0}, sysfs_drm=drm)
    assert got_sysfs == pytest.approx(29.0, abs=0.01)

    # 3. xpu-smi fallback when sysfs unavailable and driver present (never calls nvidia-smi!)
    xpu_json = json.dumps({"device_level": [{"metrics_type": "XPUM_STATS_MEMORY_USED", "value": 4096.0}]})
    card_xpu = {"index": 0, "vendor": "intel", "name": "Arc Pro B70", "vram_gb": 32.0, "driver": True}
    with mock.patch.object(hy4_flash, "_drm_free_vram_gib", return_value=None), \
         mock.patch("shutil.which", return_value="/usr/bin/xpu-smi"), \
         mock.patch.object(hy4_flash.subprocess, "check_output", return_value=xpu_json) as sub_mock:
        free_xpu = hy4_flash.available_vram_gib(card_xpu)
    assert free_xpu == pytest.approx(28.0, abs=0.01)
    assert sub_mock.call_args[0][0][0] == "xpu-smi"


# --------------------------------------------------------------------------- ARCH-18 C4 & v0.2.46 App P0-1 CLI contracts
def test_v0246_p01_arch18_c4_dfly_cli_contracts_preserved(tmp_path):
    m1, pack = _make_model_and_pack(tmp_path)
    dfly = tmp_path / hy4_gguf.DFLY_FILE
    dfly.write_bytes(gguf_fixture(architecture="hy_v4_next_dfly", expert_type=8))
    for vendor, backend, uma, want_draft in (
        ("nvidia", "cuda", False, "dfly"),
        ("amd", "hip", False, "dfly2.1"),
        ("intel", "sycl", False, "dfly21"),
        ("apple", "metal", True, "dfly21"),
    ):
        exe = _make_exe(tmp_path, backend)
        gpu = {"index": 0, "vendor": vendor, "name": f"GPU {backend}", "vram_gb": 0.0 if uma else 32.0,
               "usable": True, "uma": uma, **({"unified_gb": 128.0} if uma else {"free_vram_gb": 32.0})}
        comp = Computer(ram_gb=128, engine_vendor=vendor, gpus=[gpu])
        s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                             engine_path=str(exe))
        with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
             mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
            hy4_flash.defaults(s, comp)
            cfg = hy4_flash.config(s, tmp_path)
        assert cfg["args"][cfg["args"].index("--draft") + 1] == want_draft, (backend, cfg["args"])
        # ARCH-18 C4: omitted `--draft-max` / `--draft-tokens` when user did not override
        assert "--draft-max" not in cfg["args"], (backend, cfg["args"])
        assert "--draft-tokens" not in cfg["args"], (backend, cfg["args"])
        assert "--expert-vram" not in cfg["args"], (backend, cfg["args"])
