"""Unit tests for ARCH-15 Unified 3-Tier Session Offloading (VRAM <-> RAM <-> NVMe SSD)
default-ON wiring across Hy4.1-Flash Control (`hy4_flash.py`) & Serve (`hy4_kind.py`)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from serve import hy4_kind  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_cli.launch.catalog import Computer  # noqa: E402
from strata_control import engine_component as ec, hy4_flash  # noqa: E402
from tests.terminal.test_models import gguf_fixture  # noqa: E402


def _make_fake_engine(path: Path, markers: bytes) -> Path:
    path.write_bytes(b"\0HY4_FLASH_EXPERT_HOST mode=\0" + markers)
    path.chmod(0o755)
    return path


def _make_model_and_pack(root: Path):
    m1 = root / "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"
    m2 = root / "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf"
    m1.write_bytes(gguf_fixture(architecture="hy_v4_flash", expert_type=12))
    m2.write_bytes(b"s2")
    pack = root / "pack"
    for name in hy4_flash.PACK_FILES:
        p = pack / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture", encoding="utf-8")
    return m1, pack


def test_default_on_session_cache_dir_sandbox_isolation_all_4_backends(tmp_path, monkeypatch):
    """Zero user env vars: resolves `<data_dir>/sessions/hy4-flash` (respecting --data-dir / STRATA_HOME / LOCALAPPDATA)
    and emits `--session-cache-dir` on CUDA/SYCL/Metal and `--conversation-cache-dir` on HIP when supported."""
    m1, pack = _make_model_and_pack(tmp_path)
    data_dir = tmp_path / "sandbox-data"
    monkeypatch.delenv("STRATA_HY4_FLASH_SESSION_DIR", raising=False)
    monkeypatch.delenv("STRATA_DATA_DIR", raising=False)
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "strata-home"))

    cases = (
        ("nvidia", "cuda", b"--session-cache-dir\0--session-cache-max-gib\0--session-cache-slots\0", "--session-cache-dir"),
        ("amd", "hip", b"backend=hip\0--conversation-cache-dir\0--conversation-cache-gib\0", "--conversation-cache-dir"),
        ("intel", "sycl", b"strata-hy4-sycl\0--session-cache-dir\0", "--session-cache-dir"),
        ("apple", "metal", b"STRATA_METAL_ARENA_GB\0--session-cache-dir\0", "--session-cache-dir"),
    )
    for vendor, backend, markers, want_flag in cases:
        exe = _make_fake_engine(tmp_path / f"strata-hy4-{backend}", markers)
        comp = Computer(ram_gb=64, engine_vendor=vendor, gpus=[
            {"index": 0, "vendor": vendor, "name": f"Test {backend}", "vram_gb": 24,
             "uma": backend == "metal", "usable": True}])
        s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1),
                             pack_path=str(pack), data_dir=str(data_dir), engine_path=str(exe),
                             context=8192, expert_vram=8.0)
        with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
             mock.patch.object(ec, "detect_backend", return_value=(backend, "test")):
            hy4_flash.defaults(s, comp)
            cfg = hy4_flash.config(s, tmp_path)
        assert cfg["env"] == {} or (backend == "hip" and cfg["env"] == {"HY4_KV_Q8": "1"})
        assert want_flag in cfg["args"], (backend, cfg["args"])
        got_dir = Path(cfg["args"][cfg["args"].index(want_flag) + 1])
        assert got_dir == (data_dir / "sessions" / "hy4-flash").resolve()

    # Without --data-dir, respects STRATA_HOME for sandbox isolation
    s_home = S.LaunchSettings(family="hy4-flash")
    assert hy4_flash.session_cache_dir(s_home) == (tmp_path / "strata-home" / "sessions" / "hy4-flash").resolve()


@pytest.mark.parametrize("off_token", ["off", "none", "0", "OFF", "False"])
def test_explicit_opt_out_disables_ssd_tier_cleanly(tmp_path, monkeypatch, off_token):
    m1, pack = _make_model_and_pack(tmp_path)
    monkeypatch.delenv("STRATA_HY4_FLASH_SESSION_DIR", raising=False)
    cuda_exe = _make_fake_engine(tmp_path / "strata-hy4-cuda", b"--session-cache-dir\0--session-cache-max-gib\0")
    hip_exe = _make_fake_engine(tmp_path / "strata-hy4-hip", b"backend=hip\0--conversation-cache-dir\0")

    nv = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
        {"index": 0, "vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24, "usable": True}])
    s_cuda = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                              engine_path=str(cuda_exe), context=8192, expert_vram=8.0,
                              extra={"--session-cache-dir": off_token})
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
        hy4_flash.defaults(s_cuda, nv)
        cfg_cuda = hy4_flash.config(s_cuda, tmp_path)
    # CUDA explicitly forwards `--session-cache-dir off` so C++ does not auto-enable default fallback dir
    assert cfg_cuda["args"][cfg_cuda["args"].index("--session-cache-dir") + 1] == "off"

    amd = Computer(ram_gb=64, engine_vendor="amd", gpus=[
        {"index": 0, "vendor": "amd", "name": "RX 9070 XT", "vram_gb": 16, "usable": True}])
    s_hip = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                             engine_path=str(hip_exe), context=8192, expert_vram=8.0,
                             extra={"--session-cache-dir": off_token})
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("hip", "test")):
        hy4_flash.defaults(s_hip, amd)
        cfg_hip = hy4_flash.config(s_hip, tmp_path)
    # F8: AMD HIP MUST receive explicit `off` (plus STRATA_HY4_FLASH_SESSION_DIR=off) so
    # hy4_convcache_3tier.h never falls back to its default SSD folder when the user said OFF!
    assert cfg_hip["args"][cfg_hip["args"].index("--conversation-cache-dir") + 1] == "off"
    assert cfg_hip["env"].get("STRATA_HY4_FLASH_SESSION_DIR") == "off"

    # When HIP binary advertises `--session-cache-dir`, emits `--session-cache-dir off` directly
    hip_exe2 = _make_fake_engine(tmp_path / "strata-hy4-hip-v2", b"backend=hip\0--session-cache-dir\0--conversation-cache-dir\0")
    s_hip2 = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                              engine_path=str(hip_exe2), context=8192, expert_vram=8.0,
                              extra={"--session-cache-dir": off_token})
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("hip", "test")):
        hy4_flash.defaults(s_hip2, amd)
        cfg_hip2 = hy4_flash.config(s_hip2, tmp_path)
    assert cfg_hip2["args"][cfg_hip2["args"].index("--session-cache-dir") + 1] == "off"
    assert cfg_hip2["env"].get("STRATA_HY4_FLASH_SESSION_DIR") == "off"


def test_legacy_binaries_never_receive_unknown_session_cache_flags(tmp_path, monkeypatch):
    """Older engine binaries lacking `--session-cache-dir` / `--conversation-cache-dir` must NEVER get the flag."""
    m1, pack = _make_model_and_pack(tmp_path)
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "home"))
    old_cuda = _make_fake_engine(tmp_path / "strata-old-cuda", b"HY4_FLASH_KV_Q8 enabled\0")
    old_hip = _make_fake_engine(tmp_path / "strata-old-hip", b"backend=hip\0HY4_KV_Q8\0")

    nv = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
        {"index": 0, "vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24, "usable": True}])
    s_old = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                             engine_path=str(old_cuda), context=8192, expert_vram=8.0)
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
        hy4_flash.defaults(s_old, nv)
        cfg_old = hy4_flash.config(s_old, tmp_path)
    assert "--session-cache-dir" not in cfg_old["args"]

    # hy4_kind.engine_args also strips stale/manual --session-cache-dir from old binaries and never injects it!
    cfg_old_kind = {
        "arch": "hy4-flash", "backend": "cuda", "exe": str(old_cuda),
        "args": ["--native", str(m1), "--context", "8192", "--session-cache-dir", str(tmp_path / "s"),
                 "--session-cache-max-gib", "16"],
    }
    got_old_cuda = hy4_kind.engine_args(cfg_old_kind, str(old_cuda), announce=False)
    assert "--session-cache-dir" not in got_old_cuda
    assert "--session-cache-max-gib" not in got_old_cuda

    cfg_old_hip = {
        "arch": "hy4-flash", "backend": "hip", "exe": str(old_hip),
        "args": ["--native", str(m1), "--context", "8192"],
    }
    got_old_hip = hy4_kind.engine_args(cfg_old_hip, str(old_hip), announce=False)
    assert "--conversation-cache-dir" not in got_old_hip
    assert "--session-cache-dir" not in got_old_hip


def test_hy4_kind_injects_and_translates_session_cache_flags_by_backend(tmp_path, monkeypatch):
    """`hy4_kind.engine_args` auto-wires `--session-cache-dir` / `--conversation-cache-dir` via `engine_has_text`,
    translates `--session-cache-dir` + `--session-cache-max-gib` for HIP, and honors opt-out."""
    data_dir = tmp_path / "data"
    want_dir = str((data_dir / "sessions" / "hy4-flash").resolve())
    monkeypatch.delenv("STRATA_HY4_FLASH_SESSION_DIR", raising=False)

    cuda_exe = _make_fake_engine(tmp_path / "strata-hy4", b"--session-cache-dir\0--session-cache-max-gib\0--session-cache-slots\0")
    hip_exe = _make_fake_engine(tmp_path / "strata-hy4-hip", b"backend=hip\0--conversation-cache-dir\0--conversation-cache-gib\0")
    sycl_exe = _make_fake_engine(tmp_path / "strata-hy4-sycl", b"strata-hy4-sycl\0--session-cache-dir\0")

    # 1. CUDA auto-injects default-ON --session-cache-dir
    got_cuda = hy4_kind.engine_args(
        {"arch": "hy4-flash", "backend": "cuda", "exe": str(cuda_exe), "data_dir": str(data_dir),
         "args": ["--native", "m.gguf", "--context", "131072"]},
        str(cuda_exe), announce=False,
    )
    assert got_cuda[got_cuda.index("--session-cache-dir") + 1] == want_dir

    # 2. HIP auto-injects --conversation-cache-dir AND translates explicit --session-cache-dir / --session-cache-max-gib
    got_hip = hy4_kind.engine_args(
        {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_exe), "data_dir": str(data_dir),
         "args": ["--native", "m.gguf", "--context", "131072"]},
        str(hip_exe), announce=False,
    )
    assert got_hip[got_hip.index("--conversation-cache-dir") + 1] == want_dir

    custom_dir = str((tmp_path / "custom-hip").resolve())
    got_hip_tr = hy4_kind.engine_args(
        {"arch": "hy4-flash", "backend": "hip", "exe": str(hip_exe),
         "args": ["--native", "m.gguf", "--session-cache-dir", custom_dir, "--session-cache-max-gib", "12"]},
        str(hip_exe), announce=False,
    )
    assert "--session-cache-dir" not in got_hip_tr
    assert got_hip_tr[got_hip_tr.index("--conversation-cache-dir") + 1] == custom_dir
    assert got_hip_tr[got_hip_tr.index("--conversation-cache-gib") + 1] == "12"

    # 3. SYCL auto-injects --session-cache-dir once binary advertises it
    got_sycl = hy4_kind.engine_args(
        {"arch": "hy4-flash", "backend": "sycl", "exe": str(sycl_exe), "data_dir": str(data_dir),
         "args": ["--native", "m.gguf", "--context", "131072"]},
        str(sycl_exe), announce=False,
    )
    assert got_sycl[got_sycl.index("--session-cache-dir") + 1] == want_dir

    # 4. Explicit config opt-out passes `--session-cache-dir off` on CUDA
    got_off = hy4_kind.engine_args(
        {"arch": "hy4-flash", "backend": "cuda", "exe": str(cuda_exe), "session_cache_dir": "off",
         "args": ["--native", "m.gguf", "--context", "131072"]},
        str(cuda_exe), announce=False,
    )
    assert got_off[got_off.index("--session-cache-dir") + 1] == "off"


def test_session_cache_max_gib_and_slots_validation(tmp_path):
    nv = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
        {"index": 0, "vendor": "nvidia", "name": "RTX 4090", "vram_gb": 24, "usable": True}])
    m1, pack = _make_model_and_pack(tmp_path)
    exe = _make_fake_engine(tmp_path / "strata-hy4", b"--session-cache-dir\0--session-cache-max-gib\0--session-cache-slots\0")

    with pytest.raises(ValueError, match="session-cache-max-gib"):
        hy4_flash.defaults(S.LaunchSettings(family="hy4-flash", extra={"--session-cache-max-gib": "-5"}), nv)
    with pytest.raises(ValueError, match="session-cache-slots"):
        hy4_flash.defaults(S.LaunchSettings(family="hy4-flash", extra={"--session-cache-slots": "-1"}), nv)

    s_ok = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                            engine_path=str(exe), context=8192, expert_vram=8.0,
                            extra={"--session-cache-max-gib": "16", "--session-cache-slots": "48"})
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
        hy4_flash.defaults(s_ok, nv)
        cfg = hy4_flash.config(s_ok, tmp_path)
    assert cfg["args"][cfg["args"].index("--session-cache-max-gib") + 1] == "16"
    assert cfg["args"][cfg["args"].index("--session-cache-slots") + 1] == "48"


def test_real_compiled_binary_advertises_and_accepts_default_on_3tier_session_flags(tmp_path, monkeypatch):
    """Real Control -> Engine non-mocked check against compiled `strata-hy4` binary (when STRATA_HY4_SMOKE_BIN is set):
    verifies zero-env default-ON `--session-cache-dir` detection via both `runtime_capabilities` and `engine_has_text`,
    and clean engine CLI acceptance with zero unknown-flag errors."""
    import os
    import subprocess
    env_bin = os.environ.get("STRATA_HY4_SMOKE_BIN")
    if not env_bin or not Path(env_bin).is_file():
        pytest.skip("Set STRATA_HY4_SMOKE_BIN to a compiled strata-hy4 binary to run real-binary check")
    real_exe = Path(env_bin)
    m1, pack = _make_model_and_pack(tmp_path)
    data_dir = tmp_path / "sandbox-data"
    monkeypatch.delenv("STRATA_HY4_FLASH_SESSION_DIR", raising=False)
    monkeypatch.setenv("STRATA_HOME", str(tmp_path / "sandbox-home"))

    caps = hy4_flash.runtime_capabilities(str(real_exe))
    assert {"session_cache_dir", "session_cache_max_gib", "session_cache_slots"}.issubset(caps)

    nv = Computer(ram_gb=64, engine_vendor="nvidia", gpus=[
        {"index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 5070", "vram_gb": 12, "usable": True}])
    s = S.LaunchSettings(family="hy4-flash", model="IQ2_CH", model_path=str(m1), pack_path=str(pack),
                         data_dir=str(data_dir), engine_path=str(real_exe), context=8192, expert_vram=4.0)
    with mock.patch.object(hy4_flash, "mtp_model_layout", return_value=(False, 0)), \
         mock.patch.object(ec, "detect_backend", return_value=("cuda", "test")):
        hy4_flash.defaults(s, nv)
        cfg = hy4_flash.config(s, tmp_path)
    assert cfg["env"] == {}
    want_dir = str((data_dir / "sessions" / "hy4-flash").resolve())
    assert cfg["args"][cfg["args"].index("--session-cache-dir") + 1] == want_dir

    # Also verify hy4_kind.engine_args preserves and injects default-ON --session-cache-dir on the real binary
    stripped_cfg = {**cfg, "args": [a for i, a in enumerate(cfg["args"])
                                    if a != "--session-cache-dir" and (i == 0 or cfg["args"][i - 1] != "--session-cache-dir")]}
    resolved_args = hy4_kind.engine_args(stripped_cfg, str(real_exe), announce=False)
    assert resolved_args[resolved_args.index("--session-cache-dir") + 1] == want_dir

    # Boot the real compiled binary with exact Control args + 0 perf env vars!
    run_env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_HY4_", "HY4_FLASH_", "STRATA_MMQ_"))}
    proc = subprocess.run([cfg["exe"], *cfg["args"], "--serve"], env=run_env,
                          input="QUIT\n", text=True, capture_output=True, timeout=30)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for bad in ("unknown flag", "unknown option", "--session-cache-dir", "session-cache-max-gib", "session-cache-slots"):
        assert bad.lower() not in combined.lower(), f"Engine rejected 3-tier session flag: {combined}"
    assert proc.returncode >= 0

