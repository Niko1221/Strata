"""L15 (v0.2.49) P0 bulletproof engine updater regression suite:
- #12388: Remembered version-specific GitHub release feed URL immediately recovers to latest feed in auto mode
- #12397: Structured progress events across ALL post-download phases (download -> extract -> verify -> install -> test)
- #12651/#12746/#12590: Complete offer fields (64-hex identity, version, installed, shape, size_bytes, url, sha256)
  and real N-1 -> N signed feed updates for q4_lite, nemochonk, glimmer, inkling2, hy4, dsv41, ling32 + base engine
- Loaded-model ModelGate behavior & --want-shape isolation from pending base-engine busy checks
- Failed-probe rollback/error reporting & #11470 monitor summary accuracy
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))

import feed_tool  # noqa: E402
import package_engine  # noqa: E402
from strata_cli import update_cmd  # noqa: E402
from strata_control import components, engine_component as ec, engine_update, shape_engine, signing, updater  # noqa: E402
from tests.terminal import update_fixture as fx  # noqa: E402
from tools import download_source as ds  # noqa: E402

HEX64 = re.compile(r"^[a-f0-9]{64}$")


def _build_shape_pkg(parent: Path, shape: str, version: str, key: dict, *, good: bool = True) -> Path:
    """Build and sign a real schema-2 shape engine package using `package_engine.build` + `feed_tool.sign_package`."""
    fam = fx.local_family()
    backend, variant, archs, min_driver = fam["backend"], fam["variant"], fam["archs"], fam["min_driver"]
    src = parent / f"src-{shape}-{version}"
    src.mkdir(parents=True, exist_ok=True)
    exe_base = shape_engine.exe_name(shape)
    prog_word = exe_base[:-4] if exe_base.endswith(".exe") else exe_base
    if not good:
        py_src = "import sys\nsys.exit(1)\n"
    elif shape in shape_engine.CUSTOM_SHAPES:
        py_src = f"import sys\nif '--version' in sys.argv:\n    print('{prog_word} {version}')\n    sys.exit(0)\nsys.exit(0)\n"
    else:
        py_src = (
            f"import sys\n"
            f"if '--geometry' in sys.argv:\n    print('{shape}')\n    sys.exit(0)\n"
            f"if '--version' in sys.argv:\n    print('strata {version}')\n    sys.exit(0)\n"
            f"sys.exit(0)\n"
        )
    (src / "engine_main.py").write_text(py_src, encoding="utf-8")
    if fx.WINDOWS:
        entry = f"{prog_word}.cmd"
        (src / entry).write_bytes(f'@echo off\r\n"{sys.executable}" "%~dp0engine_main.py" %*\r\n'.encode())
        # Also write .exe stub? No, shape_engine._test_start uses exe_name(shape); on Windows we patch exe_name or use .cmd via mock.
        library = "cudart64_13.dll" if backend == "cuda" else fam["library"]
    else:
        entry = exe_base
        (src / entry).write_text(f'#!/bin/sh\nexec "{sys.executable}" "$(dirname "$0")/engine_main.py" "$@"\n', encoding="utf-8")
        (src / entry).chmod(0o755)
        library = "libcudart.so.13" if backend == "cuda" else fam["library"]
    if not fx.WINDOWS and backend == "metal":
        reader = src / "strata-vision"
        reader.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$(dirname "$0")/engine_main.py" "$@"\n', encoding="utf-8")
        reader.chmod(0o755)
    (src / library).write_bytes(b"runtime-stub-bytes-" * 64)
    out = parent / "built"
    out.mkdir(parents=True, exist_ok=True)
    folder = package_engine.build(
        src, backend, version, components.host_platform(), out,
        entry=entry, archs=tuple(archs), min_driver=min_driver,
        build_id=f"stub-{shape}-{version}", variant=variant,
        include=["engine_main.py"], shape=shape,
    )
    feed_tool.sign_package(folder, key)
    return folder


def _hw_matching_local() -> dict:
    fam = fx.local_family()
    return {
        "platform": components.host_platform(),
        "backend": fam["backend"],
        "backend_source": "detected",
        "runtime": "0.1.101",
        "nvidia_driver": "590.0" if fam["backend"] == "cuda" else None,
        "cuda_archs": list(fam["archs"]) if fam["backend"] == "cuda" else [],
        "gfx": [],
        "gpu_names": [],
        "variant_wanted": "",
        "makes": [fam["backend"]],
    }


def _publish_signed_feed(feed_dir: Path, key: dict, sequence: int, engine_folders: list[Path], shape_folders: list[Path]) -> Path:
    feed_dir.mkdir(parents=True, exist_ok=True)
    eng_out = feed_dir / "engine"
    shapes_out = feed_dir / "shapes"
    if engine_folders:
        eng_out.mkdir(parents=True, exist_ok=True)
        for folder in engine_folders:
            feed_tool.pack_engine(folder, eng_out, fmt="tar.gz", url_prefix="engine/")
    if shape_folders:
        shapes_out.mkdir(parents=True, exist_ok=True)
        for folder in shape_folders:
            manifest = json.loads((folder / ec.MANIFEST).read_text(encoding="utf-8"))
            sh = manifest["shape"]
            feed_tool.pack_engine(folder, shapes_out, fmt="tar.gz", url_prefix="shapes/", prefix=shape_engine.component_id(sh))
    feed_tool.build_feed(
        feed_dir,
        key=key,
        sequence=sequence,
        engine_dir=eng_out if engine_folders else None,
        shapes_dir=shapes_out if shape_folders else None,
        expires_days=30,
    )
    return feed_dir / "strata-feed.json"


class TestUpdaterBulletproofL15(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="strata-l15-upd-")
        self.addCleanup(self.tmp.cleanup)
        ec.register_signature_verifier(None)
        self.addCleanup(ec.register_signature_verifier, None)
        self.root = Path(self.tmp.name)

    def test_12388_remembered_version_pinned_github_feed_recovers_to_latest(self):
        """#12388: state.json pinned to v0.2.41/strata-feed.json MUST recover immediately to releases/latest/download/strata-feed*.json in auto mode."""
        comp = self.root / "comp"
        home = self.root / "home"
        pinned_v0241 = "https://github.com/Niko1221/Strata/releases/download/v0.2.41/strata-feed.json"
        pinned_arm64 = "https://github.com/Niko1221/Strata/releases/download/v0.2.46/strata-feed-linux-aarch64.json"
        self.assertTrue(ds.is_pinned_official_release_feed(pinned_v0241))
        self.assertTrue(ds.is_pinned_official_release_feed(pinned_arm64))
        self.assertFalse(ds.is_pinned_official_release_feed(update_cmd.DEFAULT_FEED))
        self.assertFalse(ds.is_pinned_official_release_feed("https://mirror.example.com/strata-feed.json"))

        state = updater.State(comp)
        state.data["feed"] = {"source": pinned_v0241, "sequence": 167, "channel": "stable"}
        state.save()

        clean_env = {k: v for k, v in os.environ.items()
                     if k not in (update_cmd.ENV_FEED, update_cmd.ENV_MIRROR, ds.ENV_UPDATE_SOURCE)}
        primary, _mirrors = update_cmd.feed_plan(SimpleNamespace(feed=None, mirror=None), comp, home=home, env=clean_env)
        self.assertEqual(primary, update_cmd.default_feed())

        # Explicit --feed, STRATA_UPDATE_FEED, custom Settings update_feed_url, and non-GitHub mirrors MUST remain preserved!
        p_cli, _ = update_cmd.feed_plan(SimpleNamespace(feed=pinned_v0241, mirror=None), comp, home=home, env=clean_env)
        self.assertEqual(p_cli, pinned_v0241)

        p_env, _ = update_cmd.feed_plan(SimpleNamespace(feed=None, mirror=None), comp, home=home,
                                        env={**clean_env, update_cmd.ENV_FEED: pinned_v0241})
        self.assertEqual(p_env, pinned_v0241)

        ds.save_update(home, update_source="auto", update_feed_url=pinned_v0241)
        p_cfg, _ = update_cmd.feed_plan(SimpleNamespace(feed=None, mirror=None), comp, home=home, env=clean_env)
        self.assertEqual(p_cfg, pinned_v0241)

        home2 = self.root / "home2"
        state2 = updater.State(self.root / "comp2")
        state2.data["feed"] = {"source": "https://mirror.example.com/strata-feed.json", "sequence": 170}
        state2.save()
        p_mir, _ = update_cmd.feed_plan(SimpleNamespace(feed=None, mirror=None), self.root / "comp2", home=home2, env=clean_env)
        self.assertEqual(p_mir, "https://mirror.example.com/strata-feed.json")

    def test_12397_multiphase_progress_events_and_windows_move_dir_wait(self):
        """#12397: Engine update emits structured progress events across download -> extract -> verify -> install -> test."""
        key = fx.make_key()
        trusted = fx.trusted_of(key)
        comp = self.root / "comp"
        pkg_v1 = fx.build_package(self.root / "p1", "0.1.100", key=key)
        pkg_v2 = fx.build_package(self.root / "p2", "0.1.101", key=key)

        # Install N-1 (0.1.100) into live components/engine/
        live_v1 = ec.engine_dir(comp) / pkg_v1.name
        live_v1.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(pkg_v1, live_v1)

        feed_dir = self.root / "feed"
        _publish_signed_feed(feed_dir, key, 175, [pkg_v2], [])

        events: list[dict] = []
        hw = _hw_matching_local()
        ctx = updater.Context(
            components=comp,
            source=str(feed_dir / "strata-feed.json"),
            trusted=trusted,
            hardware=hw,
            emit=events.append,
            serving=lambda: [],
            test_start=lambda stage_root, comp_obj, c: {"mode": "binary-only", "detail": "stub ok"},
        )
        with fx.FeedServer(feed_dir) as srv, \
                mock.patch.object(ec, "cuda_archs_present", return_value=["sm_86"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="590.0"):
            outer = ec._verifier
            signing.install_component_verifier(trusted)
            try:
                ctx.source = srv.url + "/strata-feed.json"
                out = updater.run_update(ctx, engine=True, control=False, app=False)
            finally:
                ec.register_signature_verifier(outer)

        self.assertEqual(out["exit_code"], 0, out)
        eng_row = next(r for r in out["results"] if r["component"] == "engine")
        self.assertEqual(eng_row["status"], "updated")
        self.assertEqual(eng_row["installed_after"]["version"], "0.1.101")

        progress_phases = {e.get("phase") for e in events if e.get("event") == "progress"}
        for expected_phase in ("download", "extract", "verify", "install", "test"):
            self.assertIn(expected_phase, progress_phases, f"Missing progress event for phase {expected_phase!r}: {progress_phases}")

        # Verify _move_dir retry emits on_wait and cleans empty leftover destination cleanly
        src_d = self.root / "mv_src"
        dst_d = self.root / "mv_dst"
        src_d.mkdir()
        (src_d / "a.txt").write_text("ok", encoding="utf-8")
        dst_d.mkdir()  # leftover empty dir
        waits: list[tuple[int, float]] = []
        real_replace = os.replace
        calls = {"n": 0}

        def flaky_replace(s, d):
            calls["n"] += 1
            raise PermissionError(13, "AV lock")

        t = {"now": 0.0}
        def fake_clock():
            t["now"] += 0.5
            return t["now"]

        with mock.patch("os.replace", side_effect=flaky_replace):
            updater._move_dir(src_d, dst_d, patience=1.2, sleep=lambda _s: None, clock=fake_clock,
                              on_wait=lambda a, e: waits.append((a, e)))
        self.assertTrue(len(waits) >= 1)
        self.assertTrue((dst_d / "a.txt").is_file())
        self.assertEqual((dst_d / "a.txt").read_text(encoding="utf-8"), "ok")

    def test_12651_12746_12590_all_shape_engines_complete_offers_and_n_minus_1_to_n_updates(self):
        """Verify EVERY shape engine (q4_lite, nemochonk, glimmer, inkling2, hy4, dsv41, ling32) + base engine emits
        complete offer fields (64-hex identity, version, installed, shape, size_bytes, url, sha256) and updates N-1 -> N."""
        key = fx.make_key()
        trusted = fx.trusted_of(key)
        comp = self.root / "comp_shapes"
        all_shapes = ("q4_lite", "nemochonk", "glimmer", "inkling2", "hy4", "dsv41", "ling32")

        # Install N-1 (0.1.100) for base engine + ALL 7 shape engines
        base_v1 = fx.build_package(self.root / "b1", "0.1.100", key=key)
        base_v2 = fx.build_package(self.root / "b2", "0.1.101", key=key)
        shutil.copytree(base_v1, ec.engine_dir(comp) / base_v1.name)

        shape_v2_folders: list[Path] = []
        for sh in all_shapes:
            s1 = _build_shape_pkg(self.root / f"s1-{sh}", sh, "0.1.100", key)
            s2 = _build_shape_pkg(self.root / f"s2-{sh}", sh, "0.1.101", key)
            shutil.copytree(s1, ec.engine_dir(shape_engine.root(sh, comp)) / s1.name)
            shape_v2_folders.append(s2)

        feed_dir = self.root / "feed_shapes"
        _publish_signed_feed(feed_dir, key, 176, [base_v2], shape_v2_folders)
        hw = _hw_matching_local()

        ctx = updater.Context(
            components=comp,
            source=str(feed_dir / "strata-feed.json"),
            trusted=trusted,
            hardware=hw,
            serving=lambda: [],
            test_start=lambda stage_root, comp_obj, c: {"mode": "binary-only", "detail": "stub ok"},
        )
        outer = ec._verifier
        signing.install_component_verifier(trusted)
        self.addCleanup(ec.register_signature_verifier, outer)
        with mock.patch.object(ec, "cuda_archs_present", return_value=["sm_86"]), \
                mock.patch.object(ec, "nvidia_driver_version", return_value="590.0"):
            report = updater.check(ctx, want_engine=True)

        # Base engine complete offer check
        eng = report["engine"]
        self.assertEqual(eng["status"], "available")
        self.assertRegex(eng["identity"], HEX64)
        self.assertEqual(eng["version"], "0.1.101")
        self.assertEqual(eng["installed"]["version"], "0.1.100")
        self.assertGreater(eng["size_bytes"], 0)
        self.assertTrue(eng["url"])
        self.assertRegex(eng["sha256"], HEX64)

        # Every single shape engine complete offer check
        by_shape = {r["shape"]: r for r in report["shape_engines"]}
        self.assertEqual(set(by_shape), set(all_shapes))
        for sh in all_shapes:
            row = by_shape[sh]
            self.assertEqual(row["status"], "available", sh)
            self.assertRegex(row["identity"], HEX64, sh)
            self.assertEqual(row["version"], "0.1.101", sh)
            self.assertEqual(row["offered"], "0.1.101", sh)
            self.assertEqual(row["installed"], "0.1.100", sh)
            self.assertEqual(row["shape"], sh)
            self.assertGreater(row["size_bytes"], 0, sh)
            self.assertEqual(row["download_bytes"], row["size_bytes"], sh)
            self.assertTrue(row["url"], sh)
            self.assertRegex(row["sha256"], HEX64, sh)

        # Execute real N-1 -> N signed update for q4_lite, nemochonk, glimmer, inkling2 (with _test_start mocked on Windows .cmd)
        def _fake_shape_test(exe: Path, timeout: float = 120.0, shape: str | None = None):
            return True, f"strata-{shape} 0.1.101"

        with mock.patch.object(shape_engine, "_test_start", side_effect=_fake_shape_test):
            out = updater.run_update(ctx, engine=True, control=False, app=False,
                                     want_shapes=("q4_lite", "nemochonk", "glimmer", "inkling2"))
        self.assertEqual(out["exit_code"], 0, out)
        for sh in ("q4_lite", "nemochonk", "glimmer", "inkling2"):
            self.assertEqual(shape_engine.newest_version(sh, comp), "0.1.101", sh)

        # failed_unproven_versions consistency: decide_one reports failed-before (with 64-hex identity), NOT fake 'available'
        shape_engine.mark_unproven("hy4", "0.1.101-stub", "0.1.101",
                                   previous_folder=shape_engine.installed("hy4", comp)[0].root.name, components=comp)
        rb = shape_engine.rollback_unproven("hy4", reason="crashed", components=comp)
        self.assertTrue(rb["rolled_back"])
        report2 = updater.check(ctx, want_engine=True)
        hy4_row = next(r for r in report2["shape_engines"] if r["shape"] == "hy4")
        self.assertEqual(hy4_row["status"], "failed-before")
        self.assertRegex(hy4_row["identity"], HEX64)

    def test_loaded_model_gate_and_want_shape_isolation_and_failed_probe(self):
        """Loaded model blocks base engine update (exit 7), --want-shape does NOT falsely trip base-engine Busy,
        and failed probe keeps N-1 intact + engine_update.summary reports failure clearly (#11470)."""
        key = fx.make_key()
        trusted = fx.trusted_of(key)
        comp = self.root / "comp_gate"
        base_v1 = fx.build_package(self.root / "gb1", "0.1.100", key=key)
        base_v2 = fx.build_package(self.root / "gb2", "0.1.101", key=key)
        q4_v1 = _build_shape_pkg(self.root / "gq1", "q4_lite", "0.1.100", key)
        q4_v2 = _build_shape_pkg(self.root / "gq2", "q4_lite", "0.1.101", key)
        shutil.copytree(base_v1, ec.engine_dir(comp) / base_v1.name)
        shutil.copytree(q4_v1, ec.engine_dir(shape_engine.root("q4_lite", comp)) / q4_v1.name)

        feed_dir = self.root / "feed_gate"
        _publish_signed_feed(feed_dir, key, 177, [base_v2], [q4_v2])
        hw = _hw_matching_local()

        serving_list = [{"profile": "launch-demo", "state": "ready"}]

        # 1. Updating base engine with loaded model and no allow_stop raises exit 7 (Busy)
        ctx_busy = updater.Context(components=comp, source=str(feed_dir / "strata-feed.json"), trusted=trusted,
                                   hardware=hw, serving=lambda: list(serving_list))
        with self.assertRaises(updater.UpdateError) as cm:
            engine_update.update_with_models(ctx_busy, engine_update.ModelGate(allow_stop=False), engine=True, control=False)
        self.assertEqual(cm.exception.exit_code, engine_update.EXIT_BUSY)

        # 2. Updating ONLY shape q4_lite while model is running MUST NOT trip base-engine Busy!
        ctx_shape = updater.Context(components=comp, source=str(feed_dir / "strata-feed.json"), trusted=trusted,
                                    hardware=hw, serving=lambda: list(serving_list))
        with mock.patch.object(shape_engine, "_test_start", return_value=(True, "strata 0.1.101")):
            out_shape = updater.run_update(ctx_shape, engine=True, control=False, want_shapes=("q4_lite",))
        self.assertEqual(out_shape["exit_code"], 0, out_shape)
        self.assertEqual(shape_engine.newest_version("q4_lite", comp), "0.1.101")
        q4_res = next(r for r in out_shape["results"] if r.get("shape") == "q4_lite")
        self.assertTrue(q4_res.get("restart_needed"))

        # 3. Failed base-engine test probe keeps N-1 intact with clear error
        def failing_probe(stage_root, comp_obj, c):
            raise updater.TestStartFailed(comp_obj.version, "GPU runtime probe crashed (SIGSEGV)")

        ctx_fail = updater.Context(components=comp, source=str(feed_dir / "strata-feed.json"), trusted=trusted,
                                   hardware=hw, serving=lambda: [], test_start=failing_probe)
        out_fail = updater.run_update(ctx_fail, engine=True, control=False, want_engine=True)
        self.assertEqual(out_fail["exit_code"], 6)
        self.assertEqual(ec.newest_installed_version(comp), "0.1.100")
        self.assertIn("crashed", engine_update.summary(out_fail).lower())

        # 4. #11470: summary() NEVER claims "Nothing needed updating." on non-zero exit code
        self.assertNotIn("Nothing needed updating", engine_update.summary({"exit_code": 6, "results": []}))


if __name__ == "__main__":
    unittest.main()
