"""A run config that names files in a Control folder that is gone (the AppImage's /tmp/.mount_<random>) is pointed at this Control (QAGUI-LIN 0213).
Plain unittest with tempfile (pytest's tmp_path base folder cannot be read on the owner PC: WinError 5, 11-10)."""
import json
import tempfile
import unittest
from pathlib import Path

from strata_control import control_paths


def _control(root: Path, name: str) -> Path:
    here = root / name / "usr" / "lib" / "Strata" / "control"
    (here / "data").mkdir(parents=True)
    (here / "data" / "expert-profile.bin").write_bytes(b"x")
    return here


class ControlPaths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_a_gone_mount_path_is_pointed_at_this_control(self):
        here = _control(self.root, ".mount_StrataNEW")
        gone = "/tmp/.mount_StratappjGco/usr/lib/Strata/control"
        cfg = {"cwd": gone, "args": ["--native", "/data/m/a.gguf", "--expert-profile", gone + "/data/expert-profile.bin", "--max-context", "32768"],
               "model_name": "Qwen"}
        out = control_paths.repoint(cfg, here)
        self.assertEqual(out["cwd"], str(here))
        self.assertEqual(out["args"][3], str(here / "data" / "expert-profile.bin"))
        self.assertEqual(out["args"][:3], cfg["args"][:3])
        self.assertEqual(out["args"][4:], cfg["args"][4:])
        self.assertEqual(cfg["cwd"], gone, "the input is not changed")

    def test_paths_that_exist_or_have_no_counterpart_stay(self):
        here = _control(self.root, "new")
        other = _control(self.root, "old")
        kept = str(other / "data" / "expert-profile.bin")
        self.assertEqual(control_paths.repoint_value(kept, here), kept, "an existing file is left alone")
        missing = "/tmp/.mount_X/usr/lib/Strata/control/data/not-in-this-control.bin"
        self.assertEqual(control_paths.repoint_value(missing, here), missing, "no counterpart: unchanged (the start reports it)")
        self.assertEqual(control_paths.repoint_value("/home/u/controller/x", here), "/home/u/controller/x")
        self.assertEqual(control_paths.repoint_value(32768, here), 32768)

    def test_the_update_test_start_uses_the_repointed_config(self):
        src = (Path(control_paths.__file__).parent / "updater.py").read_text(encoding="utf-8")
        at = src.index('cfg = json.loads(source.read_text(encoding="utf-8-sig"))')
        self.assertIn("control_paths.repoint(cfg)", src[at:at + 400])
        json.dumps(control_paths.repoint({"cwd": "x"}))

    def test_sanitize_for_save_replaces_ephemeral_mount_with_stable_control(self):
        """#11152: writing a shared run config from an AppImage replaces /tmp/.mount_* with the stable Control."""
        stable = _control(self.root, "stable")
        mount = "/tmp/.mount_stratadBFnoc/usr/lib/Strata/control"
        cfg = {
            "cwd": mount,
            "args": ["--native", "/data/m/a.gguf", "--expert-profile", mount + "/data/expert-profile.bin"],
            "model_name": "Qwen",
        }
        out = control_paths.sanitize_for_save(cfg, stable=stable)
        self.assertEqual(out["cwd"], str(stable))
        self.assertEqual(out["args"][3], str(stable / "data" / "expert-profile.bin"))
        self.assertFalse(control_paths.is_ephemeral_mount(out["cwd"]))
        self.assertFalse(any(control_paths.is_ephemeral_mount(a) for a in out["args"]))

    def test_cfg_paths_resolves_gone_appimage_mount_paths(self):
        """#11152: cfg_paths.resolve_config repairs gone /tmp/.mount_* paths during strata serve."""
        from unittest import mock
        from strata_control import cfg_paths

        stable = _control(self.root, "active-ctrl")
        gone = "/tmp/.mount_stratadBFnoc/usr/lib/Strata/control"
        cfg = {
            "cwd": gone,
            "args": ["--native", "/data/m/a.gguf", "--expert-profile", gone + "/data/expert-profile.bin"],
        }
        with mock.patch.object(cfg_paths, "_active_control", return_value=stable):
            repaired, found, lost = cfg_paths.resolve_config(cfg)
        self.assertEqual(repaired["cwd"], str(stable))
        self.assertEqual(repaired["args"][3], str(stable / "data" / "expert-profile.bin"))
        self.assertEqual(len(found), 2)
        self.assertEqual(lost, [])

    def test_server_repoints_stale_control_paths_on_load(self):
        """#11152: direct serve/server.py --config repoints stale AppImage mount paths."""
        src = (Path(control_paths.__file__).parent.parent / "serve" / "server.py").read_text(encoding="utf-8")
        at = src.index('cfg = parse_config_text(config_bytes.decode("utf-8-sig"), a.config)')
        self.assertIn("control_paths.repoint(cfg)", src[at:at + 400])

    def test_a_gone_versioned_control_dir_is_pointed_at_this_control(self):
        """#13168: stale `engine-feed/control/<old-ver>` or `components/control/<old-ver>` repoints to `here`."""
        here = self.root / "checkout" / "terminal" / "engine-feed" / "control" / "0.1.101"
        (here / "data").mkdir(parents=True)
        (here / "data" / "expert-profile.bin").write_bytes(b"x")
        gone = str(self.root / "checkout" / "terminal" / "engine-feed" / "control" / "0.1.98")
        cfg = {
            "cwd": gone,
            "args": ["--expert-profile", gone + "/data/expert-profile.bin", "--max-context", "32768"],
        }
        out = control_paths.repoint(cfg, here)
        self.assertEqual(out["cwd"], str(here))
        self.assertEqual(out["args"][1], str(here / "data" / "expert-profile.bin"))
        self.assertEqual(out["args"][2:], cfg["args"][2:])


if __name__ == "__main__":
    unittest.main()
