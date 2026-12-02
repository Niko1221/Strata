"""The engine retention ("active + 1 previous", updater.prune_old_engines) deletes old ENGINE package folders and nothing else:
never models, chats, user settings, the update state, a shape engine, or a folder that is not a readable engine package."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from strata_control import engine_component as ec, folder_use, updater as upd  # noqa: E402


def make_engine(folder: Path, version: str, backend: str = "cuda") -> None:
    folder.mkdir(parents=True)
    data = f"bin-{version}".encode()
    (folder / "strata.exe").write_bytes(data)
    (folder / ec.MANIFEST).write_text(json.dumps({
        "schema_version": 2, "id": ec.COMPONENT_ID, "version": version, "build_id": version,
        "platform": "windows-x86_64", "backend": backend, "archs": ["sm_86"], "entrypoint": "strata.exe",
        "files": [{"path": "strata.exe", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
    }), encoding="utf-8")


class RetentionScopeTests(unittest.TestCase):
    def test_only_old_engine_folders_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "components"
            eng = root / "engine"
            for ver in ("0.1.50", "0.1.51", "0.1.52", "0.1.53"):
                make_engine(eng / f"{ver}-windows-x86_64-cuda", ver)
            (eng / "not-an-engine").mkdir()                                  # no manifest: not an engine package, never touched
            (eng / "not-an-engine" / "notes.txt").write_text("mine", encoding="utf-8")
            (eng / "loose-file.txt").write_text("mine", encoding="utf-8")
            shape = root / "shapes" / "strata-inkling" / "engine" / "0.1.69-windows-x86_64-cuda"
            shape.mkdir(parents=True)
            (shape / "strata-inkling.exe").write_bytes(b"shape engine")
            state = root / ".updates" / "state.json"
            state.parent.mkdir(parents=True)
            state.write_text("{}", encoding="utf-8")
            # siblings of the component folder: models, chats, user settings, a data folder
            keep = {
                base / "models" / "Qwen" / "weights.gguf": b"model",
                base / "models" / "inkling-2-mini" / "Inkling-2-Mini-SQ-20.strata": b"model",
                base / "chats" / "index.json": b"[]",
                base / "settings.json": b"{}",
                root / "settings.json": b"{}",
                base / "Strata-data" / "packs" / "p.bin": b"pack",
            }
            for path, data in keep.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}

            active = ec.read_manifest(eng / "0.1.53-windows-x86_64-cuda")
            with mock.patch.object(folder_use, "in_use", return_value=False):
                removed = upd.prune_old_engines(root, active=active, section={})
            self.assertEqual(sorted(removed), ["0.1.50-windows-x86_64-cuda", "0.1.51-windows-x86_64-cuda"])

            after = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
            gone = set(before) - set(after)
            self.assertEqual(set(after) - set(before), set(), "nothing is created")
            for path in gone:                                               # everything deleted lies inside an old engine folder
                self.assertIn(path.parent, {eng / "0.1.50-windows-x86_64-cuda", eng / "0.1.51-windows-x86_64-cuda"}, str(path))
            for path, data in keep.items():
                self.assertEqual(after[path], data, f"{path} must be untouched")
            for path in (eng / "not-an-engine" / "notes.txt", eng / "loose-file.txt", shape / "strata-inkling.exe", state):
                self.assertTrue(path.is_file(), f"{path} must survive")
            self.assertTrue((eng / "0.1.52-windows-x86_64-cuda").is_dir())
            self.assertTrue((eng / "0.1.53-windows-x86_64-cuda").is_dir())

    def test_fork_runner_bundles_survive_official_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "components"
            eng = root / "engine"
            for version in ("0.1.50", "0.1.51", "0.1.52", "0.1.53"):
                make_engine(eng / f"{version}-windows-x86_64-cuda", version)
            fork = eng / "0.1.50-windows-x86_64-cuda"
            manifest = json.loads((fork / ec.MANIFEST).read_text(encoding="utf-8"))
            payload = b"custom runner provenance"
            (fork / "native-build.json").write_bytes(payload)
            manifest["files"].append({"path": "native-build.json", "bytes": len(payload),
                                      "sha256": hashlib.sha256(payload).hexdigest()})
            (fork / ec.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            active = ec.read_manifest(eng / "0.1.53-windows-x86_64-cuda")
            with mock.patch.object(folder_use, "in_use", return_value=False):
                removed = upd.prune_old_engines(root, active=active, section={})
            self.assertEqual(removed, ["0.1.51-windows-x86_64-cuda"])
            self.assertEqual((fork / "native-build.json").read_bytes(), payload)

    def test_no_active_engine_removes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "components"
            make_engine(root / "engine" / "0.1.50-windows-x86_64-cuda", "0.1.50")
            self.assertEqual(upd.prune_old_engines(root, active=None, section={}), [])
            self.assertTrue((root / "engine" / "0.1.50-windows-x86_64-cuda").is_dir())

    def test_a_pinned_engine_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "components"
            eng = root / "engine"
            for ver in ("0.1.50", "0.1.51", "0.1.52", "0.1.53"):
                make_engine(eng / f"{ver}-windows-x86_64-cuda", ver)
            (root / ec.UPDATE_STATE).parent.mkdir(parents=True, exist_ok=True)
            (root / ec.UPDATE_STATE).write_text(json.dumps({"engine": {"pinned": "0.1.50-windows-x86_64-cuda"}}), encoding="utf-8")
            active = ec.read_manifest(eng / "0.1.53-windows-x86_64-cuda")
            with mock.patch.object(folder_use, "in_use", return_value=False):
                removed = upd.prune_old_engines(root, active=active, section={})
            self.assertEqual(removed, ["0.1.51-windows-x86_64-cuda"])
            self.assertTrue((eng / "0.1.50-windows-x86_64-cuda").is_dir())


if __name__ == "__main__":
    unittest.main()
