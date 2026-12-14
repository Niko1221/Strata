"""Tests for the Hakua release inventory, separate runtimes and historical pins."""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parent / "packaging"))
import package_prism_cuda as prism  # noqa: E402
import package_safe_constellations as sc  # noqa: E402
import package_strata_dense as dense  # noqa: E402
import verify_hakua_assets as assets  # noqa: E402


class ReleaseNames(unittest.TestCase):
    def test_q4_install_example_checks_the_published_zip(self):
        pins = (assets.ROOT / "docs/data/hakua-v0.11.21a.SHA256SUMS").read_text(encoding="ascii")
        archive = "Strata-Q4-Lite-v0.11.21a-windows-x64-cuda13.zip"
        (digest,) = [line.split()[0] for line in pins.splitlines() if line.split()[1] == archive]
        self.assertRegex(digest, r"^[a-f0-9]{64}$")
        notes = (assets.ROOT / "_docs/2026-12-14_v01119-release.md").read_text(encoding="utf-8")
        example = notes.split("```powershell\n", 1)[1].split("```", 1)[0].splitlines()
        self.assertIn(rf"$zip = '.\{archive}'", example)
        (check,) = [line for line in example if "Get-FileHash" in line]
        self.assertIn(f"(Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '{digest}'", check)

    def test_q4_rejects_lookalike_manifest_before_reading_payloads(self):
        with tempfile.TemporaryDirectory() as work:
            file = Path(work) / assets.Q4_NAME
            manifest = dict(
                version="0.11.21a", shape="q4_lite", backend="cuda", variant="cuda13", platform="windows-x86_64", entrypoint="strata.exe", archs=["sm_86", "sm_120"], files=[dict(path="strata.exe", sha256=assets.Q4_EXE_SHA256, bytes=1)]
            )
            with ZipFile(file, "w") as zf:
                zf.writestr(assets.engine_component.MANIFEST, json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "inventory"):
                assets.verify_q4_lite(file)

    def test_q4_refuses_missing_manifest_and_wrong_architecture(self):
        with tempfile.TemporaryDirectory() as work:
            file = Path(work) / assets.Q4_NAME
            with ZipFile(file, "w") as zf:
                zf.writestr("strata.exe", b"x")
            with self.assertRaisesRegex(ValueError, "manifest"):
                assets.verify_q4_lite(file)
            with ZipFile(file, "a") as zf:
                zf.writestr(assets.engine_component.MANIFEST, '{"archs":["sm_86"]}')
            with self.assertRaisesRegex(ValueError, "build"):
                assets.verify_q4_lite(file)

    def test_tag_matches_package_names_and_published_inventory(self):
        manifest = json.loads((assets.ROOT / "docs/data/release.json").read_bytes())
        tag = manifest["tag"]
        self.assertEqual(assets.SETUP_NAME, f"Strata-{tag}-windows-x64-setup.exe")
        self.assertEqual(assets.DENSE_NAME, f"Strata-Dense-{tag}-windows-x64-cuda13.zip")
        self.assertEqual(assets.Q4_NAME, f"Strata-Q4-Lite-{tag}-windows-x64-cuda13.zip")
        self.assertEqual(assets.SC_NAME, f"Strata-SafeConstellations-{tag}.zip")
        self.assertEqual(manifest["assets"], [assets.SETUP_NAME, assets.DENSE_NAME, assets.Q4_NAME, assets.SC_NAME, "SHA256SUMS"])


class IndependentRelease(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.release = self.root / "release"
        self.library = self.root / assets.DENSE_DLL
        # No installed DLL or CUDA dependency is needed to test the packaging path.
        fixture = b"synthetic-library"
        self.library.write_bytes(fixture)
        self.assertEqual(assets.DENSE_DLL_SHA256, "9cad987f8d18738518bd50246acc757dc9b967b40370879cc9deefa920f02ab1")
        for module in (assets, dense):
            override = patch.multiple(module, DENSE_DLL_SIZE=len(fixture), DENSE_DLL_SHA256=hashlib.sha256(fixture).hexdigest())
            override.start()
            self.addCleanup(override.stop)
        self.archive = dense.package(self.release, self.library)

    def test_exact_dense_inventory_and_reproducibility(self):
        again = dense.package(self.root / "second", self.library)
        self.assertEqual(again.read_bytes(), self.archive.read_bytes())
        with ZipFile(self.archive) as zf:
            names = {"LICENSE", "NVIDIA-LICENSE.txt", "strata_dense.dll", "tools/gguf_reader.py", "tools/strata_tokenizer.py"}
            names.update("tools/strata_dense/" + f for f in ("__init__.py", "__main__.py", "model.py", "runtime.py", "tokenizer.py", "test_dense.py", "README.md"))
            self.assertCountEqual(zf.namelist(), names)
            self.assertEqual(zf.read(assets.DENSE_DLL), self.library.read_bytes())
            for name in names - {assets.DENSE_DLL}:
                self.assertNotIn(b"\r\n", zf.read(name))
        with self.assertRaises(FileExistsError):
            dense.package(self.release, self.library)
        self.library.write_bytes(b"X" * self.library.stat().st_size)
        with self.assertRaisesRegex(ValueError, "Unapproved"):
            dense.package(self.root / "bad", self.library)

    def test_reject_extra_duplicate_missing_symlink_and_substitutions(self):
        with ZipFile(self.archive) as original:
            members = [(name, original.read(name)) for name in original.namelist()]
        for altered in ("extra", "duplicate", "missing", "link", "LICENSE", "NVIDIA-LICENSE.txt", "tools/strata_dense/model.py", assets.DENSE_DLL):
            with self.subTest(altered=altered):
                rows = list(members)
                if altered == "extra":
                    rows.append(("extra.dll", b""))
                elif altered == "duplicate":
                    rows.append(rows[0])
                elif altered == "missing":
                    rows.pop()
                with ZipFile(self.archive, "w") as zf, warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Duplicate name")
                    for name, data in rows:
                        entry = ZipInfo(name)
                        mode = 0o120777 if altered == "link" and name == "LICENSE" else 0o100644
                        entry.external_attr = mode << 16
                        zf.writestr(entry, b"X" + data[1:] if name == altered else data)
                with self.assertRaises(ValueError):
                    assets.verify_strata_dense(self.archive)

    def test_five_file_freeze_and_independent_readback(self):
        setup = self.release / assets.SETUP_NAME
        installer = self.root / "original.exe"
        installer.write_bytes(b"test-setup")
        setup.write_bytes(installer.read_bytes())
        # This test exercises the outer inventory. The Q4 archive has its own
        # content checks, so it only needs a unique byte sequence here.
        q4 = self.release / assets.Q4_NAME
        q4.write_bytes(b"test-q4-lite")
        check = patch.object(assets, "verify_q4_lite")
        verifier = check.start()
        self.addCleanup(check.stop)
        addon = sc.package(self.release)
        sums = self.release / "SHA256SUMS"
        receipt = self.root / "frozen.txt"
        with self.assertRaisesRegex(ValueError, "separately"):
            assets.verify(self.release, setup, None)
        with contextlib.redirect_stdout(io.StringIO()):
            assets.verify(self.release, installer, None)
            verifier.assert_called_once_with(q4)
            verifier.reset_mock()
            receipt.write_bytes(sums.read_bytes())
            assets.verify(self.release, None, receipt)
            verifier.assert_called_once_with(q4)
        self.assertEqual(sums.read_bytes(), "".join(f"{assets.sha(f)}  {f.name}\n" for f in (setup, self.archive, q4, addon)).encode("ascii"))
        with self.assertRaisesRegex(ValueError, "receipt"):
            assets.verify(self.release, None, sums)
        q4.unlink()
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            assets.verify(self.release, None, receipt)
        q4.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "receipt"):
            assets.verify(self.release, None, receipt)
        q4.write_bytes(b"test-q4-lite")
        setup.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "receipt"):
            assets.verify(self.release, None, receipt)
        setup.write_bytes(installer.read_bytes())
        for name in (assets.PRISM_NAME, "Strata-Q38-Dense-v0.11.15a-windows-x64-cuda13.zip", "extra.txt"):
            extra = self.release / name
            extra.touch()
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                assets.verify(self.release, None, receipt)
            extra.unlink()


class PrismRelease(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_every_cuda_compilation_must_include_both_native_targets(self):
        compiler = self.root / "bin/nvcc.exe"
        compiler.parent.mkdir()
        compiler.touch()
        cache = [f"CMAKE_HOME_DIRECTORY:INTERNAL={self.root}", f"CMAKE_CUDA_COMPILER:FILEPATH={compiler}"]
        cache.extend(option[2:].replace("=", ":STRING=", 1) for option in prism.OPTIONS)
        (self.root / "CMakeCache.txt").write_text("\n".join(cache), encoding="utf-8")
        flags = "ggml-cuda -DGGML_CUDA_STANDARD_SM120 --generate-code=arch=compute_120,code=[compute_120,sm_120] "
        entries = [dict(file=f"kernel-{i}.cu", command=flags + prism.CUDA_FLAGS) for i in range(179)]

        def check():
            (self.root / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")
            return prism.check_flags(self.root, self.root, self.root)

        self.assertEqual(check(), len(entries))
        for altered in (flags, flags.replace("sm_120", "sm_120a") + prism.CUDA_FLAGS, flags.replace("GGML_CUDA_STANDARD_SM120", "UNKNOWN") + prism.CUDA_FLAGS):
            entries[-1]["command"] = altered
            with self.assertRaises(ValueError):
                check()

    def test_prism_zip_rejects_a_substituted_manifest(self):
        self.assertEqual(assets.PRISM_ROOT, prism.ADAPTER + "/")
        self.assertEqual(assets.PRISM_NAME, prism.ARCHIVE)
        path = self.root / prism.ARCHIVE
        with ZipFile(path, "w") as zf:
            zf.writestr(assets.PRISM_ROOT + "runtime.json", "{}")
        with self.assertRaisesRegex(ValueError, "Unapproved"):
            assets.verify_prism(path)

    def test_nsis_retry_requires_an_exact_patched_binary_and_recorded_digest(self):
        original = b"before TAURI_BUNDLE_TYPE_VAR_UNK after TAURI_BUNDLE_TYPE_VAR_NSS"
        packaged = original.replace(b"UNK", b"NSS")
        pin = hashlib.sha256(packaged).hexdigest()
        assets.verify_desktop_binary(original, packaged)
        assets.verify_desktop_binary(packaged, packaged, pin)
        with self.assertRaises(ValueError):
            assets.verify_desktop_binary(packaged, packaged, "0" * 64)
        with self.assertRaises(ValueError):
            assets.verify_desktop_binary(packaged, packaged + b"!", pin)
        with self.assertRaises(ValueError):
            assets.verify_desktop_binary(original, original, hashlib.sha256(original).hexdigest())
        with self.assertRaises(ValueError):
            assets.verify_desktop_binary(packaged, packaged)

    def test_zip_membership_and_content_are_checked_with_a_prefix(self):
        path = self.root / "test.zip"
        rows = [dict(path="file.dll", bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())]

        def verify(data, extra=False):
            with ZipFile(path, "w") as zf:
                zf.writestr("runtime/index.json", "[]")
                zf.writestr("runtime/file.dll", data)
                if extra:
                    zf.writestr("runtime/unexpected.dll", b"")
            with ZipFile(path) as zf:
                assets.verify_files(zf, "runtime/index.json", rows, "runtime/")

        verify(b"abc")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(b"xyz")
        with self.assertRaisesRegex(ValueError, "size"):
            verify(b"ab")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            verify(b"abc", True)


if __name__ == "__main__":
    unittest.main()
