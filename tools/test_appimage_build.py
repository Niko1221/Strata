"""Offline checks of tools/packaging/appimage (the Linux AppImage build chain): no network, no root, no chroot.

Run: python -m unittest tools.test_appimage_build   (or pytest tools/test_appimage_build.py)
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "tools" / "packaging" / "appimage"
BUILD = (KIT / "build_appimage.sh").read_text(encoding="utf-8")
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(KIT.parent / "release"))      # the one gate_src.py
import tree_digest  # noqa: E402

BASH = shutil.which("bash")


def stage_body(name):
    """Text of stage_<name>() in build_appimage.sh."""
    m = re.search(r"^stage_%s\(\) \{\n(.*?)^\}\n" % name.replace("-", "_"), BUILD, re.S | re.M)
    assert m, name
    return m.group(1)


class Kit(unittest.TestCase):
    def test_shell_syntax(self):
        if not BASH or subprocess.run([BASH, "-c", "true"], capture_output=True).returncode != 0:
            self.skipTest("no usable bash")
        for f in KIT.glob("*.sh"):
            r = subprocess.run([BASH, "-n", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, "%s: %s" % (f.name, r.stderr))

    def test_python_files_parse(self):
        import ast
        for f in KIT.glob("*.py"):
            ast.parse(f.read_text(encoding="utf-8"), str(f))

    def test_lf_only(self):
        for f in KIT.iterdir():
            if f.is_file() and f.suffix in (".sh", ".py", ".json", ".tmpl", ".md"):
                self.assertNotIn(b"\r", f.read_bytes(), f.name)

    def test_no_hard_coded_release(self):
        # versions, hashes of one release and the old 0225 names must not be in the scripts: they come from arguments, Cargo.toml and the staged Control
        for f in list(KIT.glob("*.sh")) + list(KIT.glob("*.py")) + list(KIT.glob("*.tmpl")):
            t = f.read_text(encoding="utf-8")
            for bad in ("0.2.25", "0.1.73", "0225", "781d7d55", "07333c6"):
                self.assertNotIn(bad, t, "%s names %s" % (f.name, bad))


class Manifest(unittest.TestCase):
    m = json.loads((KIT / "inputs.manifest.json").read_text(encoding="utf-8"))

    def test_digests_are_hex(self):
        for path in (("node", "archive_sha256"), ("node", "binary_sha256"), ("runtime", "sha256"), ("harness", "archive_sha256"), ("harness", "tree")):
            self.assertRegex(self.m[path[0]][path[1]], r"^[0-9a-f]{64}$", path)

    def test_node_pin_equals_fetch_node(self):
        t = (ROOT / "app" / "desktop" / "scripts" / "fetch-node.sh").read_text(encoding="utf-8")
        self.assertIn('linux-x64)    echo "%s"' % self.m["node"]["archive_sha256"], t)
        self.assertIn('NODE_VERSION="${STRATA_NODE_VERSION:-%s}"' % self.m["node"]["version"], t)
        self.assertTrue(self.m["node"]["url"].endswith("node-v%s-linux-x64.tar.gz" % self.m["node"]["version"]))

    def test_rust_is_pinned(self):
        self.assertRegex(self.m["rust"]["toolchain"], r"^\d+\.\d+\.\d+$")

    def test_harness_pin_commit(self):
        pin = json.loads((ROOT / "app" / "desktop" / "harness-pin.json").read_text(encoding="utf-8"))
        self.assertEqual(self.m["harness"]["pin_commit"], pin["commit"])

    def test_every_input_without_url_is_uploaded_by_the_driver(self):
        drv = (KIT / "drive_builder.py").read_text(encoding="utf-8")
        self.assertIn('for key in ("harness", "runtime")', drv)


class Stages(unittest.TestCase):
    order = "preflight jammy chroot-pkgs rust node inputs source terminal control prep build1 ldwrap build2 pack finish selftest report".split()

    def test_stage_list_and_functions(self):
        m = re.search(r'^STAGES="([^"]+)"', BUILD, re.M)
        self.assertEqual(m.group(1).split(), self.order)
        for s in self.order:
            self.assertIn("stage_%s()" % s.replace("-", "_"), BUILD)

    def test_readme_names_every_stage(self):
        readme = (KIT / "README.md").read_text(encoding="utf-8")
        for s in self.order:
            self.assertIn("`%s`" % s, readme)

    def test_ldwrap_saves_originals_before_wrapping_and_never_leaves_orig_in_the_cache(self):
        b = stage_body("ldwrap")
        save = b.index('cp -p "$f" "$O/$name"')
        wrap_main = b.index('> "$C/$main"')
        wrap_plug = b.index('"$C/$plug"', wrap_main)
        self.assertLess(save, wrap_main)
        self.assertLess(save, wrap_plug)
        self.assertIn("is a wrapper and", b)           # refuses a cached wrapper that has no saved original
        self.assertIn('rm -f "$C"/*.orig', b)           # linuxdeploy scans its own folder for plugins: no *.orig next to the wrappers
        self.assertNotIn('cp -p "$f" "$f.orig"', b)
        self.assertIn("ln -sfn bin/bash", b)            # /s -> bin/bash
        self.assertIn("patch_gtk.py", b)
        for t in ("appimagetool", "mksquashfs", "desktop-file-validate", "zsyncmake"):
            self.assertIn(t, b)

    def test_stage_order_inside_the_chain(self):
        # the originals come from build1 (tauri's downloads); the wrappers must exist before build2; packing happens on the host after build2
        for a, b in (("build1", "ldwrap"), ("ldwrap", "build2"), ("build2", "pack"), ("pack", "finish"), ("finish", "selftest")):
            self.assertLess(self.order.index(a), self.order.index(b))

    def test_pack_runs_the_original_plugin_on_the_host(self):
        b = stage_body("pack")
        self.assertIn('plug="$STATE/orig/linuxdeploy-plugin-appimage.AppImage"', b)
        self.assertIn("LDAI_RUNTIME_FILE=$W/in/runtime-x86_64", b)

    def test_control_is_staged_on_the_host_with_the_bundled_python(self):
        b = stage_body("control")
        self.assertIn("python/bin/python3", b)
        self.assertIn("stage-control.py --archive", b)

    def test_gates_are_printed(self):
        for s in ("GATE-SRC", "GATE-INPUT", "GATE-BIN", "BUILD-APPIMAGE-DONE", "BUILD-APPIMAGE-FAIL"):
            self.assertIn(s, BUILD + (KIT.parent / "release" / "gate_src.py").read_text(encoding="utf-8"))

    def test_gate_src_has_one_copy_and_the_driver_ships_it_in_the_kit(self):
        self.assertFalse((KIT / "gate_src.py").exists())
        self.assertTrue((KIT.parent / "release" / "gate_src.py").is_file())
        self.assertIn('KIT.parent / "release" / "gate_src.py"', (KIT / "drive_builder.py").read_text(encoding="utf-8"))
        self.assertIn('"$HERE/gate_src.py"', BUILD)

    def test_chroot_build_has_no_proc_dependent_steps(self):
        t = (KIT / "chroot_build.sh").read_text(encoding="utf-8")
        self.assertIn("-fuse-ld=bfd", t)
        self.assertIn("check_harness_bundle.py --platform linux", t)

    def test_fcitx5_immodule_bundled_and_cache_regenerated(self):
        # #12787: AppImage bundles fcitx5-frontend-gtk3 (im-fcitx5.so) and regenerates GTK3 immodules.cache.
        pkgs = stage_body("chroot-pkgs")
        self.assertIn("fcitx5-frontend-gtk3", pkgs)
        b2 = stage_body("build2")
        self.assertIn("im-fcitx5.so", b2)
        self.assertIn("gtk-query-immodules-3.0", b2)
        self.assertIn("immodules.cache", b2)

    def test_fcitx_dependency_copy_leaves_wayland_client_to_the_system(self):
        if not BASH or os.name == "nt":
            self.skipTest("needs a POSIX bash")
        loop = re.search(r"^    for lib in .*?^    done$", stage_body("build2"), re.M | re.S)
        self.assertIsNotNone(loop, "Fcitx dependency-copy loop missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            libs = root / "dependencies"
            dest = root / "AppDir" / "usr" / "lib"
            libs.mkdir()
            dest.mkdir(parents=True)
            names = ("libFcitx5GClient.so.2", "libX11.so.6", "libwayland-client.so.0", "libwayland-client.so.0.23.0")
            for name in names:
                (libs / name).write_text(name, encoding="utf-8")
            # Supply ldd output without installing Fcitx or entering the build chroot.
            ldd = 'ldd() {\n' + "\n".join(
                f"  printf '{name} => %s/{name} (0x1)\\n' \"$TEST_LIB_DIR\"" for name in names
            ) + "\n}\n"
            env = dict(os.environ, TEST_LIB_DIR=str(libs), SRC="unused", APPDIR=str(root / "AppDir"))
            result = subprocess.run([BASH, "-euc", ldd + loop.group()], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.name for p in dest.iterdir()}, set(names[:2]))

    def test_list_option_runs(self):
        if not BASH or os.name == "nt":
            self.skipTest("needs a POSIX bash")
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([BASH, str(KIT / "build_appimage.sh"), "--commit", "a" * 40, "--tree-hash", "b" * 64, "--state", d, "--list"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual([l.split()[1] for l in r.stdout.splitlines()], self.order)


class Wrappers(unittest.TestCase):
    def test_wrapper_header_survives_tauri_zeroing(self):
        for name in ("ldwrap-main.sh.tmpl", "ldwrap-plugin.sh.tmpl"):
            b = (KIT / name).read_bytes()
            self.assertTrue(b.startswith(b"#!/s\n#XXXXXXXXXXXXXXXXXXXX"), name)
            zeroed = b[:8] + b"\0\0\0" + b[11:]      # tauri writes zeros over bytes 8-10
            first, second = zeroed.split(b"\n")[:2]
            self.assertEqual(first, b"#!/s")
            self.assertTrue(second.startswith(b"#"))
        self.assertIn(b"@LINUXDEPLOY@", (KIT / "ldwrap-main.sh.tmpl").read_bytes())


class TreeDigest(unittest.TestCase):
    def test_digest_and_gate_agree_and_mismatch_exits_4(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a").mkdir()
            (d / "a" / "x.txt").write_bytes(b"hello")
            (d / "b.bin").write_bytes(b"\0\1\2")
            files, size, tree = tree_digest.digest(str(d), links=False)
            self.assertEqual((files, size), (2, 8))
            agg = hashlib.sha256()
            for rel, data in (("a/x.txt", b"hello"), ("b.bin", b"\0\1\2")):
                agg.update(("%s  ./%s\n" % (hashlib.sha256(data).hexdigest(), rel)).encode())
            self.assertEqual(tree, agg.hexdigest())
            import gate_src
            self.assertEqual(gate_src.tree_hash(str(d)), (tree, 2))
            ok = subprocess.run([sys.executable, "-I", str(KIT / "tree_digest.py"), str(d), "--expect-files", "2", "--expect-bytes", "8", "--expect-tree", tree], capture_output=True)
            self.assertEqual(ok.returncode, 0)
            bad = subprocess.run([sys.executable, "-I", str(KIT / "tree_digest.py"), str(d), "--expect-files", "3"], capture_output=True)
            self.assertEqual(bad.returncode, 4)


class Patch(unittest.TestCase):
    def test_patch_gtk_rewrites_process_substitution_and_is_idempotent(self):
        sample = (
            "#!/bin/bash\n"
            "search() {\n"
            "    while IFS= read -r -d '' file; do\n"
            "        LIBRARIES+=( \"--library=$file\" )\n"
            "    done < <(find \"$directory\" \\( -type l -o -type f \\) -name \"$library\" -print0)\n"
            "}\n"
            "x=$(cat < <(echo hi))\n"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plugin.sh"
            p.write_text(sample, encoding="utf-8", newline="\n")
            for _ in range(2):
                subprocess.run([sys.executable, "-I", str(KIT / "patch_gtk.py"), str(p)], check=True, capture_output=True)
            out = p.read_text(encoding="utf-8")
        self.assertNotIn("< <(", out)
        self.assertIn("-print0 > /tmp/ld-find.lst", out)
        self.assertIn("done < /tmp/ld-find.lst", out)


class Driver(unittest.TestCase):
    def test_help(self):
        r = subprocess.run([sys.executable, str(KIT / "drive_builder.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("poll", r.stdout)


if __name__ == "__main__":
    unittest.main()
