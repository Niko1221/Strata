"""Tests of the release tools (tools/packaging/release): offline, standard library, Windows and Linux.

A tiny synthetic release is built with a throw-away test key, assembled by assemble_release.py, and checked by check_release.py; then single things are broken
(a sha256, a file, a carried entry, a sequence, a required package, a planned family) and the check must fail on each. The git stages of publish_github.py run
against a local bare repository and a fake `gh`.
"""
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools" / "packaging"))
sys.path.insert(0, str(REPO / "terminal"))
sys.path.insert(0, str(REPO / "tools"))

import assemble_release as ar  # noqa: E402
import check_release as cr  # noqa: E402
import fill_body  # noqa: E402
import finalize_assets  # noqa: E402
import gate_src  # noqa: E402
import mac_check as mc  # noqa: E402
import publish_github as pg  # noqa: E402
import release_plan as rp  # noqa: E402

PY = sys.executable


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", *args], capture_output=True, text=True)
    if check and r.returncode:
        raise AssertionError("git %s: %s" % (args, r.stderr))
    return r.stdout.strip()


def head_commit():
    """The checkout's HEAD, or a fixed 40-hex id when the tree is a copy without .git (the Linux test runners copy the working tree only)."""
    got = git(REPO, "rev-parse", "HEAD", check=False)
    return got if len(got) == 40 else "1" * 40


def tracked_clean():
    r = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip()


def run_py(script, *args, cwd=None):
    return subprocess.run([PY, "-I", str(HERE / script), *args], capture_output=True, text=True, cwd=cwd)


def base_plan(**over):
    plan = {
        "app_version": "9.9.9", "control_version": "9.9.8", "engine_version": "9.9.8",
        "commit": head_commit(), "tree_hash": "0" * 64, "repo": "example/strata",
        "previous": {"tag": "v9.9.7", "feeds_dir": "live"},
        "feed_sequence_min": {"strata-feed.json": 5, "strata-feed-linux-aarch64.json": 3},
        "carried": [{"prefix": "strata-engine-", "tag": "v9.9.7", "version": "9.9.7"}],
        "required_packages": ["strata-engine-{engine_version}-windows-x86_64-cuda.tar.gz"],
        "planned_families": [], "release_key_id": "ffffffffffffffff", "without": ["installers"],
    }
    plan.update(over)
    return plan


def write_plan(d, plan, name="plan.json"):
    p = Path(d) / name
    p.write_text(json.dumps(plan), encoding="utf-8")
    return p


def live_entry(url="strata-engine-9.9.7-linux-x86_64-cuda-cuda13.tar.gz", sha="a" * 64):
    return {"version": "9.9.7", "platform": "linux-x86_64", "backend": "cuda", "variant": "cuda13", "archs": ["sm_86"], "min_driver": {"nvidia": "580.65"},
            "min_runtime": None, "build_id": "b", "format": "tar.gz", "url": url, "size": 1000, "sha256": sha, "manifest_sha256": "b" * 64, "installed_bytes": 2000, "notes": ""}


def write_live(d, entry=None):
    live = Path(d) / "live"
    live.mkdir(exist_ok=True)
    doc = {"engine": {"packages": [entry or live_entry()]}, "shape_engines": {"packages": []}, "drafters": {"packages": []}, "dsv41": {"packages": []}}
    arm = {"engine": {"packages": []}, "shape_engines": {"packages": []}, "drafters": {"packages": []}, "dsv41": {"packages": []}}
    (live / "strata-feed.json").write_text(json.dumps(doc), encoding="utf-8")
    (live / "strata-feed-linux-aarch64.json").write_text(json.dumps(arm), encoding="utf-8")
    return live


def make_package(root: Path, version="9.9.8") -> Path:
    folder = root / ("%s-windows-x86_64-cuda" % version)
    folder.mkdir(parents=True)
    data = {"strata.exe": b"MZ-not-a-real-engine", "libiomp5md.dll": b"runtime" * 20}
    files = []
    for name, b in data.items():
        (folder / name).write_bytes(b)
        files.append({"path": name, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)})
    manifest = {"schema_version": 1, "id": "strata-engine", "version": version, "platform": "windows-x86_64", "backend": "cuda", "cuda_archs": ["sm_86"], "entrypoint": "strata.exe", "files": files}
    (folder / "engine-component.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_control(root: Path, version="9.9.8") -> Path:
    import feed_tool as ft
    src = root / "ctl-src"
    src.mkdir()
    (src / "strata.py").write_text("print('control')\n", encoding="utf-8")
    (src / "VERSION").write_text(version + "\n", encoding="utf-8")
    out = root / "ctl-out"
    out.mkdir()
    ft.pack_control(src, out, version=version, platform="linux-x86_64", fmt="tar.gz", url_prefix="")
    return out / ("strata-control-%s-linux-x86_64.tar.gz" % version)


class Fixture:
    """A synthetic upload folder assembled by assemble_release.py with a test key."""

    def __init__(self, test, plan=None):
        self.dir = Path(tempfile.mkdtemp(prefix="rt-"))
        test.addCleanup(shutil.rmtree, self.dir, True)
        import feed_tool as ft
        self.key_dir = self.dir / "key"
        ft.keygen(self.key_dir)
        self.pub = self.key_dir / "feed-key.pub.json"
        write_live(self.dir)
        self.plan_data = plan or base_plan()
        self.plan_path = write_plan(self.dir, self.plan_data)
        self.pkg = make_package(self.dir / "pkgs")
        self.ctl = make_control(self.dir)
        self.out = self.dir / "out"

    def assemble(self, *extra, out=None):
        return run_py("assemble_release.py", "--plan", str(self.plan_path), "--key-dir", str(self.key_dir), "--out", str(out or self.out),
                      "--pkg", str(self.pkg), "--ctl", str(self.ctl), "--src", str(REPO), *extra)

    @property
    def up(self):
        return self.out / "UPLOAD"

    def check(self, plan=None):
        plan = rp.load_plan(write_plan(self.dir, plan or self.plan_data, "plan-check.json"))
        return cr.check(self.up, plan, pub=self.pub, src=REPO, log=lambda *_: None)


@unittest.skipUnless(tracked_clean(), "the e2e tests assemble from git HEAD: commit the tracked changes first")
class AssembleAndCheck(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        r = self.fx.assemble()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("TEST SIGNING", r.stdout)
        self.assertNotIn("seed", r.stdout.lower())                                   # the key is never printed

    def test_a_good_folder_passes_through_the_cli_too(self):
        self.assertEqual(self.fx.check(), [])
        r = run_py("check_release.py", "--plan", str(self.fx.plan_path), "--upload", str(self.fx.up), "--pub", str(self.fx.pub))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("CHECK RELEASE OK", r.stdout)

    def test_the_carried_entry_is_absolute_and_the_rebuilt_one_is_flat(self):
        feed = json.loads((self.fx.up / "strata-feed.json").read_text(encoding="utf-8"))
        urls = sorted(p["url"] for p in feed["engine"]["packages"])
        self.assertEqual(urls, ["https://github.com/example/strata/releases/download/v9.9.7/strata-engine-9.9.7-linux-x86_64-cuda-cuda13.tar.gz",
                                "strata-engine-9.9.8-windows-x86_64-cuda.tar.gz"])

    def test_a_wrong_sha256_fails(self):
        p = self.fx.up / "strata-engine-9.9.8-windows-x86_64-cuda.tar.gz"
        data = bytearray(p.read_bytes())
        data[-1] ^= 0xFF
        p.write_bytes(bytes(data))
        bad = "\n".join(self.fx.check())
        self.assertIn("size/sha256 differ", bad)
        self.assertIn("SHA256SUMS.txt", bad)

    def test_a_missing_file_fails(self):
        (self.fx.up / ("strata-control-9.9.8-linux-x86_64.tar.gz")).unlink()
        bad = "\n".join(self.fx.check())
        self.assertIn("Control", bad)
        self.assertIn("SHA256SUMS.txt", bad)

    def test_a_carried_entry_that_differs_from_the_live_feed_fails(self):
        write_live(self.fx.dir, live_entry(sha="c" * 64))                         # the live feed now says another sha256
        self.assertIn("differs from the live feed entry of v9.9.7", "\n".join(self.fx.check()))

    def test_a_carried_entry_no_rule_covers_fails(self):
        plan = copy.deepcopy(self.fx.plan_data)
        plan["carried"] = [{"prefix": "strata-hy4-", "tag": "v9.9.1", "version": "9.8.0"}]
        self.assertIn("not covered by a rule of the plan's carried table", "\n".join(self.fx.check(plan)))

    def test_a_lower_sequence_fails(self):
        plan = copy.deepcopy(self.fx.plan_data)
        plan["feed_sequence_min"] = {"strata-feed.json": 6, "strata-feed-linux-aarch64.json": 3}
        self.assertIn("strata-feed.json: sequence 5 < 6", "\n".join(self.fx.check(plan)))

    def test_a_missing_planned_optional_package_fails(self):
        plan = copy.deepcopy(self.fx.plan_data)
        plan["required_packages"] = plan["required_packages"] + ["strata-ling32-{engine_version}-windows-x86_64-cuda.tar.gz"]
        bad = "\n".join(self.fx.check(plan))
        self.assertIn("strata-ling32-9.9.8-windows-x86_64-cuda.tar.gz: a package the plan requires is missing", bad)
        self.assertNotIn("strata-engine-9.9.8-windows-x86_64-cuda.tar.gz: a package", bad)

    def test_a_planned_family_that_ships_released_false_fails(self):
        plan = copy.deepcopy(self.fx.plan_data)
        plan["planned_families"] = ["no-such-family"]                              # a mistyped family id is refused like a hidden one
        self.assertIn("no-such-family-sources.json", "\n".join(self.fx.check(plan)))
        import release_manifest as rm
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "hidden-sources.json").write_text(json.dumps({"released": False}), encoding="utf-8")
            self.assertIn('"released": false', "\n".join(rm.release_switch_problems(["hidden"], d)))

    def test_the_release_key_is_demanded_without_a_test_key(self):
        plan = rp.load_plan(self.fx.plan_path)
        bad = cr.check(self.fx.up, plan, pub=None, src=REPO, log=lambda *_: None)        # the built-in keys do not know the test key
        self.assertTrue(any("does not verify with the trusted keys" in b for b in bad), bad)

    def test_a_forbidden_file_name_fails(self):
        (self.fx.up / "strata-llama-thing.bin").write_bytes(b"x")
        self.assertIn("forbidden part", "\n".join(self.fx.check(dict(self.fx.plan_data, forbidden_name_parts=["llama"]))))

    def test_a_retained_old_asset_may_sit_in_the_folder_only_when_the_plan_names_it(self):
        """An attach never deletes: the complete folder of 0.1.75.1 also holds the 0.1.75.0 Controls; no feed points at them."""
        name = "strata-control-9.9.7-linux-x86_64.tar.gz"
        (self.fx.up / name).write_bytes(b"an older Control")
        sums = self.fx.up / "SHA256SUMS.txt"
        sums.write_text(sums.read_text(encoding="utf-8") + "%s *%s\n" % (hashlib.sha256(b"an older Control").hexdigest(), name), encoding="utf-8")
        self.assertIn("unexpected", "\n".join(self.fx.check()))
        ok = self.fx.check(dict(self.fx.plan_data, retained_assets=[name]))
        self.assertFalse([b for b in ok if "folder has" in b], ok)
        (self.fx.up / name).unlink()
        sums.write_text("".join(ln + "\n" for ln in sums.read_text(encoding="utf-8").splitlines() if name not in ln), encoding="utf-8")
        self.assertEqual(self.fx.check(dict(self.fx.plan_data, retained_assets=[name])), [])          # a retained name that is not there is no error

    def write_up(self, name, data):
        """Write a file into the upload folder and list the folder in SHA256SUMS.txt again."""
        (self.fx.up / name).write_bytes(data)
        files = sorted(p.name for p in self.fx.up.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
        (self.fx.up / "SHA256SUMS.txt").write_text("".join("%s  %s\n" % (rp.sha256_file(self.fx.up / n), n) for n in files), encoding="utf-8")

    def test_a_held_install_line_must_be_the_live_one_with_its_retained_archive(self):
        """0.1.76 attach without a Mac update: the feeds carry no Mac Control, the Mac line of the live install-manifest.txt stays for install.sh."""
        name, data = "strata-control-9.9.7-macos-arm64.tar.gz", b"the Mac Control of the live release"
        line = "macos-arm64 9.9.7 %s %s %d" % (name, hashlib.sha256(data).hexdigest(), len(data))
        (self.fx.dir / "live" / "install-manifest.txt").write_text("linux-x86_64 9.9.7 strata-control-9.9.7-linux-x86_64.tar.gz %s 5\n%s\n" % ("d" * 64, line), encoding="utf-8")
        self.write_up(name, data)
        new = (self.fx.up / "install-manifest.txt").read_text(encoding="utf-8")
        self.write_up("install-manifest.txt", (new + line + "\n").encode())
        held = dict(self.fx.plan_data, retained_assets=[name], held_install_lines=[line])
        self.assertEqual(self.fx.check(held), [])
        self.assertIn("install-manifest.txt has 2 lines besides the held ones", "\n".join(self.fx.check(dict(self.fx.plan_data, retained_assets=[name]))))
        other = line.replace("9.9.7 strata", "9.9.6 strata")                       # not the live line
        self.write_up("install-manifest.txt", (new + other + "\n").encode())
        self.assertIn("is not a line of the live install-manifest.txt", "\n".join(self.fx.check(dict(held, held_install_lines=[other]))))
        self.write_up("install-manifest.txt", (new + line + "\n").encode())
        self.assertIn("is not in the plan's retained_assets", "\n".join(self.fx.check(dict(held, retained_assets=[]))))
        self.write_up(name, b"another file")
        self.assertIn("is missing or differs from the line", "\n".join(self.fx.check(held)))
        with self.assertRaises(rp.PlanError):
            rp.load_plan(write_plan(self.fx.dir, dict(held, held_install_lines=["macos-arm64 9.9.7"]), "plan-bad.json"))

    def test_a_flat_row_at_another_version_is_held_only_by_a_rule_with_the_release_tag(self):
        """0.1.76 attach: the Mac q4-lite 0.1.75.1 row stays word for word (flat url, its file already on the release) while the plan's engine_version moves on."""
        import feed_tool as ft
        from strata_control import signing
        name = "strata-engine-9.9.7-macos-arm64-metal.tar.gz"
        manifest = json.dumps({"id": "strata-engine", "version": "9.9.7"}).encode()
        tgz = self.fx.dir / name
        with tarfile.open(tgz, "w:gz") as t:
            info = tarfile.TarInfo("engine-component.json")
            info.size = len(manifest)
            t.addfile(info, io.BytesIO(manifest))
        data = tgz.read_bytes()
        row = dict(live_entry(url=name, sha=hashlib.sha256(data).hexdigest()), platform="macos-arm64", backend="metal", variant="", archs=["apple-gpu"],
                   min_driver={}, size=len(data), manifest_sha256=hashlib.sha256(manifest).hexdigest())
        live = self.fx.dir / "live" / "strata-feed.json"
        doc = json.loads(live.read_text(encoding="utf-8"))
        doc["engine"]["packages"].append(row)
        live.write_text(json.dumps(doc), encoding="utf-8")
        feed = json.loads((self.fx.up / "strata-feed.json").read_text(encoding="utf-8"))
        feed["engine"]["packages"].append(row)
        payload = (json.dumps(feed, indent=1, sort_keys=True) + "\n").encode("utf-8")
        key = ft._load_key(self.fx.key_dir / "feed-key.json")
        (self.fx.up / "strata-feed.json.sig").write_text(json.dumps(signing.sign_bytes(key, payload)) + "\n", encoding="utf-8")
        self.write_up("strata-feed.json", payload)
        self.write_up(name, data)
        rule = {"prefix": "strata-engine-9.9.7-macos-arm64", "tag": "v9.9.9", "version": "9.9.7"}
        plan = dict(self.fx.plan_data, carried=self.fx.plan_data["carried"] + [rule])
        self.assertEqual(self.fx.check(plan), [])
        version = "%s has version 9.9.7, the plan says 9.9.8" % name
        self.assertIn(version, "\n".join(self.fx.check()))                                                 # no rule
        self.assertIn(version, "\n".join(self.fx.check(dict(plan, carried=self.fx.plan_data["carried"] + [dict(rule, tag="v9.9.7")]))))  # another release
        self.assertIn(version, "\n".join(self.fx.check(dict(plan, carried=self.fx.plan_data["carried"] + [dict(rule, version="9.9.6")]))))  # another version
        doc["engine"]["packages"][-1] = dict(row, manifest_sha256="e" * 64)
        live.write_text(json.dumps(doc), encoding="utf-8")
        self.assertIn("held %s differs from the live feed entry of v9.9.7" % name, "\n".join(self.fx.check(plan)))

    def test_finalize_assets_orders_the_feed_last(self):
        root = self.fx.out
        finalize_assets.finalize(root)
        order = (root / "UPLOAD-ORDER.txt").read_text(encoding="utf-8").split()
        self.assertEqual(order[-1], "strata-feed.json")
        self.assertEqual(set(order), {p.name for p in self.fx.up.iterdir()})
        assets = (root / "ASSETS.txt").read_text(encoding="utf-8")
        self.assertIn("SHA256SUMS.txt", assets.splitlines()[-1])


class SigningRules(unittest.TestCase):
    def test_a_test_run_refuses_the_release_key_and_real_refuses_a_test_key(self):
        import feed_tool as ft
        d = Path(tempfile.mkdtemp(prefix="rt-"))
        self.addCleanup(shutil.rmtree, d, True)
        ft.keygen(d / "k")
        key_id = json.loads((d / "k" / "feed-key.pub.json").read_text(encoding="utf-8"))["keys"][0]["key_id"]
        write_live(d)
        pkg, ctl = make_package(d / "pkgs"), make_control(d)

        def go(plan, *extra):
            return run_py("assemble_release.py", "--plan", str(write_plan(d, plan)), "--key-dir", str(d / "k"), "--out", str(d / ("out" + str(len(extra)))),
                          "--pkg", str(pkg), "--ctl", str(ctl), "--src", str(REPO), *extra)
        r = go(base_plan(release_key_id=key_id))                                      # a test run with the release key
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("a test run must use a test key", r.stdout + r.stderr)
        r = go(base_plan(), "--real")                                                  # --real with another key
        self.assertIn("not the plan's release key", r.stdout + r.stderr)
        r = go(base_plan(release_key_id=""), "--real")
        self.assertIn("--real needs release_key_id in the plan", r.stdout + r.stderr)
        r = run_py("assemble_release.py", "--plan", str(write_plan(d, base_plan())), "--out", str(d / "o"), "--pkg", str(pkg))   # no key folder at all
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--key-dir", r.stderr)

    def test_no_script_names_a_default_key_location(self):
        for p in HERE.glob("*.py"):
            if p.name == Path(__file__).name:
                continue
            text = p.read_text(encoding="utf-8")
            for bad in ("Strata-RELEASE-KEY", "\\keys\\", "/keys/", "ghp_", "BEGIN PRIVATE"):
                self.assertNotIn(bad, text, "%s names %s" % (p.name, bad))


class Plan(unittest.TestCase):
    def test_the_example_plan_loads_and_agrees_with_a_matching_manifest(self):
        plan = rp.load_plan(HERE / "release-plan.example.json")
        self.assertEqual(plan["tag"], "v" + plan["app_version"])
        with tempfile.TemporaryDirectory() as d:
            m = {"product_version": plan["app_version"], "control_version": plan["control_version"], "engine_version": plan["engine_version"], "tag": plan["tag"],
                 "planned_families": ["ling32"]}
            mp = Path(d) / "release.json"
            mp.write_text(json.dumps(m), encoding="utf-8")
            rp.load_plan(HERE / "release-plan.example.json", mp)
            for key, val in (("product_version", "9.9.9"), ("engine_version", "9.9.9"), ("tag", "v9.9.9")):
                bad = dict(m, **{key: val})
                mp.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(rp.PlanError, msg=key):
                    rp.load_plan(HERE / "release-plan.example.json", mp)
            mp.write_text(json.dumps(dict(m, planned_families=["ling32", "hy4"])), encoding="utf-8")
            with self.assertRaises(rp.PlanError):
                rp.load_plan(HERE / "release-plan.example.json", mp)

    def test_a_plan_with_a_missing_or_bad_field_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for field in rp.REQUIRED:
                plan = base_plan()
                del plan[field]
                with self.assertRaises(rp.PlanError, msg=field):
                    rp.load_plan(write_plan(d, plan))
            for key, val in (("commit", "abc"), ("tree_hash", "g" * 64), ("app_version", "x.y"), ("tag", "v1.0.0"), ("without", ["nothing"]), ("planned_families", ["Bad Id"]),
                             ("feed_sequence_min", {"strata-feed.json": 1}), ("carried", [{"prefix": "x"}]), ("release_key_id", "xyz")):
                with self.assertRaises(rp.PlanError, msg=key):
                    rp.load_plan(write_plan(d, base_plan(**{key: val})))
            r = run_py("release_plan.py", str(write_plan(d, base_plan(commit="abc"))))
            self.assertEqual(r.returncode, 1)
            self.assertIn("PLAN REFUSED", r.stdout)

    def test_the_mac_control_commit_defaults_to_the_release_commit_and_must_be_hex(self):
        with tempfile.TemporaryDirectory() as d:
            plan = rp.load_plan(write_plan(d, base_plan()))
            self.assertEqual(plan["mac_control_commit"], "")
            self.assertEqual(rp.mac_commit(plan), plan["commit"])
            other = "1" * 40
            plan = rp.load_plan(write_plan(d, base_plan(mac_control_commit=other)))
            self.assertEqual(rp.mac_commit(plan), other)
            self.assertNotEqual(rp.mac_commit(plan), plan["commit"])
            for bad in ("abc", "G" * 40, "1" * 12):
                with self.assertRaises(rp.PlanError, msg=bad):
                    rp.load_plan(write_plan(d, base_plan(mac_control_commit=bad)))

    def test_the_manifest_engine_version_may_differ_from_the_uploaded_packages_version(self):
        """0.1.75.1: the uploaded strata-q4-lite shape packages are 0.1.75.1, docs/data/release.json engine_version names the main engine family (0.1.74)."""
        with tempfile.TemporaryDirectory() as d:
            m = {"product_version": "9.9.9", "control_version": "9.9.8", "engine_version": "9.9.0", "tag": "v9.9.9", "planned_families": []}
            mp = Path(d) / "release.json"
            mp.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(rp.PlanError):
                rp.load_plan(write_plan(d, base_plan()), mp)
            plan = rp.load_plan(write_plan(d, base_plan(manifest_engine_version="9.9.0")), mp)
            self.assertEqual(plan["engine_version"], "9.9.8")
            with self.assertRaises(rp.PlanError):
                rp.load_plan(write_plan(d, base_plan(manifest_engine_version="9.9.1")), mp)
            with self.assertRaises(rp.PlanError):
                rp.load_plan(write_plan(d, base_plan(manifest_engine_version="x.y")))

    def test_retained_assets_must_be_flat_names(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(rp.load_plan(write_plan(d, base_plan()))["retained_assets"], [])
            self.assertEqual(rp.load_plan(write_plan(d, base_plan(retained_assets=["a.tar.gz"])))["retained_assets"], ["a.tar.gz"])
            for bad in ("a.tar.gz", ["dir/a"], [""], [3]):
                with self.assertRaises(rp.PlanError, msg=repr(bad)):
                    rp.load_plan(write_plan(d, base_plan(retained_assets=bad)))

    def test_names_follow_from_the_versions(self):
        plan = rp.load_plan(HERE / "release-plan.example.json")
        names = rp.installer_names(plan)
        self.assertEqual(names["windows"], "Strata-%s-windows-x64-setup.exe" % plan["app_version"])
        self.assertIn(names["appimage"] + ".sig", rp.plain_files(plan))
        self.assertNotIn(names["dmg"] + ".sig", rp.plain_files(plan))
        self.assertIn(names["mac_app"], rp.plain_files(plan))
        nomac = dict(plan, without=["dmg", "macapp"])          # 0.2.29: the Mac app stays on the earlier release; Windows and Linux installers and latest.json ship
        self.assertNotIn(names["mac_app"], rp.plain_files(nomac))
        self.assertNotIn(names["mac_app"] + ".sig", rp.plain_files(nomac))
        self.assertIn("latest.json", rp.plain_files(nomac))
        self.assertIn(names["windows"] + ".sig", rp.plain_files(nomac))
        lean = dict(plan, without=["installers", "aarch64"])
        self.assertNotIn("latest.json", rp.plain_files(lean))
        self.assertNotIn("strata-feed-linux-aarch64.json", rp.plain_files(lean))

    def test_the_longest_carried_prefix_wins(self):
        plan = rp.load_plan(HERE / "release-plan.example.json")
        self.assertEqual(cr.carried_rule(plan, "strata-hy4-0.1.67-macos-arm64-metal.tar.gz")["tag"], "v0.2.21")
        self.assertEqual(cr.carried_rule(plan, "strata-engine-0.1.73-linux-x86_64-sycl.tar.gz")["tag"], "v0.2.24")
        self.assertIsNone(cr.carried_rule(plan, "other-1.tar.gz"))

    def test_every_script_answers_help(self):
        for p in sorted(HERE.glob("*.py")):
            if p.name.startswith("test_") or p.name == "release_plan.py":
                continue
            r = run_py(p.name, "--help")
            self.assertEqual(r.returncode, 0 if p.name not in ("finalize_assets.py", "fill_body.py") else 2, "%s: %s" % (p.name, r.stderr[-300:]))


class GateSrc(unittest.TestCase):
    def test_hash_recipe_and_the_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "t"
            (root / "b").mkdir(parents=True)
            (root / "a.txt").write_bytes(b"one")
            (root / "b" / "c.txt").write_bytes(b"two")
            lines = "".join("%s  ./%s\n" % (hashlib.sha256(data).hexdigest(), name) for name, data in (("a.txt", b"one"), ("b/c.txt", b"two")))
            want = hashlib.sha256(lines.encode()).hexdigest()
            self.assertEqual(gate_src.tree_hash(str(root)), (want, 2))
            ok = run_py("gate_src.py", str(root), "--expect", want, "--frozen", "a" * 40)
            self.assertEqual(ok.returncode, 0)
            self.assertIn("GATE-SRC-OK", ok.stdout)
            bad = run_py("gate_src.py", str(root), "--expect", "0" * 64, "--frozen", "a" * 40)
            self.assertEqual(bad.returncode, 4)
            self.assertIn("GATE-SRC-MISMATCH", bad.stdout)
            (root / "d.txt").write_bytes(b"new")                                       # a file written into the tree after extraction changes the hash
            self.assertNotEqual(gate_src.tree_hash(str(root))[0], want)
            plan = write_plan(d, base_plan(tree_hash=want))
            self.assertEqual(run_py("gate_src.py", "--plan", str(plan), str(root)).returncode, 4)
            (root / "d.txt").unlink()
            self.assertEqual(run_py("gate_src.py", "--plan", str(plan), str(root)).returncode, 0)


class Bodies(unittest.TestCase):
    def test_fill_body_replaces_the_placeholder_once(self):
        assets = "         100  %s  b.bin\n          50  %s  A.sig\n" % ("a" * 64, "b" * 64)
        body = "# Strata 9\n\n[table of files and sizes: later]\n\nend\n"
        out = fill_body.fill(assets, body)
        self.assertIn("Total: 2 files, 150 bytes.", out)
        self.assertLess(out.index("A.sig"), out.index("b.bin"))
        self.assertNotIn("[table of files", out)
        with self.assertRaises(SystemExit):
            fill_body.fill(assets, "# Strata 9\n")


class ArchiveReleaseSwitch(unittest.TestCase):
    """plan `shipped_families`: every Control / Terminal / Mac app archive must carry data/<family>-sources.json with "released": true (what Control reads at run time)."""

    def make(self, d, name, files):
        path = Path(d) / name
        if name.endswith(".zip"):
            import zipfile
            with zipfile.ZipFile(path, "w") as z:
                for n, b in files.items():
                    z.writestr(n, b)
        else:
            with tarfile.open(path, "w:gz") as t:
                for n, b in files.items():
                    ti = tarfile.TarInfo(n)
                    ti.size = len(b)
                    import io
                    t.addfile(ti, io.BytesIO(b))
        return path

    def test_released_true_passes_false_or_missing_fails_in_tar_and_zip(self):
        on, off = json.dumps({"released": True}).encode(), json.dumps({"released": False}).encode()
        with tempfile.TemporaryDirectory() as d:
            good = self.make(d, "strata-control-1.0.0-linux-x86_64.tar.gz", {"data/qwen4-sources.json": on, "data/ling32-sources.json": on, "strata.py": b"x"})
            app = self.make(d, "Strata.app.tar.gz", {"Strata.app/Contents/Resources/control/data/qwen4-sources.json": on})
            hidden = self.make(d, "strata-control-1.0.0-windows-x86_64.zip", {"data/qwen4-sources.json": off})
            absent = self.make(d, "strata-terminal-1.0.0-darwin-arm64.tar.gz", {"t/data/other-sources.json": on})
            garbage = self.make(d, "strata-control-1.0.0-macos-arm64.tar.gz", {"data/qwen4-sources.json": b"not json"})
            self.assertEqual(cr.archive_release_problems(good, ["qwen4", "ling32"]), [])
            self.assertEqual(cr.archive_release_problems(app, ["qwen4"]), [])
            self.assertEqual(cr.archive_release_problems(good, []), [])                          # no shipped families: nothing to check
            self.assertIn('"released": true', "\n".join(cr.archive_release_problems(hidden, ["qwen4"])))
            self.assertIn("hidden in this build", "\n".join(cr.archive_release_problems(hidden, ["qwen4"])))
            self.assertIn("no data/qwen4-sources.json inside", "\n".join(cr.archive_release_problems(absent, ["qwen4"])))
            self.assertTrue(cr.archive_release_problems(garbage, ["qwen4"]))
            self.assertIn("ling32", "\n".join(cr.archive_release_problems(app, ["qwen4", "ling32"])))     # a second family the archive does not carry
            self.assertIn("cannot read", "\n".join(cr.archive_release_problems(Path(d) / "missing.tar.gz", ["qwen4"])))


class MacChecks(unittest.TestCase):
    def tar(self, path, members):
        with tarfile.open(path, "w:gz") as t:
            for name, data, mode in members:
                ti = tarfile.TarInfo(name)
                ti.size, ti.mode = len(data), mode
                import io
                t.addfile(ti, io.BytesIO(data))

    def test_an_engine_pack_is_checked_against_its_folder(self):
        plan = rp.load_plan(write_plan(tempfile.mkdtemp(prefix="rt-"), base_plan()))
        macho = bytes.fromhex("cffaedfe") + b"Developer ID Application: x" + b"\0" * 20
        manifest = {"id": "strata-inkling", "shape": "inkling2", "version": "9.9.8", "platform": "macos-arm64", "backend": "metal", "build_id": plan["commit"][:12] + "+metal",
                    "entrypoint": "strata-inkling", "signature": {"key_id": "k"}}
        d = Path(tempfile.mkdtemp(prefix="rt-"))
        self.addCleanup(shutil.rmtree, d, True)
        folder = d / "f"
        folder.mkdir()
        (folder / "strata-inkling").write_bytes(macho)
        (folder / "engine-component.json").write_text(json.dumps(manifest), encoding="utf-8")
        pack = d / "p.tar.gz"
        self.tar(pack, [("strata-inkling", macho, 0o755), ("engine-component.json", json.dumps(manifest).encode(), 0o644)])
        quiet = lambda *_: None
        self.assertEqual(mc.check_engine_pack(plan, pack, folder, expect_shape="inkling2", expect_id="strata-inkling", log=quiet), [])
        wrong = dict(manifest, build_id="deadbeef0000+metal")
        self.tar(pack, [("strata-inkling", macho, 0o755), ("engine-component.json", json.dumps(wrong).encode(), 0o644)])
        self.assertTrue(any("build_id" in b for b in mc.check_engine_pack(plan, pack, folder, expect_shape="inkling2", expect_id="strata-inkling", log=quiet)))
        self.tar(pack, [("strata-inkling", bytes.fromhex("cffaedfe") + b"\0" * 40, 0o755), ("engine-component.json", json.dumps(manifest).encode(), 0o644)])
        bad = mc.check_engine_pack(plan, pack, folder, expect_shape="inkling2", expect_id="strata-inkling", log=quiet)
        self.assertTrue(any("without Developer ID" in b for b in bad) and any("content differs" in b for b in bad), bad)


class MacControlCommit(unittest.TestCase):
    """0.1.75.1: a Control-only commit after the owner signed the Mac kit; the Mac Control keeps the earlier commit, named by the plan's mac_control_commit."""

    def tar(self, path, members, top=""):
        import io
        with tarfile.open(path, "w:gz") as t:
            for name, data in members:
                ti = tarfile.TarInfo(top + name)
                ti.size, ti.mode = len(data), 0o644
                t.addfile(ti, io.BytesIO(data))

    def test_the_control_commit_is_checked_against_the_mac_commit(self):
        d = Path(tempfile.mkdtemp(prefix="rt-"))
        self.addCleanup(shutil.rmtree, d, True)
        mac = "2" * 40
        plan = rp.load_plan(write_plan(d, base_plan(mac_control_commit=mac)))
        macho = bytes.fromhex("cffaedfe") + b"Developer ID Application: x" + b"\0" * 20

        def kit(commit):
            members = [("VERSION", plan["control_version"].encode()), ("COMMIT", commit.encode()), ("bin/strata", macho)]
            self.tar(d / "term.tar.gz", members, top="strata-terminal/")
            self.tar(d / "ctl.tar.gz", members)
            return mc.check_control(plan, d / "ctl.tar.gz", d / "term.tar.gz", log=lambda *_: None)

        self.assertEqual(kit(mac), [])
        bad = kit(plan["commit"])
        self.assertTrue(any("COMMIT" in b for b in bad), bad)
        plain = rp.load_plan(write_plan(d, base_plan()))
        plan.update(mac_control_commit="")
        self.assertEqual(rp.mac_commit(plan), plan["commit"])
        self.assertEqual(kit(plain["commit"]), [])


def make_fake_gh(d: Path) -> Path:
    script = d / "fake_gh.py"
    script.write_text('''import json, os, sys
state = os.environ["FAKE_GH_STATE"]
os.makedirs(os.path.join(state, "assets"), exist_ok=True)
rel = os.path.join(state, "release.json")
a = sys.argv[1:]
if a[:2] == ["release", "view"]:
    if not os.path.exists(rel):
        sys.stderr.write("release not found\\n"); sys.exit(1)
    r = json.load(open(rel))
    assets = [{"name": n, "size": int(open(os.path.join(state, "assets", n)).read())} for n in sorted(os.listdir(os.path.join(state, "assets")))]
    print(json.dumps({"isDraft": r["draft"], "assets": assets}))
elif a[:2] == ["release", "create"]:
    json.dump({"draft": "--draft" in a, "title": a[a.index("--title") + 1]}, open(rel, "w"))
elif a[:2] == ["release", "upload"]:
    p = a[3]
    open(os.path.join(state, "assets", os.path.basename(p)), "w").write(str(os.path.getsize(p)))
elif a[:2] == ["release", "edit"]:
    r = json.load(open(rel)); r["draft"] = "--draft=false" not in a; json.dump(r, open(rel, "w"))
elif a[:2] == ["workflow", "run"]:
    open(os.path.join(state, "workflows.txt"), "a").write(" ".join(a) + "\\n")
else:
    sys.exit(3)
''', encoding="utf-8")
    return script


class PublishStages(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="rt-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.remote = self.d / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(self.remote)], check=True)
        self.work = self.d / "work"
        subprocess.run(["git", "init", "-q", "--initial-branch=main", str(self.work)], check=True)
        (self.work / "f.txt").write_text("a", encoding="utf-8")
        git(self.work, "add", "f.txt")
        git(self.work, "commit", "-q", "-m", "a")
        self.old = git(self.work, "rev-parse", "HEAD")
        git(self.work, "push", "-q", str(self.remote), "HEAD:refs/heads/main")
        (self.work / "f.txt").write_text("b", encoding="utf-8")
        git(self.work, "commit", "-q", "-am", "b")
        self.new = git(self.work, "rev-parse", "HEAD")
        self.root = self.d / "final"
        up = self.root / "UPLOAD"
        up.mkdir(parents=True)
        for n, b in (("big.tar.gz", b"x" * 300), ("small.tar.gz.sig", b"s"), ("install.sh", b"#!/bin/sh\n"), ("latest.json", b"{}"), ("strata-feed.json.sig", b"sig"), ("strata-feed.json", b"{}")):
            (up / n).write_bytes(b)
        (up / "SHA256SUMS.txt").write_text("".join("%s  %s\n" % (rp.sha256_file(p), p.name) for p in sorted(up.iterdir())), encoding="utf-8")
        finalize_assets.finalize(self.root)
        self.notes = self.d / "body.md"
        self.notes.write_text("# Strata 9.9.9\n\nWhat is new.\n\n[table of files and sizes: later]\n", encoding="utf-8")
        self.gh_state = self.d / "gh"
        os.environ["FAKE_GH_STATE"] = str(self.gh_state)
        self.addCleanup(os.environ.pop, "FAKE_GH_STATE", None)
        self.plan = rp.load_plan(write_plan(self.d, base_plan(commit=self.new, expected_main=[self.old], previous={"tag": "v9.9.7", "feeds_dir": "live"})))
        self.gh = [PY, str(make_fake_gh(self.d))]

    def pub(self, **kw):
        return pg.Publisher(self.plan, self.root, self.work, self.gh, notes=kw.get("notes"), remote_url=str(self.remote), retry_wait=0, log=lambda *_: None)

    def test_a_writing_stage_needs_its_confirmation(self):
        plan = write_plan(self.d, dict(self.plan, _path=None), "p2.json")
        for stage in pg.WRITING:
            r = run_py("publish_github.py", "--plan", str(plan), "--root", str(self.root), "--stage", stage)
            self.assertNotEqual(r.returncode, 0, stage)
            self.assertIn("--confirm-stage %s" % stage, r.stdout + r.stderr)
        r = run_py("publish_github.py", "--plan", str(plan), "--root", str(self.root), "--stage", "flip", "--confirm-stage", "draft")
        self.assertIn("--confirm-stage flip", r.stdout + r.stderr)

    def test_check_reads_only_and_then_the_stages_run_in_order(self):
        p = self.pub(notes=self.notes)
        p.run("check")
        self.assertFalse((self.gh_state / "release.json").exists())                      # nothing was written
        self.assertEqual(subprocess.run(["git", "ls-remote", str(self.remote), "refs/heads/main"], capture_output=True, text=True).stdout.split()[0], self.old)
        p.run("git")
        self.assertEqual(subprocess.run(["git", "ls-remote", str(self.remote), "refs/heads/main"], capture_output=True, text=True).stdout.split()[0], self.new)
        tag = subprocess.run(["git", "ls-remote", str(self.remote), "refs/tags/v9.9.9"], capture_output=True, text=True).stdout
        self.assertTrue(tag.strip())
        self.assertEqual(git(self.work, "cat-file", "-t", "v9.9.9"), "tag")                # an annotated tag
        self.assertNotIn("Co-Authored", git(self.work, "cat-file", "-p", "v9.9.9"))
        p.run("git")                                                                      # re-run: nothing to do, no error
        p.run("check")                                                                    # main = the release commit is fine too
        with self.assertRaises(SystemExit) as e:
            p.run("draft")                                                                # the body still has the placeholder
        self.assertIn("downloads table", str(e.exception))
        fill_body_text = fill_body.fill((self.root / "ASSETS.txt").read_text(encoding="utf-8"), self.notes.read_text(encoding="utf-8"))
        self.notes.write_text(fill_body_text, encoding="utf-8")
        p.run("draft")
        p.run("draft")                                                                    # re-run: exists already
        self.assertTrue(json.loads((self.gh_state / "release.json").read_text(encoding="utf-8"))["draft"])
        with self.assertRaises(SystemExit):
            p.run("flip")                                                                 # not all assets are in the draft
        p.run("upload")
        p.run("upload")                                                                   # re-run: everything is there, nothing uploaded again
        self.assertEqual(len(list((self.gh_state / "assets").iterdir())), len(list((self.root / "UPLOAD").iterdir())))
        p.run("flip")
        self.assertFalse(json.loads((self.gh_state / "release.json").read_text(encoding="utf-8"))["draft"])
        with self.assertRaises(SystemExit):
            p.run("upload")                                                               # no uploads into a public release

    def test_the_verify_stage_defaults_its_key_file_to_the_shipped_update_keys(self):
        """W1-10: feed_tool verify-feed requires --pub; without one the live verify died on a usage error.  The default is the release worktree's terminal/strata_control/update_keys.json."""
        class Stop(Exception):
            pass
        seen = []

        def record(cmd, label, ok=(0,)):
            seen.append(list(cmd))
            raise Stop()
        for given, want in ((None, self.work / "terminal" / "strata_control" / "update_keys.json"), (self.d / "test.pub.json", self.d / "test.pub.json")):
            seen.clear()
            p = self.pub()
            p.pub = given
            p.sh = record
            with self.assertRaises(Stop):
                p.stage_verify()
            cmd = seen[0]
            self.assertEqual(cmd[cmd.index("--pub") + 1], str(want))
            self.assertEqual(cmd[3], "verify-feed")

    def test_the_shipped_key_file_is_what_feed_tool_reads(self):
        keys = Path(__file__).resolve().parents[3] / "terminal" / "strata_control" / "update_keys.json"
        self.assertTrue(keys.is_file(), keys)
        self.assertTrue(json.loads(keys.read_text(encoding="utf-8-sig")))

    def test_a_moved_main_stops_the_git_stage(self):
        git(self.work, "push", "-q", "--force", str(self.remote), "%s:refs/heads/other" % self.new)
        other = self.d / "other"
        subprocess.run(["git", "clone", "-q", str(self.remote), str(other)], check=True)
        (other / "g.txt").write_text("x", encoding="utf-8")
        git(other, "add", "g.txt")
        git(other, "commit", "-q", "-m", "someone else")
        git(other, "push", "-q", "origin", "HEAD:main")
        with self.assertRaises(SystemExit) as e:
            self.pub().run("git")
        self.assertIn("origin/main is", str(e.exception))

    def test_a_forbidden_word_in_the_body_stops_the_draft(self):
        self.plan["body_forbidden_words"] = ["secretword"]
        self.notes.write_text("# Strata 9.9.9\n\nthe SecretWord is here\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as e:
            self.pub(notes=self.notes).run("draft")
        self.assertIn("secretword", str(e.exception))


class WindowsSyclArchGate(unittest.TestCase):
    def _make_sycl_q4_pkg(self, root: Path, archs: list[str]) -> Path:
        folder = root / ("9.9.8-windows-x86_64-sycl-" + "_".join(archs))
        folder.mkdir(parents=True)
        exe = b"MZ-sycl"
        (folder / "strata.exe").write_bytes(exe)
        man = {
            "schema_version": 1, "id": "strata-q4-lite", "version": "9.9.8",
            "platform": "windows-x86_64", "backend": "sycl", "shape": "q4_lite",
            "archs": archs, "entrypoint": "strata.exe",
            "files": [{"path": "strata.exe", "sha256": hashlib.sha256(exe).hexdigest(), "bytes": len(exe)}],
        }
        (folder / "engine-component.json").write_text(json.dumps(man), encoding="utf-8")
        return folder

    def test_missing_bmg_g21_is_rejected_by_manifest_check(self):
        import verify_pkg_manifest as vpm
        with tempfile.TemporaryDirectory() as td:
            bad_pkg = self._make_sycl_q4_pkg(Path(td), ["bmg-g31"])
            bad, _ = vpm.check_folder(str(bad_pkg))
            self.assertTrue(any("bmg-g21" in m for m in bad), bad)
            good_pkg = self._make_sycl_q4_pkg(Path(td), ["bmg-g31", "bmg-g21"])
            ok, _ = vpm.check_folder(str(good_pkg))
            self.assertEqual(ok, [])

    def test_q4_lite_verify_max_t_gate_covers_linux_aarch64_cuda(self):
        import tarfile
        import types
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def make_tar(name: str, bjson: dict) -> Path:
                p = root / name
                bj = root / (name + ".BUILD.json")
                bj.write_text(json.dumps(bjson), encoding="utf-8")
                with tarfile.open(p, "w:gz") as tf:
                    tf.add(bj, arcname="BUILD.json")
                return p

            entry = types.SimpleNamespace(shape="q4_lite", platform="linux-aarch64", backend="cuda", url="strata-q4-lite-spark.tar.gz")
            low_tar = make_tar("low.tar.gz", {"verify_max_t": 8, "kv_stream_chunk_guard": True})
            bad_low = cr.q4_lite_build_info_problems("strata-feed-linux-aarch64.json", entry, low_tar)
            self.assertTrue(any("verify_max_t=8 < 128" in m for m in bad_low), bad_low)

            no_guard_tar = make_tar("noguard.tar.gz", {"verify_max_t": 128})
            bad_guard = cr.q4_lite_build_info_problems("strata-feed-linux-aarch64.json", entry, no_guard_tar)
            self.assertTrue(any("kv_stream_chunk_guard" in m for m in bad_guard), bad_guard)

            good_tar = make_tar("good.tar.gz", {"verify_max_t": 128, "kv_stream_chunk_guard": True})
            self.assertEqual(cr.q4_lite_build_info_problems("strata-feed-linux-aarch64.json", entry, good_tar), [])


class LinuxHipRuntimeGate(unittest.TestCase):
    """#12253/#12266/#12273/#12278: reject broken ROCm 7.14.0 nightly libhsa-runtime64.so.1 across packaging and release gates."""

    def _make_hip_pkg(self, root: Path, name: str, hsa_bytes: bytes) -> Path:
        folder = root / name
        folder.mkdir(parents=True)
        exe = b"\x7fELF-not-real"
        (folder / "strata").write_bytes(exe)
        (folder / "libhsa-runtime64.so.1").write_bytes(hsa_bytes)
        man = {
            "schema_version": 2, "id": "strata-engine", "version": "9.9.8",
            "platform": "linux-x86_64", "backend": "hip", "archs": ["gfx1100"],
            "entrypoint": "strata",
            "files": [
                {"path": "strata", "sha256": hashlib.sha256(exe).hexdigest(), "bytes": len(exe)},
                {"path": "libhsa-runtime64.so.1", "sha256": hashlib.sha256(hsa_bytes).hexdigest(), "bytes": len(hsa_bytes)},
            ],
        }
        (folder / "engine-component.json").write_text(json.dumps(man), encoding="utf-8")
        return folder

    def test_denylist_rejects_broken_rocr_commit_and_sha256_and_allows_7141(self):
        import hip_runtime_check as hrc
        broken_rocr = b"\x7fELF\x00" + b'ROCR BUILD ID: "1.21.0-local-build-1b2a555677"\x00'
        clean_7141 = b"\x7fELF\x00" + b'ROCR BUILD ID: "1.21.0-local-build-ca887ee8"\x00'
        self.assertTrue(any("1b2a5556" in m for m in hrc.check_hsa_bytes(broken_rocr)))
        self.assertEqual(hrc.check_hsa_bytes(clean_7141), [])
        # Exact known-broken 0.1.97 SHA-256 must be present in the static denylist
        self.assertIn(
            "d2ae6b8efdee8d7d7c118008d2eb706ce803906dedfb1ce2faac3c8da0be4a67",
            hrc.DENYLIST_HSA_SHA256,
        )
        # SHA-256 match alone (even without the ROCR BUILD ID string) must also be rejected
        orig = dict(hrc.DENYLIST_HSA_SHA256)
        sample = b"\x7fELF-synthetic-bad-hsa"
        try:
            hrc.DENYLIST_HSA_SHA256[hashlib.sha256(sample).hexdigest()] = "synthetic test"
            self.assertTrue(any("REFUSED known-broken libhsa-runtime64 sha256=" in m for m in hrc.check_hsa_bytes(sample)))
        finally:
            hrc.DENYLIST_HSA_SHA256.clear()
            hrc.DENYLIST_HSA_SHA256.update(orig)

    def test_verify_pkg_manifest_and_archive_reject_broken_libhsa(self):
        import hip_runtime_check as hrc
        import verify_pkg_manifest as vpm
        broken_rocr = b"\x7fELF\x00" + b'ROCR BUILD ID: "1.21.0-local-build-1b2a555677"\x00'
        clean_7141 = b"\x7fELF\x00" + b'ROCR BUILD ID: "1.21.0-local-build-ca887ee8"\x00'
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_pkg = self._make_hip_pkg(root, "9.9.8-linux-x86_64-hip-bad", broken_rocr)
            bad, _ = vpm.check_folder(str(bad_pkg), no_glibc=True)
            self.assertTrue(any("1b2a5556" in m for m in bad), bad)

            good_pkg = self._make_hip_pkg(root, "9.9.8-linux-x86_64-hip-good", clean_7141)
            ok, _ = vpm.check_folder(str(good_pkg), no_glibc=True)
            self.assertEqual(ok, [])

            # Archive streaming check
            bad_tar = root / "bad.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("libhsa-runtime64.so.1")
                ti.size = len(broken_rocr)
                tf.addfile(ti, io.BytesIO(broken_rocr))
            self.assertTrue(any("1b2a5556" in m for m in hrc.check_archive(bad_tar)))

            good_tar = root / "good.tar.gz"
            with tarfile.open(good_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("libhsa-runtime64.so.1")
                ti.size = len(clean_7141)
                tf.addfile(ti, io.BytesIO(clean_7141))
            self.assertEqual(hrc.check_archive(good_tar), [])

    def test_hip_runtime_check_cli_help(self):
        r = subprocess.run([PY, "-I", str(REPO / "tools" / "packaging" / "hip_runtime_check.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--hip-probe", r.stdout)

    def test_windows_hip_default_search_finds_rocm_llvm_libomp_and_notice(self):
        from unittest import mock
        import lib_notices
        import package_engine
        with tempfile.TemporaryDirectory() as td:
            rocm = Path(td) / "rocm"
            llvm_bin = rocm / "lib" / "llvm" / "bin"
            rocm_bin = rocm / "bin"
            llvm_bin.mkdir(parents=True)
            rocm_bin.mkdir(parents=True)
            with mock.patch.dict(os.environ, {"ROCM_PATH": str(rocm), "HIP_PATH": "", "CUDA_PATH": "", "PATH": ""}):
                dirs = package_engine._default_search("windows-x86_64")
            self.assertIn(rocm_bin, dirs)
            self.assertIn(llvm_bin, dirs)
            self.assertEqual(lib_notices.rule_for("libomp140.x86_64.dll"), ("llvm-openmp.txt",))


if __name__ == "__main__":
    unittest.main()
