"""The release manifest (docs/data/release.json) and the pages that quote it."""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import release_manifest as rm  # noqa: E402


class ReleaseManifest(unittest.TestCase):
    def test_historical_recovery_tag_matches_its_product(self):
        manifest = copy.deepcopy(rm.load())
        manifest["historical_releases"][0]["release_tag"] = "v9.9.9b"
        self.assertIn("invalid historical recovery tag", rm.check(manifest))

    def test_hakua_rewrite_preserves_historical_baseline(self):
        path = "docs/HAKUA_RELEASE.md"
        [(regex, keys)] = [(rx, ks) for page, rx, ks in rm.LINES if page == path]
        old = "(app and Terminal 0.2.30, Control 0.1.79, engines 0.1.74)."
        history = "Upstream source baseline " + old
        current = "Current upstream documentation reference "
        versions = dict(product_version="1.2.3", control_version="2.3.4", engine_version="3.4.5")
        result = rm.rewrite(current + old + "\n" + history, regex, keys, versions)
        self.assertEqual(result, current + "(app and Terminal 1.2.3, Control 2.3.4, engines 3.4.5).\n" + history)

    def test_current_pages_agree_with_the_manifest(self):
        problems = rm.check(rm.load())
        self.assertEqual(problems, [], "\n".join(problems))

    def test_old_installer_names_are_found_and_rewritten(self):
        m = rm.load()
        old = "run `Strata-0.2.9-windows-x64-setup.exe` or Strata-0.2.9-linux-x86_64.AppImage.sig"
        self.assertEqual(len(rm.INSTALLER_RE.findall(old)), 2)
        fixed = rm.INSTALLER_RE.sub(lambda x: x.group(0).replace(x.group(1), m["product_version"], 1), old)
        self.assertNotIn("0.2.9", fixed)
        self.assertIn("Strata-%s-linux-x86_64.AppImage.sig" % m["product_version"], fixed)

    def test_a_held_installer_stays_named_at_its_old_version(self):
        """0.2.29: the Mac dmg stays on v0.2.28. The pages keep naming it; --check does not ask for it in the asset list; the other two names still follow the product version."""
        m = copy.deepcopy(rm.load()["upstream"])
        m["held_installers"] = ["Strata-0.2.1-macos-arm64.dmg"]
        names = rm.expand(m)
        self.assertEqual(len(names), 2)
        self.assertFalse(any(n.endswith("macos-arm64.dmg") for n in names))
        m["held_installers"] = []                                  # nothing held: all three installers follow the product version
        self.assertEqual(len(rm.expand(m)), 3)
        self.assertEqual(rm.held_installers(rm.load()), set(rm.load().get("held_installers") or []))

    def test_version_lines_are_rewritten_and_a_second_pass_changes_nothing(self):
        m = rm.load()["upstream"]
        page, regex, keys = [r for r in rm.LINES if r[0] == "AGENTS.md"][0]
        text = "Version 0.2.5, engine 0.1.1."
        once = rm.rewrite(text, regex, keys, m)
        self.assertEqual(once, "Version %s, engine %s." % (m["product_version"], m["engine_version"]))
        self.assertEqual(rm.rewrite(once, regex, keys, m), once)

    def test_a_drifting_manifest_is_reported(self):
        m = copy.deepcopy(rm.load())
        m.pop("public_version", None)
        m.pop("installer_names", None)
        m["product_version"] = "0.2.99"
        m["tag"] = "v0.2.99"
        m.pop("terminal_version", None)                             # the Terminal then has to say the product version
        problems = "\n".join(rm.check(m))
        self.assertIn("terminal/strata_cli/__init__.py says", problems)
        self.assertIn("asset list has no Strata-0.2.99-windows-x64-setup.exe", problems)

    def test_a_control_only_hotfix_is_allowed_and_a_drifting_control_is_not(self):
        """0.2.13.1: the Terminal and Control are one hotfix part ahead of the app and the engines; nothing else may differ.
        Written so it holds for a release with a hotfix part (0.2.13.1) and without one (0.2.14)."""
        m = rm.load()
        self.assertEqual(rm.check(m), [])
        wrong = copy.deepcopy(m)
        wrong["control_version"] = m["engine_version"] + ".9"       # the manifest names a Control hotfix the source does not have
        problems = "\n".join(rm.check(wrong))
        # The fork has a separate CONTROL_VERSION; native CMake is the engine,
        # not Control. Keep the upstream Terminal hotfix check below as well.
        self.assertIn("CONTROL_VERSION says", problems)
        wrong = copy.deepcopy(m)
        wrong["engine_source_version"] = "0.1.58"                 # CMake tracks the source version in the fork
        self.assertIn("CMakeLists.txt (engine) says", "\n".join(rm.check(wrong)))
        wrong = copy.deepcopy(m)
        wrong["terminal_version"] = m["product_version"] + ".9"     # the manifest names a Terminal the source does not say
        terminal = rm.code_versions()["terminal/strata_cli/__init__.py"][0]
        self.assertIn("terminal/strata_cli/__init__.py says %s" % terminal, "\n".join(rm.check(wrong)))

    def test_fork_control_and_native_versions_are_independent(self):
        from unittest.mock import patch
        manifest = copy.deepcopy(rm.load())
        self.assertIn("upstream", manifest)
        manifest["control_version"] += ".1"
        versions = rm.code_versions()
        versions["CONTROL_VERSION"] = (manifest["control_version"], "control_version")
        with patch.object(rm, "code_versions", return_value=versions):
            self.assertEqual(rm.check(manifest), [])

    def test_a_release_that_carries_its_engines_names_where_they_come_from(self):
        """0.2.15: Control 0.1.61 and the 0.1.60 engines of v0.2.14 (no engine built). Without "engines_from" Control may not be ahead of
        the engines; with it, the engines at engine_version must be packages the release offers."""
        m = copy.deepcopy(rm.load()["upstream"])
        m["engines_from"] = "v0.2.14"
        m["control_version"], m["engine_version"] = "0.1.61", "0.1.60"
        m["assets"] = [a for a in m["assets"] if not a.startswith("strata-engine-")] + ["strata-engine-0.1.60-linux-x86_64-cuda-cuda13.tar.gz"]   # the live list's engines are this release's own
        cmake = {"CMakeLists.txt (engine)": ("0.1.61", "engine_version"), "CMakeLists.txt (Control)": ("0.1.61", "control_version")}
        real = rm.code_versions
        try:
            rm.code_versions = lambda: {**real(), **cmake}
            self.assertNotIn("CMakeLists.txt (engine) says", "\n".join(rm.check(m)))
            no_from = copy.deepcopy(m)
            no_from.pop("engines_from")
            self.assertIn("CMakeLists.txt (engine) says", "\n".join(rm.check(no_from)))
            gone = copy.deepcopy(m)
            gone["engine_version"] = "0.1.58"                       # no 0.1.58 engine package in the asset list
            self.assertIn("CMakeLists.txt (engine) says", "\n".join(rm.check(gone)))
        finally:
            rm.code_versions = real

    def test_preview_uses_a_public_suffix_bound_to_the_build(self):
        m = rm.load()
        m.update(tag="v0.11.15a", public_version="0.11.15a", product_version="0.11.15+1",
                 installer_names=["Strata-v{v}-windows-x64-setup.exe"])
        self.assertEqual(rm.expand(m), ["Strata-v0.11.15a-windows-x64-setup.exe"])
        m["public_version"] = "0.11.16a"
        problems = "\n".join(rm.check(m))
        self.assertIn("public_version must use", problems)
        self.assertIn("does not match release version", problems)

    def test_a_planned_family_that_still_ships_released_false_fails_the_release_check(self):
        """0.2.25: Ling was nearly shipped hidden ("released": false). The release plan names the families; each must be released."""
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            def put(name, obj):
                with open(os.path.join(d, name + "-sources.json"), "w", encoding="utf-8") as f:
                    json.dump(obj, f)
            put("hidden", {"released": False, "sources": []})
            put("shown", {"released": True, "sources": []})
            put("noswitch", {"sources": []})
            put("stringy", {"released": "yes"})
            self.assertEqual(rm.release_switch_problems(["shown", "noswitch"], d), [])
            hidden = rm.release_switch_problems(["hidden"], d)
            self.assertEqual(len(hidden), 1)
            self.assertIn('hidden-sources.json: family hidden is planned for this release but ships "released": false', hidden[0])
            self.assertEqual(len(rm.release_switch_problems(["stringy"], d)), 1)                 # only the real true counts
            self.assertIn("cannot read", rm.release_switch_problems(["missing"], d)[0])           # a mistyped family name fails too
            self.assertIn("not a model family id", rm.release_switch_problems(["../x"], d)[0])
            self.assertEqual(len(rm.release_switch_problems(["shown", "hidden", "stringy"], d)), 2)

    def test_the_manifest_plan_and_the_option_feed_the_check(self):
        m = copy.deepcopy(rm.load())
        self.assertEqual(rm.check(m, ["ling32"]), [])                                             # the shipped Ling file is released: true
        self.assertIn("ling32", m["planned_families"])
        real = rm.release_switch_problems
        seen = []
        try:
            rm.release_switch_problems = lambda fams, data_dir=None: seen.append(list(fams)) or []
            rm.check(m, ["inkling", "ling32"])
            self.assertEqual(seen[-1], list(dict.fromkeys(m["planned_families"] + ["inkling", "ling32"])))   # manifest first, no duplicates (0.2.35: the manifest plans more than ling32)
        finally:
            rm.release_switch_problems = real
        self.assertEqual(rm.split_families("ling32, hy4  inkling"), ["ling32", "hy4", "inkling"])

    def test_installer_names_in_the_manifest_asset_list(self):
        m = rm.load()
        for name in rm.expand(m):
            self.assertIn(name, m["assets"])

    def test_unlisted_installer_is_rejected_even_when_other_releases_are_declared(self):
        from unittest.mock import patch
        original = rm.read
        with patch.object(rm, 'read', side_effect=lambda page: original(page) + ('\nStrata-9.9.9-windows-x64-setup.exe\n' if page == 'README.md' else '')):
            self.assertIn('Strata-9.9.9', '\n'.join(rm.check(rm.load())))

    def test_installer_download_tag_must_match_its_declared_asset(self):
        from unittest.mock import patch
        original = rm.read
        # An unpublished fork may not have any installers of its own.
        manifest = rm.load()
        asset = next(name for name in manifest.get('upstream', manifest)['assets']
                     if rm.INSTALLER_RE.fullmatch(name))
        with patch.object(rm, 'read', side_effect=lambda page: original(page) + (f'\nhttps://github.com/zapabob/Strata/releases/download/v9.9.9/{asset}\n' if page == 'README.md' else '')):
            self.assertIn('immutable download tag', '\n'.join(rm.check(rm.load())))

    def test_an_immutable_recovery_release_tag_accepts_product_version_installer_links(self):
        """0.13.7b: a release tag may carry another letter after the immutable release of v0.13.7 retired that tag."""
        from unittest.mock import patch
        manifest = copy.deepcopy(rm.load())
        manifest['release_tag'] = 'v' + manifest['product_version'] + 'b'
        asset = next(name for name in manifest['assets'] if rm.INSTALLER_RE.fullmatch(name))
        original = rm.read
        added = f'\nhttps://github.com/zapabob/Strata/releases/download/{manifest["release_tag"]}/{asset}\n'
        with patch.object(rm, 'read', side_effect=lambda page: original(page) + (added if page == 'README.md' else '')):
            self.assertEqual(rm.check(manifest), [])
            manifest['release_tag'] = 'v9.9.9b'
            problems = '\n'.join(rm.check(manifest))
        self.assertIn('release_tag v9.9.9b does not name product version', problems)
        self.assertIn('immutable download tag', problems)

    def test_control_is_checked_independently_of_the_engine(self):
        manifest = copy.deepcopy(rm.load())
        manifest['control_version'] = '9.9.9'
        self.assertIn('CONTROL_VERSION says', '\n'.join(rm.check(manifest)))


if __name__ == "__main__":
    unittest.main()
