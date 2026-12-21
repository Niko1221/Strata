import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
import stat
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import manual_windows_gate as gate


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Manual(unittest.TestCase):
    def setUp(self):
        self.setup = 'Strata-0.12.7-windows-x64-setup.exe'
        self.zip = 'Strata-0.12.7-windows-x64-portable.zip'
        self.files: dict[str, bytes] = {self.setup: b'installer', self.zip: b'archive'}
        self.freeze()

    def freeze(self):
        data = ''.join(f'{digest(self.files[n])}  {n}\n' for n in (self.setup, self.zip)).encode()
        self.files['SHA256SUMS'] = data
        self.pin = digest(data)

    def check(self):
        gate.verify_set(self.files.keys(), lambda n: io.BytesIO(self.files[n]), self.pin)

    def test_valid(self):
        self.check()

    def test_renamed_payload_even_if_pinned(self):
        for name in (self.setup, self.zip):
            with patch.dict(self.files), self.assertRaises(ValueError):
                other = name.replace('0.12.7', '0.12.6')
                self.files[other] = self.files.pop(name)
                data = self.files['SHA256SUMS'].replace(name.encode(), other.encode())
                self.files['SHA256SUMS'] = data
                self.pin = digest(data)
                self.check()

    def test_wrong_set(self):
        for name in ('latest.json', 'strata-feed.json', 'x.sig', 'SHA256SUMS.txt', '.hidden'):
            with patch.dict(self.files, {name: b'x'}), self.assertRaises(ValueError):
                self.check()
        for name in list(self.files):
            with patch.dict(self.files), self.assertRaises(ValueError):
                del self.files[name]
                self.check()

    def test_changed(self):
        for name in list(self.files):
            with patch.dict(self.files, {name: b'bad'}), self.assertRaises(ValueError):
                self.check()

    def test_empty_even_if_pinned(self):
        for name in (self.setup, self.zip):
            with patch.dict(self.files, {name: b''}), self.assertRaises(ValueError):
                self.freeze()
                self.check()

    def test_rewritten_manifest(self):
        old = self.pin
        self.files[self.zip] = b'replaced'
        self.freeze()
        self.pin = old
        with self.assertRaises(ValueError):
            self.check()

    def test_invalid_rows_even_if_pinned(self):
        data = self.files['SHA256SUMS']
        for bad in (b'', data * 2, data.replace(b'Strata', b'../Strata'), data + b'\n'):
            self.files['SHA256SUMS'] = bad
            self.pin = digest(bad)
            with self.assertRaises(ValueError):
                self.check()

    def test_links_and_special(self):
        for mode, links, attrs in [(stat.S_IFLNK, 1, 0), (stat.S_IFREG, 2, 0),
                                   (stat.S_IFREG, 1, 1024), (stat.S_IFIFO, 1, 0),
                                   (stat.S_IFDIR, 1, 1024)]:
            info = SimpleNamespace(st_mode=mode, st_nlink=links, st_file_attributes=attrs)
            with patch.object(Path, 'lstat', return_value=info), self.assertRaises(ValueError):
                gate.inspect_path(Path('stage'), directory=mode == stat.S_IFDIR)


class ReleaseContract(unittest.TestCase):
    def setUp(self):
        self.tag = 'v0.13.1'
        self.payloads = ('Strata-0.13.1-windows-x64-setup.exe', 'Strata-0.13.1-windows-x64-portable.zip')
        self.manifest = dict(tag=self.tag, product_version='0.13.1', distribution='unsigned-manual',
                             installer_names=[self.payloads[0]], assets=[*self.payloads, 'SHA256SUMS'],
                             windows_qualified=True)
        self.files = dict(zip(self.payloads, (b'new installer', b'new archive'), strict=True))
        receipt = ''.join(f'{digest(v)}  {k}\n' for k, v in self.files.items()).encode('ascii')
        self.files['SHA256SUMS'] = receipt
        self.pin = digest(receipt)

    def test_exact_manifest_and_staged_bytes(self):
        names = gate.contract(self.manifest, self.tag)
        self.assertEqual(names, self.payloads)
        self.assertEqual(gate.validate_receipt(self.files['SHA256SUMS'], names), self.pin)
        gate.verify_set(self.files, lambda n: io.BytesIO(self.files[n]), self.pin, names)
        with self.assertRaises(ValueError):
            gate.verify_set(self.files, lambda n: io.BytesIO(self.files[n]), self.pin)
        with self.assertRaises(ValueError):
            gate.verify_set(self.files, lambda n: io.BytesIO(self.files[n]+b'!'), self.pin, names)

    def test_candidate_check_does_not_qualify(self):
        candidate = dict(self.manifest, windows_qualified=False)
        self.assertEqual(gate.contract(candidate, self.tag, candidate=True), self.payloads)
        with self.assertRaisesRegex(ValueError, 'not qualified'):
            gate.contract(candidate, self.tag)
        for value in ('false', 1, 'true', None):
            with self.assertRaises(ValueError):
                gate.contract(dict(self.manifest, windows_qualified=value), self.tag, candidate=True)

    def test_wrong_tag_wrong_version_and_signed_lane(self):
        for field, value in [('distribution','signed'), ('product_version','0.13.0'),
                             ('tag', 'v0.13.0'), ('installer_names',[self.payloads[1]]),
                             ('assets', [*self.payloads,'SHA256SUMS','latest.json']),
                             ('assets', dict.fromkeys(self.manifest['assets'])),
                             ('assets', [*self.payloads, None]),
                             ('assets', [*self.payloads, 'SHA256SUMS', self.payloads[0]])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.contract(dict(self.manifest, **{field:value}), self.tag)
        for value in ('v0.13.0', 'v0.013.1', 'v0.13.1a', '../v0.13.1', 'v0.13.1\n', None):
            with self.subTest(tag=value), self.assertRaises(ValueError):
                gate.contract(self.manifest, value)

    def test_frozen_checksums_have_exactly_two_named_lf_rows(self):
        data = self.files['SHA256SUMS']
        rows = data.splitlines(keepends=True)
        reverse = rows[1] + rows[0]
        self.assertEqual(gate.validate_receipt(reverse,self.payloads), digest(reverse))
        for invalid in (rows[0]*2, data+b'\n', data.rstrip(), data.replace(b'\n',b'\r\n'),
                        data.replace(b'  ',b' *'), data.replace(b'0.13.1',b'0.12.7')):
            with self.subTest(data=invalid), self.assertRaises(ValueError):
                gate.validate_receipt(invalid,self.payloads)

    def test_no_duplicate_manifest_keys(self):
        with self.assertRaisesRegex(ValueError,'duplicate'):
            gate.load_manifest(SimpleNamespace(read_text=lambda **kwargs:'{"tag":"v0.13.0","tag":"v0.13.1"}'))


class CandidateStage(unittest.TestCase):
    """Exercise the real filesystem and ZIP reader with tiny, inert byte strings."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temp = Path(temporary.name).resolve()
        self.root = self.temp / 'work'
        self.stage = self.temp / 'downloads'
        self.installed = self.temp / 'installation'
        self.manifest = self.root / 'docs/data/release.json'
        self.tauri = self.root / 'app/desktop/src-tauri'
        self.release = self.tauri / 'target/release'
        self.setup = self.release / 'bundle/nsis/Strata_0.13.1_x64-setup.exe'
        self.names = gate.payload_names('v0.13.1')
        self.data = dict(tag='v0.13.1', product_version='0.13.1', distribution='unsigned-manual',
                         installer_names=[self.names[0]], assets=[*self.names, gate.SUMS], windows_qualified=False)
        self.config = dict(productName='Strata', bundle=dict(resources=dict(gate.RESOURCES), createUpdaterArtifacts=False))
        self.payload = {
            gate.SHELL: b'MZshell', 'host/dist/index.html': b'UI', 'host/server/index.mjs': b'host',
            'host/package.json': b'{"version":"0.13.1"}', 'host/hakua-chatbot.enabled': b'',
            'node/node.exe': b'MZnode', 'control/VERSION': b'0.13.1\n', 'control/python/python.exe': b'MZpython',
            'control/strata.py': b'pass', 'harness/BUNDLE.json': b'{}', 'notices/NOTICES.json': b'{}',
            'harness/node_modules/example/LICENSE': b'license', 'control/python/cacert.pem': b'public',
        }
        self.write(self.manifest, json.dumps(self.data).encode())
        self.write(self.root / 'VERSION', b'0.13.1\n')
        self.write(self.tauri / 'tauri.conf.json', json.dumps(self.config).encode())
        self.write(self.setup, b'MZsetup')
        self.write(self.installed / 'uninstall.exe', b'MZuninstall')
        self.write(self.release / 'unrelated.txt', b'private')
        self.write(self.tauri / 'resources/engine-bundle/model.gguf', b'private')
        for name, body in self.payload.items():
            self.write(self.source(name), body)
            self.write(self.installed / name, body)
        root = patch.object(gate, 'ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)

    @staticmethod
    def write(path, body):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body)

    def source(self, name):
        if name == gate.SHELL:
            return self.release / name
        if name.startswith('host/'):
            return self.root / 'app' / name
        return self.tauri / 'resources' / name

    def build(self):
        return gate.build_stage(self.stage, self.manifest, self.installed)

    def test_cli_build_matches_installation_without_qualifying(self):
        original = self.manifest.read_bytes()
        argv = ['gate', '--build-stage', str(self.stage), '--manifest', str(self.manifest), '--installed', str(self.installed)]
        with patch.object(sys, 'argv', argv), patch('sys.stdout', io.StringIO()):
            gate.main()
        receipt = (self.stage / gate.SUMS).read_bytes()
        gate.verify(self.stage, gate.validate_receipt(receipt, self.names), self.names)
        self.assertEqual((self.stage / self.names[0]).read_bytes(), self.setup.read_bytes())
        with zipfile.ZipFile(self.stage / self.names[1]) as archive:
            self.assertEqual(archive.namelist(), sorted(self.payload))
            self.assertEqual({key: archive.read(key) for key in archive.namelist()}, self.payload)
        self.assertEqual(original, self.manifest.read_bytes())
        self.assertEqual(list(self.manifest.parent.iterdir()), [self.manifest])
        with self.assertRaises(ValueError):
            gate.contract(self.data, self.data['tag'])

    def test_refuses_wrong_installer_and_versions(self):
        self.write(self.setup.with_name('old.exe'), b'MZold')
        with self.assertRaisesRegex(ValueError, 'NSIS'):
            self.build()
        self.setup.with_name('old.exe').unlink()
        for path in (self.source('control/VERSION'), self.root / 'VERSION'):
            original = path.read_bytes()
            self.write(path, b'0.12.7')
            with self.assertRaisesRegex(ValueError, 'version'):
                self.build()
            self.write(path, original)
        self.write(self.manifest, json.dumps(dict(self.data, windows_qualified=True)).encode())
        with self.assertRaisesRegex(ValueError, 'unqualified'):
            self.build()

    def test_mismatched_installed_bytes_leave_no_stage(self):
        for name in ('host/server/index.mjs', gate.SHELL, 'control/python/python.exe'):
            path = self.installed / name
            for body in (b'', b'changed', self.payload[name] + b'!'):
                self.write(path, body)
                with self.subTest(name=name, body=body), self.assertRaises(ValueError):
                    self.build()
                self.assertFalse(self.stage.exists())
            self.write(path, self.payload[name])

    def test_missing_or_extra_files_fail_closed(self):
        extra = self.installed / 'notes.txt'
        self.write(extra, b'user state')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.build()
        extra.unlink()
        (self.installed / 'node/node.exe').unlink()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.build()
        self.assertFalse(self.stage.exists())

    def test_refuses_extra_or_redirected_resources(self):
        for origin, target in [('../../../keys', 'extras'), ('resources/node', '../escape'), ('resources/node', 'control')]:
            modified = json.loads(json.dumps(self.config))
            modified['bundle']['resources'][origin] = target
            self.write(self.tauri / 'tauri.conf.json', json.dumps(modified).encode())
            with self.assertRaisesRegex(ValueError, 'mappings'):
                self.build()

    def test_private_files_in_both_trees_still_fail(self):
        for name in ('control/.env.local', 'host/server/credentials.json', 'node/private.key',
                     'control/model.GGUF', 'host/dist/weights.safetensors', 'harness/local-backends/model.bin'):
            for path in (self.installed / name, self.source(name)):
                self.write(path, b'private')
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'private'):
                self.build()
            for path in (self.installed / name, self.source(name)):
                path.unlink()

    def test_only_exact_reviewed_control_vector_path_and_digest(self):
        self.assertEqual(gate.VECTOR_SHA256, 'ef0724c5b79297e481017be85769832bc26eb220c984ecba2b0e1b0c8426312b')
        for name in (gate.VECTOR, gate.VECTOR.replace('control/', 'harness/')):
            for path in (self.installed / name, self.source(name)):
                self.write(path, b'fixture')
        with patch.object(gate, 'VECTOR_SHA256', digest(b'fixture')), self.assertRaisesRegex(ValueError, 'private'):
            self.build()
        other = gate.VECTOR.replace('control/', 'harness/')
        for path in (self.installed / other, self.source(other)):
            path.unlink()
        with self.assertRaisesRegex(ValueError, 'projection digest'):
            self.build()
        with patch.object(gate, 'VECTOR_SHA256', digest(b'fixture')):
            self.build()
        with zipfile.ZipFile(self.stage / self.names[1]) as archive:
            self.assertEqual(archive.read(gate.VECTOR), b'fixture')

    def test_sdk_source_folder_does_not_permit_private_credentials(self):
        base = 'harness/node_modules/@anthropic-ai/sdk/lib/credentials'
        gate.check_name(base, directory=True)
        gate.check_name(base + '/identity-token.d.mts')
        for name in ('harness/private/credentials', base + '/private.json', base + '/token.json', base + '/.env'):
            with self.assertRaises(ValueError):
                gate.check_name(name)

    def test_no_reuse_or_escape(self):
        self.stage.mkdir()
        self.write(self.stage / 'keep.txt', b'untouched')
        for stage in (self.stage, self.root / 'build', self.installed / 'staging', self.root / '..' / 'escaped'):
            with self.assertRaises(ValueError):
                gate.build_stage(stage, self.manifest, self.installed)
        self.assertEqual((self.stage / 'keep.txt').read_bytes(), b'untouched')

    def test_refuses_linked_payloads_and_allows_cargo_deps_only(self):
        source = self.source(gate.SHELL)
        link = self.temp / 'linked.exe'
        os.link(source, link)
        with self.assertRaises((OSError, ValueError)):
            self.build()
        link.unlink()
        deps = self.release / 'deps'
        deps.mkdir()
        os.link(source, deps / 'strata_desktop-0123456789abcdef.exe')
        self.build()

    def test_refuses_directory_symlink(self):
        link = self.installed / 'unexpected'
        try:
            link.symlink_to(self.root, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f'symlink permission: {exc}')
        with self.assertRaises(ValueError):
            self.build()

    def test_no_mixed_cli_modes(self):
        argv = ['gate', '--build-stage', str(self.stage), '--manifest', str(self.manifest), '--installed', str(self.installed)]
        for flags in (['--candidate'], ['--tag', 'v0.13.1'], ['--sums-sha256', 'a' * 64], ['check']):
            with patch.object(sys, 'argv', argv + flags), patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
                gate.main()
        self.assertFalse(self.stage.exists())


if __name__ == '__main__':
    unittest.main()
