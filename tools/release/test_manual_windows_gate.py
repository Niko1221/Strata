import hashlib
import io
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


if __name__ == '__main__':
    unittest.main()
