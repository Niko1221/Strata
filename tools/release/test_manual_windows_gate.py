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


if __name__ == '__main__':
    unittest.main()
