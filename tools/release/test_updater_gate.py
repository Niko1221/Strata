import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import updater_gate as gate


class Gate(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tag = 'v1.2.3'
        rows = {}
        for target, suffix in gate.TARGETS.items():
            name = 'Strata-v1.2.3-' + suffix
            data = target.encode()
            (self.d / name).write_bytes(data)
            (self.d / (name + '.sig')).write_text('fixture')
            rows[target] = dict(signature='fixture', url=gate.BASE + self.tag + '/' + name,
                                sha256=hashlib.sha256(data).hexdigest(), size=len(data))
        self.payload: dict = dict(schema_version=1, channel='stable', sequence=1,
                            generated_at='2026-01-01T00:00:00Z', app=dict(version='1.2.3', platforms=rows))
        self.save()
        (self.d / 'strata-feed.json.sig').write_text('{}')
        self.m = dict(tag=self.tag, product_version='1.2.3', assets=[x.name for x in self.d.iterdir()] + ['latest.json'])

    def save(self):
        (self.d / 'strata-feed.json').write_text(json.dumps(self.payload))

    def check(self, generate=True):
        gate.check(self.d, self.m, self.tag, 'fixture', generate)

    @patch.object(gate.signing, 'minisign_verify')
    def test_prepare(self, _):
        output = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'input.json'
        gate.prepare(self.d, self.m, self.tag, 'fixture', output)
        self.assertEqual(gate.load(output)['platforms'], self.payload['app']['platforms'])

    def test_bad_cli_signature(self):
        with self.assertRaises(gate.feed.FeedError):
            self.check()
        self.assertFalse((self.d / 'latest.json').exists())

    @patch.object(gate.signing, 'verify_bytes', return_value=gate.KEY)
    def test_bad_minisign(self, _):
        with self.assertRaises(gate.signing.SignatureError):
            self.check()

    @patch.object(gate.signing, 'verify_bytes', return_value=gate.KEY)
    @patch.object(gate.signing, 'minisign_verify')
    def test_roundtrip(self, minisign, _):
        self.check()
        self.assertEqual(minisign.call_count, 2)
        self.check(False)
        for name in self.m['assets']:
            with self.subTest(name=name):
                path = self.d / name
                data = path.read_bytes()
                path.unlink()
                with self.assertRaises(ValueError):
                    self.check(False)
                path.write_bytes(data)
        (self.d / 'latest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.check(False)

    @patch.object(gate.signing, 'verify_bytes', return_value=gate.KEY)
    @patch.object(gate.signing, 'minisign_verify')
    def test_drift(self, *_):
        with self.assertRaises(ValueError):
            gate.contract(self.m, 'v1.2.4')
        row = self.payload['app']['platforms']['linux-x86_64']
        for key, value in [('url', row['url'].replace(self.tag, 'latest')), ('sha256', '0'*64),
                           ('signature', 'other'), ('size', 1)]:
            with self.subTest(key=key), patch.dict(row, {key: value}):
                self.save()
                with self.assertRaises(ValueError):
                    self.check()
        self.assertFalse((self.d / 'latest.json').exists())
