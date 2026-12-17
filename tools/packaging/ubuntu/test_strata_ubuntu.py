import tempfile
import unittest
from pathlib import Path

import importlib.util

spec = importlib.util.spec_from_file_location('strata_ubuntu', Path(__file__).with_name('strata_ubuntu.py'))
assert spec and spec.loader
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class UbuntuTest(unittest.TestCase):
    def test_host(self):
        good = ['Linux', 'x86_64', {'ID': 'ubuntu', 'VERSION_ID': '24.04'}, (3, 12)]
        gate.host(*good)
        for index, wrong in enumerate(['Windows', 'aarch64', {'ID': 'debian', 'VERSION_ID': '13'}, (3, 13)]):
            args = good.copy()
            args[index] = wrong
            with self.assertRaises(ValueError):
                gate.host(*args)

    def test_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                gate.audit(root)
            (root / 'nested').mkdir()
            (root / 'strata').write_bytes(b'\x7fELF')
            gate.audit(root)
            for name, data in [('node.ExE', b''), ('a.DLL', b''), ('strata.so', b'MZ')]:
                bad = root / 'nested' / name
                bad.write_bytes(data)
                with self.assertRaises(ValueError):
                    gate.audit(root)
                bad.unlink()
            (root / 'escape').symlink_to(root.parent)
            with self.assertRaises(ValueError):
                gate.audit(root)

    def test_profiles(self):
        for name, release, variant in [('volta', '12.8', 'cuda12'), ('modern', '13.5', 'cuda13')]:
            env = gate.cuda_env(name, Path('/cuda'), f'release {release}, V')
            self.assertEqual(env['VARIANT'], variant)
            self.assertEqual('70' in env['ARCHS'].split(';'), name == 'volta')
            with self.assertRaises(ValueError):
                gate.cuda_env(name, Path('/cuda'), 'release 12.9, V')


if __name__ == '__main__':
    unittest.main()
