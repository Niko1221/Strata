import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('volta_report', Path(__file__).with_name('volta_report.py'))
assert spec and spec.loader
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ReportTest(unittest.TestCase):
    def test_mixed(self):
        suffix = ' (volta-forever 1.0: remapped from reported 7.5)'
        names = [('Tesla V100-SXM2-16GB', '7.0' + suffix), ('Tesla T4', '7.0' + suffix),
                 ('Tesla T4', '7.5'), ('NVIDIA V1000', '7.0'), ('TITAN V', '7.0'),
                 ('V100', '7.0 (STRATA_EMULATE_CC: a test mode, the card is emulated)')]
        lines = [f'strata generate: GPU {i}: {name}, compute capability {cc}'
                 for i, (name, cc) in enumerate(names)]
        rows = list(probe.devices(lines))
        self.assertEqual([x['volta_candidate'] for x in rows], [True, False, False, False, True])
        self.assertEqual(rows[0]['reported_cc'], '7.5')
        self.assertIsNone(rows[2]['volta_forever'])

    def test_maps(self):
        paths = ['libcudart.so.13.5.88', 'libcudart.so.13', 'libcuda.so.13.5', 'libcudart.so.13.50.fake']
        maps = [f'abc-def r-xp 0 08:01 4 /cuda/{name}' for name in paths]
        maps.append('abc-def r--p 0 08:01 4 /libcudart.so.12.8')
        result = probe.report(['CUDA Version: 13.5'], list(probe.mapped_library_paths(maps)), 'custom2', 'custom')
        self.assertEqual(result['mapped_cudart_versions'], ['13.5'])
        self.assertFalse(result['custom_kernel_release_match'])
        self.assertFalse(result['inference_verified'])
        self.assertEqual(result['devices'], [])

    @patch('os.major', return_value=8, create=True)
    @patch('os.minor', return_value=1, create=True)
    def test_driver(self, *_):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'nvdriver.so'
            path.write_bytes(b'fixture')
            expected = (path, hashlib.sha256(b'fixture').hexdigest())
            entries = [(path, '08:01', str(path.stat().st_ino))]
            self.assertTrue(probe.driver_match(entries, expected))
            self.assertFalse(probe.driver_match(entries, (path, '0' * 64)))
            self.assertFalse(probe.driver_match([], expected))


if __name__ == '__main__':
    unittest.main()
