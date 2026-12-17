"""Offline route and CUDA compilation contracts; no engine execution."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'build-volta' / ('windows' if sys.platform == 'win32' else 'ubuntu')


class VoltaRoutes(unittest.TestCase):
    def test_qwen4(self):
        baseline = ROOT / 'docs/bench-results/2026-12-03-qwen4-35b-a3b-1x-v100/README.md'
        for marker in ('strata --pack pack-trunk40', '--native-dense-gguf', '--ple-gguf', 'UD-Q4_K_M'):
            self.assertIn(marker, baseline.read_text(encoding='utf-8'))
        self.assertIn('STRATA_GEOMETRY:STRING=q4_lite', (OUT / 'CMakeCache.txt').read_text(encoding='utf-8'))

    def test_ds41214(self):
        catalog = ROOT / 'terminal/data/dsv41/atomicchat-1214-iq2_xxs.json'
        entry = json.loads(catalog.read_text(encoding='utf-8'))
        self.assertEqual((entry['arch'], entry['quant'], entry['shards']), ('deepseek41', 'IQ2_XXS', 7))
        self.assertIn('STRATA_DSV41_EXE', (ROOT / 'terminal/tools/strata_mcp.py').read_text(encoding='utf-8'))

    def test_codegen(self):
        commands = json.loads((OUT / 'compile_commands.json').read_text(encoding='utf-8'))
        for target in ('strata-dsv41', 'strata_core', 'strata_kernels', 'strata_engine'):
            rows = [r for r in commands if f'/{target}.dir/' in r['output'].replace('\\', '/') and r['file'].endswith('.cu')]
            self.assertTrue(rows, target)
            for row in rows:
                for flag in ('-std=c++20', 'arch=compute_70,code=[sm_70]', 'arch=compute_70,code=[compute_70]'):
                    self.assertIn(flag, row['command'])


if __name__ == '__main__':
    unittest.main()
