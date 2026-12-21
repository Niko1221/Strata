"""Exercise the Linux source-build launcher and its real CMake geometry cache."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
TOOLS = ('bash', 'cmake', 'ninja', 'gcc', 'g++')


@unittest.skipUnless(sys.platform == 'linux' and all(shutil.which(tool) for tool in TOOLS),
                     'requires Linux with Bash, CMake, Ninja, and host compilers')
class SyclBuildGeometry(unittest.TestCase):
    def test_explicit_geometry_on_fresh_and_cached_configures(self):
        with tempfile.TemporaryDirectory(prefix='strata-sycl-shape-') as scratch:
            root = Path(scratch)
            tool_dir = root / 'bin'
            tool_dir.mkdir()
            # Only configure and run Ninja's help target. The host compilers are enough for CMake's compiler probes.
            (tool_dir / 'icx').symlink_to(shutil.which('gcc'))
            (tool_dir / 'icpx').symlink_to(shutil.which('g++'))
            env = {**os.environ, 'PATH': f'{tool_dir}{os.pathsep}{os.environ["PATH"]}',
                   'REPO': str(REPO), 'BUILD_DIR': str(root / 'build')}
            for key in ('AOT', 'I8_ESIMD', 'IQ_DECODE_FAST', 'SPIN_MAX', 'STRATA_GEOMETRY', 'TLA_DIR'):
                env.pop(key, None)

            def configure(geometry=None):
                options = env if geometry is None else {**env, 'STRATA_GEOMETRY': geometry}
                return subprocess.run(['bash', str(REPO / 'engine/sycl/tools/build.sh'), 'help'],
                                      env=options, capture_output=True, text=True, timeout=60)

            def check_geometry(geometry):
                cache = (root / 'build/CMakeCache.txt').read_text()
                self.assertIn(f'STRATA_GEOMETRY:STRING={geometry}\n', cache)

            fresh = configure('q4_lite')
            self.assertEqual(fresh.returncode, 0, fresh.stdout + fresh.stderr)
            check_geometry('q4_lite')
            selected = root / 'build/strata_geometry/strata/core/geometry_selected.hpp'
            self.assertIn('/geometries/q4_lite.hpp', selected.read_text())

            cached = configure('flash_next')
            self.assertEqual(cached.returncode, 0, cached.stdout + cached.stderr)
            check_geometry('flash_next')
            ninja = (root / 'build/build.ninja').read_text()
            self.assertNotIn(f'-I{root / "build/strata_geometry"}', ninja)

            self.assertEqual(configure('q4_lite').returncode, 0)
            self.assertEqual(configure().returncode, 0)
            check_geometry('q4_lite')

            invalid = configure('missing-shape')
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn('STRATA_GEOMETRY=missing-shape', invalid.stdout + invalid.stderr)
            self.assertNotIn('BUILD EXIT', invalid.stdout)


if __name__ == '__main__':
    unittest.main()
