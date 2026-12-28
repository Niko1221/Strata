"""--engine-launcher wraps the engine command on every start, restart() included."""
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from serve.server import StrataEngine, _launcher_argv

FAKE = r'''
import json
import sys
from pathlib import Path
Path(sys.argv[sys.argv.index('--argv-file') + 1]).write_text(json.dumps(sys.argv))
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
'''

WRAPPER = r'''
import json
import os
import subprocess
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps(sys.argv))
if os.name == 'nt':   # no exec on Windows: spawn and exit (the job object still contains the engine)
    sys.exit(subprocess.call(sys.argv[3:]))
os.execvp(sys.argv[3], sys.argv[3:])   # become the engine process, like rocprofv3/perf/taskset do
'''


class EngineLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        py = self.root / 'fake_engine.py'
        if os.name == 'nt':   # no shebangs on Windows: a .cmd runs the same fake engine
            py.write_text(FAKE)
            self.exe = self.root / 'fake_engine.cmd'
            self.exe.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            self.exe = py
            py.write_text('#!' + sys.executable + '\n' + FAKE)
            py.chmod(0o700)
        self.wrapper = self.root / 'wrapper.py'
        self.wrapper.write_text(WRAPPER)
        self.engine_argv = self.root / 'engine_argv.json'
        self.wrapper_argv = self.root / 'wrapper_argv.json'
        self.args = ['--argv-file', str(self.engine_argv), '--mode', 'x']

    def launcher(self):
        # the wrapper records its argv, then runs the rest of the command (the engine)
        return ' '.join(shlex.quote(p) for p in (sys.executable, str(self.wrapper), str(self.wrapper_argv), '--'))

    def engine(self):
        e = StrataEngine(str(self.exe), self.args, launcher=self.launcher())
        self.addCleanup(e.close)
        return e

    def test_launcher_wraps_the_engine_command(self):
        self.engine()
        wrapped = json.loads(self.wrapper_argv.read_text())   # wrapper, record, '--', exe, '--serve', ...
        self.assertEqual(wrapped[2], '--')
        self.assertEqual(wrapped[3], str(self.exe))
        self.assertEqual(wrapped[4], '--serve')
        self.assertEqual(json.loads(self.engine_argv.read_text())[1:], ['--serve', *self.args])

    def test_no_launcher_spawns_the_engine_directly(self):
        e = StrataEngine(str(self.exe), self.args)
        self.addCleanup(e.close)
        self.assertFalse(self.wrapper_argv.exists())
        self.assertEqual(json.loads(self.engine_argv.read_text())[1:], ['--serve', *self.args])

    def test_restart_keeps_the_launcher(self):
        e = self.engine()
        for record in (self.wrapper_argv, self.engine_argv):   # clear, or the asserts below read the first launch's records
            record.unlink()
        e.restart()
        self.assertEqual(json.loads(self.wrapper_argv.read_text())[3], str(self.exe))
        self.assertEqual(json.loads(self.engine_argv.read_text())[1:], ['--serve', *self.args])


class LauncherArgv(unittest.TestCase):
    def test_none_and_empty(self):
        self.assertEqual(_launcher_argv(None), [])
        for bad in ('', '   ', 42):
            with self.assertRaises(ValueError):
                _launcher_argv(bad)

    def test_unbalanced_quotes_are_named(self):
        with self.assertRaisesRegex(ValueError, 'engine-launcher'):
            _launcher_argv('"unterminated')

    @unittest.skipIf(os.name == 'nt', 'POSIX quoting rules')
    def test_quoted_arguments_with_spaces(self):
        self.assertEqual(_launcher_argv('prof --label "two words" --'), ['prof', '--label', 'two words', '--'])

    @unittest.skipUnless(os.name == 'nt', 'Windows path rules')
    def test_windows_paths_keep_their_backslashes(self):
        self.assertEqual(_launcher_argv(r'C:\Tools\perf.exe record -g --'), [r'C:\Tools\perf.exe', 'record', '-g', '--'])
        self.assertEqual(_launcher_argv(r'"C:\My Tools\perf.exe" record --'), [r'C:\My Tools\perf.exe', 'record', '--'])


if __name__ == '__main__':
    unittest.main()
