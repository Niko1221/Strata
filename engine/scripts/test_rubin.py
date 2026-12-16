"""Inspect an engine executable or CUDA object, without executing it."""
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from build_rubin import BUILD, toolkit


def inspect(binary):
    default, suffix = toolkit(platform.system(), platform.machine())
    tool = Path(os.environ.get('RUBIN_CUDA_ROOT', default)) / 'bin' / ('cuobjdump' + suffix)
    if not tool.is_file():
        tool = BUILD / 'inspect' / 'bin' / ('cuobjdump' + suffix)
    if b'V13.5.37' not in subprocess.check_output([tool, '-V']):
        raise RuntimeError('cuobjdump 13.5.37 required')
    for mode, pattern, required in [
        ('-sass', r'code for sm_(\d+)\b', {'75', '86', '89', '120', '107'}),
        ('-ptx', r'\.target\s+sm_(\d+)\b', {'107'}),
    ]:
        found = set()
        with subprocess.Popen([tool, mode, binary], stdout=subprocess.PIPE) as proc:
            assert proc.stdout is not None
            regex = re.compile(pattern.encode())
            for line in proc.stdout:
                match = regex.search(line)
                if match:
                    found.add(match[1].decode())
            if proc.wait():
                raise RuntimeError(f'cuobjdump {mode} failed')
        print(binary, mode, sorted(found), flush=True)
        if required - found:
            raise RuntimeError(f'{mode}: missing {required - found}')


if __name__ == '__main__':
    assert toolkit('Linux', 'x86_64') == ('/usr/local/cuda-13.5', '')
    assert toolkit('Windows', 'AMD64')[1] == '.exe'
    inspect(Path(sys.argv[1]).resolve(strict=True))
