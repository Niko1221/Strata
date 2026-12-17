"""Inspect the linked engines without loading CUDA or running inference."""
from pathlib import Path
import re
import subprocess
import sys


def verify(out, target, cuda):
    suffix = '.exe' if sys.platform == 'win32' else ''
    binary, = out.rglob(target + suffix)
    tool = cuda / 'bin' / ('cuobjdump' + suffix)
    for mode, pattern in [('elf', r'\bsm_70\.cubin\b'), ('ptx', r'\bsm_70\.ptx\b')]:
        listing = subprocess.check_output([tool, '--list-' + mode, binary], text=True)
        (out / f'{target}.{mode}.txt').write_text(listing, encoding='utf-8')
        if not re.search(pattern, listing):
            raise ValueError(f'{binary}: missing sm_70 {mode}')
        print(binary, mode, len(re.findall(pattern, listing)))


if __name__ == '__main__':
    verify(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
