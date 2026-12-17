"""Run the compiled CUDA probe using tiny, model-independent GGUF fixtures."""
from pathlib import Path
import subprocess
import struct
import sys


def string(value):
    return struct.pack('<Q', len(value)) + value.encode()


def fixture(path):
    data = struct.pack('<4sIQQ', b'GGUF', 3, 2, 1)
    data += string('general.architecture') + struct.pack('<I', 8) + string('controlvector')
    for index in [2, 3]:
        data += string(f'direction.{index}') + struct.pack('<IQIQ', 1, 3, 0, 32*(index-2))
    data += bytes(-len(data) % 32)
    path.write_bytes(data + struct.pack('<fff20xfff', 3, 4, 0, 0, 0, 8))


def run(exe, path):
    fixture(path)
    args = [exe, '--control-vector-scaled', str(path)+':1', '--control-vector-layer-range', '2', '3', '--cvec-mode', 'project']
    subprocess.run(args, check=True)
    for i, value in [(2, str(path)+':nan'), (4, '0'), (4, '1'), (5, '4'), (7, 'add')]:
        bad = args.copy()
        bad[i] = value
        if subprocess.run(bad).returncode != 2:
            raise RuntimeError(bad)
    path.write_bytes(path.read_bytes()[:-1])
    if subprocess.run(args).returncode != 2:
        raise RuntimeError('truncated GGUF accepted')
    print('PASS 6 rejection cases')


if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        run(str(Path(sys.argv[1]).resolve()), Path(tmp).resolve()/'vector.gguf')
