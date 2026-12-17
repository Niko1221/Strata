"""Offline V100 regression build. Run in VS 2022 x64 shell or Ubuntu x86_64."""
import os
from pathlib import Path
import subprocess as sp
import sys

ROOT = Path(__file__).resolve().parents[1]
WIN = sys.platform == 'win32'
CUDA = Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8' if WIN else '/usr/local/cuda-12.8')
OUT = ROOT.parent / 'build-volta' / ('windows' if WIN else 'ubuntu')
EXT = '.exe' if WIN else ''


def main():
    nvcc = CUDA / 'bin' / ('nvcc' + EXT)
    os.environ.update(CUDA_PATH=str(CUDA), CUDACXX=str(nvcc), CUDA_VISIBLE_DEVICES='',
                      PATH=str(CUDA / 'bin') + os.pathsep + os.environ['PATH'])
    if 'release 12.8,' not in sp.check_output([nvcc, '-V'], text=True):
        raise RuntimeError('CUDA 12.8 required')
    sp.check_call(['cmake', '-S', ROOT / 'engine', '-B', OUT, '-G', 'Ninja',
                   '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
                   f'-DCMAKE_CUDA_COMPILER={nvcc.as_posix()}', f'-DCUDAToolkit_ROOT={CUDA.as_posix()}',
                   '-DCMAKE_CXX_STANDARD=20', '-DCMAKE_CUDA_STANDARD=20',
                   '-DCMAKE_CUDA_ARCHITECTURES=70-real;70-virtual',
                   '-DSTRATA_EXPERIMENTAL_SM60=ON', '-DSTRATA_ENABLE_CUDA=ON',
                   '-DSTRATA_BUILD_TESTS=OFF', '-DSTRATA_ENABLE_Q38=OFF',
                   '-DSTRATA_GEOMETRY=q4_lite', '-DSTRATA_BUILD_DSV41=ON'])
    failed = False
    for target in ('strata-dsv41', 'strata'):
        if sp.call(['cmake', '--build', OUT, '--parallel', '1', '--target', target]):
            failed = True
            continue
        failed |= bool(sp.call([sys.executable, ROOT / 'tests/test_volta_binary.py', OUT, target, CUDA]))
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
