"""Run with Python 3.12 from x64 Native Tools or Ubuntu x86_64. No GPU execution."""
import os
import platform
from pathlib import Path
import subprocess
import sys

ENGINE = Path(__file__).resolve().parents[1]
BUILD = ENGINE.parent.parent / 'build-rubin'


def toolkit(system, machine):
    if machine.lower() not in ('amd64', 'x86_64'):
        raise ValueError('x86_64 only')
    if system == 'Windows':
        return 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5', '.exe'
    if system == 'Linux':
        return '/usr/local/cuda-13.5', ''
    raise ValueError(system)


def main():
    if sys.version_info[:2] != (3, 12):
        sys.exit('Python 3.12 required')
    default, suffix = toolkit(platform.system(), platform.machine())
    root = Path(os.environ.get('RUBIN_CUDA_ROOT', default)).resolve(strict=True)
    nvcc = root / 'bin' / ('nvcc' + suffix)
    tmp = BUILD / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp), CUDA_PATH=str(root),
                      PATH=str(root / 'bin') + os.pathsep + os.environ['PATH'],
                      CMAKE_BUILD_PARALLEL_LEVEL='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(['cmake', '-S', ENGINE, '-B', BUILD, '-G', 'Ninja',
                    '-DCMAKE_BUILD_TYPE=Release', '-DSTRATA_ENABLE_CUDA=ON',
                    '-DSTRATA_CUDA_RUBIN_DIST=ON', '-DSTRATA_BUILD_TESTS=OFF',
                    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', f'-DCMAKE_CUDA_COMPILER={nvcc}',
                    f'-DCUDAToolkit_ROOT={root}', f'-DPython3_EXECUTABLE={sys.executable}'], check=True)
    subprocess.run(['cmake', '--build', BUILD, '--parallel', '1', '--target', 'strata'], check=True)
    subprocess.run([sys.executable, '-B', Path(__file__).with_name('test_rubin.py'),
                    BUILD / ('strata' + suffix)], check=True)


if __name__ == '__main__':
    main()
