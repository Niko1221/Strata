"""Ubuntu host gate. No downloads or build unless explicitly requested."""
import argparse
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

PACK = Path(__file__).resolve().parents[1]
ROOT = PACK.parents[1]
CUDA = {'volta': ('12.8', 'cuda12', '60;61;70;75;80;86;120;89'),
        'modern': ('13.5', 'cuda13', '75;86;89;120')}


def host(system, machine, release, version):
    if (system, machine, release.get('ID'), release.get('VERSION_ID'), version[:2]) != (
            'Linux', 'x86_64', 'ubuntu', '24.04', (3, 12)):
        raise ValueError('requires Ubuntu 24.04 x86_64 Linux and Python 3.12')


def audit(folder):
    """Inspect an unpacked payload, not a mixed-platform source checkout."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f'invalid payload: {folder}')
    base = folder.resolve()
    count = 0
    for entry in folder.iterdir():
        count += inspect_entry(entry, base)
    if not count:
        raise ValueError(f'empty payload: {folder}')


def inspect_entry(entry, base):
    if entry.name.lower().endswith(('.exe', '.dll')):
        raise ValueError(f'Windows payload: {entry}')
    if entry.is_symlink():
        if not entry.resolve(strict=True).is_relative_to(base):
            raise ValueError(f'external link: {entry}')
        return 0  # its target is visited by the physical tree walk
    if entry.is_dir():
        return sum(inspect_entry(child, base) for child in entry.iterdir())
    if not entry.is_file():
        raise ValueError(f'non-file: {entry}')
    with entry.open('rb') as stream:
        if stream.read(2) == b'MZ':
            raise ValueError(f'Windows executable: {entry}')
    return 1


def cuda_env(profile, toolkit, banner):
    release, variant, archs = CUDA[profile]
    if not re.search(r'\brelease\s+' + re.escape(release) + r'(?=,|\s|$)', banner):
        raise ValueError(f'{profile} requires nvcc {release}')
    return dict(VARIANT=variant, ARCHS=archs, CUDA_HOME=str(toolkit),
                CUDACXX=str(toolkit / 'bin/nvcc'), PYTHON=sys.executable,
                PATH=f"{toolkit}/bin:{os.environ['PATH']}", Q4LITE_IN_CUDA_PACKAGE='0')


def build_engine(profile, out):
    toolkit = Path('/usr/local/cuda-' + CUDA[profile][0])
    banner = subprocess.check_output([toolkit / 'bin/nvcc', '--version'], text=True)
    env = os.environ.copy()
    env.update(cuda_env(profile, toolkit, banner))
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out.parent) as build:
        env.update(BUILD=build, OUT=str(out))
        subprocess.run(['sh', PACK / 'build_cuda_linux.sh'], cwd=ROOT, env=env, check=True)
    audit(out)


def build_app(args, out):
    if not re.fullmatch('[0-9a-f]{40}', args.commit or '') or not re.fullmatch(
            '[0-9a-f]{64}', args.tree_hash or ''):
        raise ValueError('provide local release --commit and --tree-hash (no skip)')
    if not args.archive or not args.archive.is_file() or not args.inputs:
        raise ValueError('provide --archive (local git archive) and --inputs')
    audit(args.inputs)
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(['bash', PACK / 'appimage/build_appimage.sh', '--commit', args.commit,
                    '--tree-hash', args.tree_hash, '--src-tgz', args.archive.resolve(),
                    '--inputs', args.inputs.resolve(), '--state', out], cwd=ROOT, check=True)
    # The existing finish/report gates already extract the final image.
    if len(list((out / 'out').glob('*linux-x86_64.AppImage'))) != 1:
        raise ValueError('expected one Linux AppImage')
    audit(out / 'rx/squashfs-root')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['check', 'appimage', *CUDA])
    parser.add_argument('--payload', type=Path, help='unpacked Linux staging directory')
    parser.add_argument('--out', type=Path, help='new build/state directory')
    parser.add_argument('--commit')
    parser.add_argument('--tree-hash')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    host(platform.system(), platform.machine(), platform.freedesktop_os_release(), sys.version_info)
    if args.payload:
        audit(args.payload)
    if args.target != 'check':
        if not args.out:
            parser.error('build requires --out')
        if args.target == 'appimage':
            build_app(args, args.out.absolute())
        else:
            build_engine(args.target, args.out.absolute())
    print('OK Ubuntu 24.04 x86_64', platform.python_version(), args.target)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'Ubuntu gate failed: {error}')
