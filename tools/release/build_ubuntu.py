"""Build the portable browser UI and both native CUDA components on Ubuntu."""
import argparse
import hashlib
import io
import os
import tarfile
import tempfile
from pathlib import Path

import manual_windows_gate as gate


def application_files(control: Path):
    host = gate.ROOT / 'app/host'
    node = gate.ROOT / 'app/desktop/src-tauri/resources/node'
    yield 'LICENSE', gate.ROOT / 'LICENSE'
    for name in ('node', 'LICENSE'):
        yield 'node/' + name, node / name
    for name in ('package.json', 'hakua-chatbot.enabled'):
        yield 'host/' + name, host / name
    for package in ('react', 'react-dom', 'scheduler', 'katex', 'prismjs', 'pdfjs-dist', 'html-to-image'):
        yield f'notices/{package}/LICENSE', host / 'node_modules' / package / 'LICENSE'
    for prefix, folder in [('host/dist', host / 'dist'), ('host/server', host / 'server'), ('control', control)]:
        for path in sorted(folder.rglob('*')):
            relative = path.relative_to(folder)
            if path.is_dir() or '__pycache__' in relative.parts or path.suffix == '.pyc':
                continue
            # Ubuntu provides terminfo. CPython's copy has case-colliding aliases.
            if prefix == 'control' and relative.parts[:3] == ('python', 'share', 'terminfo'):
                continue
            if not path.is_file() or not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f'unexpected file in {prefix}: {path}')
            yield prefix + '/' + relative.as_posix(), path


def build(control: Path, archives: list[Path], output: Path, commit: str):
    version = (gate.ROOT / 'VERSION').read_text().strip()
    name = gate.additional_names('v' + version)[-1]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    engines = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / name
        with tarfile.open(path, 'w:gz', compresslevel=3, dereference=True) as bundle:
            launcher = gate.ubuntu_launcher()
            start = tarfile.TarInfo('start-strata.sh')
            start.mode = 0o755
            start.size = len(launcher)
            bundle.addfile(start, io.BytesIO(launcher))
            for member, source in application_files(control):
                if member != gate.VECTOR:
                    gate.check_name(member)
                bundle.add(source, arcname=member, recursive=False)
            for archive, geometry, folder in zip(archives, gate.GEOMETRIES, gate.component_dirs(version, 'linux'), strict=True):
                source_commit, inventory = gate.verify_ubuntu(archive, version, geometry)
                if source_commit != commit:
                    raise ValueError(f'{geometry} source mismatch')
                engines.update({folder + '/' + key: value for key, value in inventory.items()})
                with tarfile.open(archive, 'r|gz') as engine:
                    for entry in engine:
                        with engine.extractfile(entry) as stream:
                            target = tarfile.TarInfo(folder + '/' + entry.name)
                            target.mode = 0o755 if entry.name == 'strata' else 0o644
                            target.size = entry.size
                            bundle.addfile(target, stream)
        if path.stat().st_size >= 2**31:
            raise ValueError('Ubuntu package exceeds the GitHub release asset limit')
        gate.verify_ubuntu_app(path, version, commit, engines)
        receipt = gate.checksum_rows({name: gate.digest_path(path)})
        (path.parent / gate.SUMS).write_bytes(receipt)
        gate.verify(path.parent, hashlib.sha256(receipt).hexdigest(), (name,))
        path.parent.rename(output)
        print(receipt.decode('ascii'), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit', default=os.environ.get('GITHUB_SHA'), required='GITHUB_SHA' not in os.environ)
    parser.add_argument('engines', type=Path, nargs=2, metavar='ARCHIVE', help='Flash Next then Q4 Lite')
    args = parser.parse_args()
    build(args.control, args.engines, args.out, args.commit)
