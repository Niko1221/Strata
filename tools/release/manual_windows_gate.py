"""Offline integrity only. Never qualifies an updater feed or a signed release."""
import argparse
import hashlib
import json
import re
import os
import stat
import tempfile
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import BinaryIO

PAYLOADS = ('Strata-0.12.7-windows-x64-setup.exe', 'Strata-0.12.7-windows-x64-portable.zip')
SUMS = 'SHA256SUMS'


def payload_names(tag: str) -> tuple[str, str]:
    if not isinstance(tag, str) or not re.fullmatch(r'v(?:0|[1-9][0-9]*)(?:[.](?:0|[1-9][0-9]*)){2}', tag):
        raise ValueError('expected an exact vX.Y.Z release tag')
    prefix = f'Strata-{tag[1:]}-windows-x64-'
    return prefix + 'setup.exe', prefix + 'portable.zip'


def contract(manifest: dict, tag: str, *, candidate: bool = False) -> tuple[str, str]:
    names = payload_names(tag)
    if (manifest.get('tag') != tag or manifest.get('product_version') != tag[1:]
            or manifest.get('distribution') != 'unsigned-manual'
            or manifest.get('installer_names') != [names[0]]
            or not isinstance(manifest.get('assets'), list)
            or not all(isinstance(name, str) for name in manifest['assets'])
            or sorted(manifest['assets']) != sorted((*names, SUMS))):
        raise ValueError('wrong manual Windows tag, version or assets')
    qualified = manifest.get('windows_qualified')
    if not isinstance(qualified, bool) or (not candidate and qualified is not True):
        raise ValueError('Windows release not qualified')
    return names


def validate_receipt(data: bytes, names: tuple[str, str]) -> str:
    lines = data.splitlines(keepends=True)
    if len(lines) != 2 or not all(
        any(re.fullmatch(rb'[0-9a-f]{64}  ' + re.escape(name.encode('ascii')) + b'\n', line) for line in lines)
        for name in names
    ):
        raise ValueError('expected one strict checksum row for each Windows payload')
    return hashlib.sha256(data).hexdigest()


def load_manifest(path: Path) -> dict:
    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError('duplicate release manifest key')
        return dict(items)

    data = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError('release manifest must be an object')
    return data


def verify_set(names: Iterable[str], opener: Callable[[str], BinaryIO], pin: str, payloads: tuple[str,str] = PAYLOADS) -> None:
    expected = {*payloads, SUMS}
    if sorted(names) != sorted(expected):
        raise ValueError(f'expected only {sorted(expected)}')
    with opener(SUMS) as stream:
        receipt = stream.read(1025)
    if len(receipt) > 1024 or hashlib.sha256(receipt).hexdigest() != pin:
        raise ValueError('SHA256SUMS does not match independent pin')
    rows = []
    for name in payloads:
        with opener(name) as stream:
            first = stream.read(1)
            if not first:
                raise ValueError(f'empty: {name}')
            digest = hashlib.sha256(first)
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        rows.append(f'{digest.hexdigest()}  {name}\n'.encode('ascii'))
    if receipt not in (b''.join(rows), b''.join(reversed(rows))):
        raise ValueError('invalid SHA256SUMS rows or payload mismatch')


def inspect_path(path: Path, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f'reparse point: {path}')
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f'not a plain directory: {path}')
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f'not a single-link regular file: {path}')
    return info


def verify(stage: Path, pin: str, payloads: tuple[str,str] = PAYLOADS) -> None:
    if '..' in stage.parts:
        raise ValueError('parent traversal refused')
    stage = stage.absolute()
    for parent in (*reversed(stage.parents), stage):
        inspect_path(parent, directory=True)

    def checked_open(name: str) -> BinaryIO:
        path = stage / name
        before = inspect_path(path)
        handle = path.open('rb')
        try:
            current = os.fstat(handle.fileno())
            if not os.path.samestat(before, current) or current.st_nlink != 1:
                raise ValueError(f'file replaced: {name}')
            return handle
        except BaseException:
            handle.close()
            raise

    verify_set(os.listdir(stage), checked_open, pin, payloads)
    if set(os.listdir(stage)) != {*payloads, SUMS}:
        raise ValueError('stage changed')


ROOT = Path(__file__).absolute().parents[2]
SHELL = 'strata-desktop.exe'
# verifyControlData in app/host/scripts/release-integrity.mjs pins this non-model projection.
VECTOR = 'control/data/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf'
VECTOR_SHA256 = 'ef0724c5b79297e481017be85769832bc26eb220c984ecba2b0e1b0c8426312b'
# Same reviewed manual payload as app/desktop/scripts/verify-release.mjs.
RESOURCES = {
    '../../host/dist': 'host/dist', '../../host/server': 'host/server',
    '../../host/package.json': 'host/package.json', '../../host/hakua-chatbot.enabled': 'host/hakua-chatbot.enabled',
    'resources/node': 'node', 'resources/control': 'control', 'resources/harness': 'harness',
    'resources/notices': 'notices',
}


def plain_dir(path: Path) -> None:
    if '..' in path.parts or not path.is_absolute():
        raise ValueError('an absolute directory without traversal is required')
    for parent in (*reversed(path.parents), path):
        inspect_path(parent, directory=True)


def check_name(name: str, *, directory: bool = False) -> None:
    # The harness SDK ships a directory of credential *implementation* modules.
    sdk = r'harness/node_modules/@anthropic-ai/sdk/(?:src/)?lib/credentials'
    sdk_code = re.fullmatch(sdk + ('' if directory else r'/[a-z-]+(?:\.d)?\.(?:js|ts|mjs|mts)'), name)
    for part in name.casefold().split('/'):
        if (not part or part.endswith((' ', '.')) or re.search(r'[\\:*?"<>|\x00-\x1f]', part)
                or re.fullmatch(r'(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', part)
                or part.startswith('.env') or part in {
                    '.git', '.ssh', '.aws', '.cache', '__pycache__', '.npmrc', '.pypirc', '.netrc',
                    'id_rsa', 'id_ed25519', 'engine-bundle', 'local-backends', 'credentials.json',
                    'secrets.json', 'token.json', 'tokens.json', 'auth.json', 'private.key', 'cookies.txt',
                    'pytorch_model.bin', 'model.bin', 'weights.bin',
                } or (part == 'credentials' and not sdk_code)
                or part.endswith(('.gguf', '.ggml', '.safetensors', '.ckpt', '.pt', '.pth.tar', '.onnx',
                                  '.p12', '.pfx', '.key', '.kdbx', '.db', '.sqlite', '.sqlite3', '.log', '.dmp', '.bak'))
                or (part.endswith('.pem') and part != 'cacert.pem')):
            raise ValueError(f'unsafe or private payload path: {name}')


def inventory(root: Path, prefix: str = '') -> dict[str, Path]:
    plain_dir(root)
    result = {}
    seen = set()

    def visit(folder):
        for child in folder.iterdir():
            name = child.relative_to(root).as_posix()
            destination = prefix + name
            directory = stat.S_ISDIR(child.lstat().st_mode)
            if directory or destination != VECTOR:
                check_name(destination, directory=directory)
            if name.casefold() in seen:
                raise ValueError('Windows name collision')
            seen.add(name.casefold())
            inspect_path(child, directory=directory)
            if directory:
                visit(child)
            else:
                result[name] = child

    visit(root)
    return result


def source_inventory(tauri: Path, release: Path) -> dict[str, Path]:
    plain_dir(tauri)
    plain_dir(release)
    config = tauri / 'tauri.conf.json'
    inspect_path(config)
    data = load_manifest(config)
    bundle = data.get('bundle')
    if (data.get('productName') != 'Strata' or not isinstance(bundle, dict)
            or bundle.get('resources') != RESOURCES or bundle.get('externalBin')
            or bundle.get('createUpdaterArtifacts') is not False):
        raise ValueError('unexpected Windows resource mappings, sidecars or updater outputs')
    result = {SHELL: release / SHELL}
    for origin, target in RESOURCES.items():
        # Only the four reviewed host paths contain .. in the Tauri mapping.
        source = Path(os.path.abspath(tauri / origin))
        if target in ('host/package.json', 'host/hakua-chatbot.enabled'):
            plain_dir(source.parent)
            inspect_path(source)
            result[target] = source
        else:
            for name, path in inventory(source, target + '/').items():
                result[f'{target}/{name}'] = path
    required = {'host/server/index.mjs', 'host/dist/index.html', 'control/VERSION', 'control/strata.py',
                'control/python/python.exe', 'node/node.exe', 'harness/BUNDLE.json', 'notices/NOTICES.json'}
    if not required.issubset(result):
        raise ValueError(f'missing application resources: {sorted(required - result.keys())}')
    return result


def open_input(path: Path, *, cargo_shell: bool = False) -> BinaryIO:
    # Cargo may produce one hard link to its own executable in target/release/deps.
    former = path.lstat()
    if cargo_shell and former.st_nlink == 2 and stat.S_ISREG(former.st_mode):
        deps = path.parent / 'deps'
        inspect_path(deps, directory=True)
        if (getattr(former, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not any(re.fullmatch(r'strata_desktop-[0-9a-f]+\.exe', f.name)
                           and os.path.samestat(former, f.lstat()) for f in deps.iterdir())):
            raise ValueError('unrecognized Cargo shell link')
    else:
        former = inspect_path(path)
    stream = path.open('rb')
    now = os.fstat(stream.fileno())
    if not os.path.samestat(former, now) or former.st_nlink != now.st_nlink:
        stream.close()
        raise ValueError(f'input changed: {path}')
    return stream


def stream_copy(source: BinaryIO, output: BinaryIO, installed: BinaryIO | None = None) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b''):
        if installed is not None and installed.read(len(block)) != block:
            raise ValueError('installed bytes differ from build input')
        digest.update(block)
        output.write(block)
    if installed is not None and installed.read(1):
        raise ValueError('installed file has trailing data')
    return digest.hexdigest()


def build_stage(stage: Path, manifest_path: Path, installed: Path) -> str:
    """Assemble only an unqualified candidate. The independently frozen receipt is never created here."""
    root = ROOT
    if manifest_path.absolute() != root / 'docs/data/release.json':
        raise ValueError('use the release manifest from this checkout')
    plain_dir(manifest_path.absolute().parent)
    inspect_path(manifest_path)
    manifest = load_manifest(manifest_path)
    names = contract(manifest, manifest.get('tag'), candidate=True)
    if manifest['windows_qualified'] is not False:
        raise ValueError('only an unqualified candidate may be staged')
    if not stage.is_absolute() or '..' in stage.parts or os.path.lexists(stage):
        raise ValueError('provide a fresh absolute stage outside the checkout')
    plain_dir(stage.parent)
    plain_dir(installed)
    for a, b in ((stage, root), (installed, root), (stage, installed)):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError('checkout, stage and installation must be separate')
    version = manifest['product_version']
    tauri = root / 'app/desktop/src-tauri'
    release = tauri / 'target/release'
    nsis = release / 'bundle/nsis'
    plain_dir(nsis)
    setup = nsis / f'Strata_{version}_x64-setup.exe'
    if [f.name for f in nsis.iterdir() if f.suffix.lower() == '.exe'] != [setup.name]:
        raise ValueError('expected exactly one matching NSIS installer')
    sources = source_inventory(tauri, release)
    for path in (root / 'VERSION', sources['control/VERSION']):
        inspect_path(path)
        if path.read_text(encoding='utf-8').strip() != version:
            raise ValueError('incorrect application or Control version')
    if load_manifest(sources['host/package.json']).get('version') != version:
        raise ValueError('incorrect Host version')
    actual = inventory(installed)
    if set(actual) != {*sources, 'uninstall.exe'}:
        raise ValueError(f'installation inventory mismatch: {sorted(set(actual) ^ {*sources, "uninstall.exe"})[:5]}')
    with open_input(actual['uninstall.exe']) as uninstaller:
        if uninstaller.read(2) != b'MZ':
            raise ValueError('invalid NSIS uninstaller')
    with tempfile.TemporaryDirectory(prefix='manual-', dir=stage.parent) as scratch:
        out = Path(scratch) / 'payloads'
        out.mkdir()
        with open_input(setup) as src, (out / names[0]).open('xb') as dst:
            if src.read(2) != b'MZ':
                raise ValueError('invalid NSIS installer')
            src.seek(0)
            setup_digest = stream_copy(src, dst)
        archive = out / names[1]
        hashes = {}
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for name in sorted(sources):
                with open_input(sources[name], cargo_shell=name == SHELL) as src, open_input(actual[name]) as mirror:
                    if name == SHELL:
                        if src.read(2) != b'MZ':
                            raise ValueError('invalid shell executable')
                        src.seek(0)
                    with z.open(name, 'w') as member:
                        hashes[name] = stream_copy(src, member, mirror)
                        if name == VECTOR and hashes[name] != VECTOR_SHA256:
                            raise ValueError('unapproved Control projection digest')
        with zipfile.ZipFile(archive) as z:
            if z.namelist() != sorted(hashes):
                raise ValueError('ZIP inventory mismatch')
            for name in hashes:
                with z.open(name) as member:
                    if hashlib.file_digest(member, 'sha256').hexdigest() != hashes[name]:
                        raise ValueError(f'ZIP content mismatch: {name}')
        with archive.open('rb') as stream:
            archive_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        receipt = f'{setup_digest}  {names[0]}\n{archive_digest}  {names[1]}\n'.encode('ascii')
        (out / SUMS).write_bytes(receipt)
        pin = validate_receipt(receipt, names)
        verify(out, pin, names)
        if os.path.lexists(stage):
            raise ValueError('stage is no longer fresh')
        out.rename(stage)
    return pin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, nargs='?')
    parser.add_argument('--sums-sha256', help='independently frozen lowercase SHA-256')
    parser.add_argument('--manifest', type=Path, help='Windows release.json at the exact release commit')
    parser.add_argument('--tag', help='expected tag for the release manifest')
    parser.add_argument('--candidate', action='store_true', help='check the candidate declaration without qualifying a release')
    parser.add_argument('--build-stage', type=Path, help='assemble a fresh unsigned candidate outside this checkout')
    parser.add_argument('--installed', type=Path, help='isolated current NSIS installation for byte comparison')
    args = parser.parse_args()
    if args.build_stage:
        if not args.installed or not args.manifest or args.stage or args.tag or args.candidate or args.sums_sha256:
            parser.error('--build-stage requires only --installed and --manifest')
    elif args.installed:
        parser.error('--installed requires --build-stage')
    if args.candidate and (not args.manifest or args.stage or args.sums_sha256):
        parser.error('candidate mode checks only the manifest')
    if args.tag and not args.manifest:
        parser.error('--tag requires --manifest')
    try:
        if args.build_stage:
            digest = build_stage(args.build_stage, args.manifest, args.installed)
            print(f'Unsigned candidate staged. SHA256SUMS digest {digest}. No release qualification or publication.')
            return
        names = PAYLOADS
        pin = args.sums_sha256
        if args.manifest:
            manifest = load_manifest(args.manifest)
            tag = args.tag if args.tag is not None else manifest.get('tag')
            names = contract(manifest, tag, candidate=args.candidate)
            if args.candidate:
                print(f'Candidate declaration matches {tag}. Publication remains disabled in this mode.')
                return
            if not args.tag:
                parser.error('provide --tag to check the qualified release')
            frozen = args.manifest.with_name(f'hakua-{tag}.SHA256SUMS')
            digest = validate_receipt(frozen.read_bytes(), names)
            if pin is not None and pin != digest:
                raise ValueError('checksum pin disagrees with frozen file')
            pin = digest
        elif not args.stage or not pin:
            parser.error('legacy verification requires a stage and independent --sums-sha256')
        if args.stage:
            verify(args.stage, pin, names)
            print('Verified unsigned Windows payloads. Updater approval is separate.')
        else:
            print(f'Verified qualified manifest and frozen checksums for {tag}. Payloads still need verification.')
    except (OSError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f'FAIL: {exc}\n')


if __name__ == '__main__':
    main()
