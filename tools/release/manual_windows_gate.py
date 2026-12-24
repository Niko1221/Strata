"""Offline integrity only. Never qualifies an updater feed or a signed release."""
import argparse
import hashlib
import json
import re
import os
import stat
import tempfile
import tarfile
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


def additional_names(tag: str) -> tuple[str, str, str, str]:
    payload_names(tag)  # validate before deriving any filenames
    linux = f'Strata-{tag[1:]}-ubuntu-x86_64-cuda135-'
    return (f'Strata-All-in-One-{tag}-windows-x64-cuda135.zip',
            linux + 'flash-next.tar.gz', linux + 'q4-lite.tar.gz',
            f'Strata-All-in-One-{tag}-ubuntu-x86_64-cuda135.tar.gz')


def contract(manifest: dict, tag: str, *, candidate: bool = False) -> tuple[str, ...]:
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
    if 'additional_assets' in manifest or 'additional_assets_qualified' in manifest:
        extra = additional_names(tag)
        approved = manifest.get('additional_assets_qualified')
        if manifest.get('additional_assets') != list(extra) or type(approved) is not bool:
            raise ValueError('expected both All-in-One packages and both Ubuntu engines with a separate approval')
        if any(manifest.get(key) != tag[1:] for key in ('engine_version', 'engine_source_version', 'control_version', 'terminal_version')):
            raise ValueError('additional assets require matching engine, Control and Terminal versions')
        if not candidate and approved is not True:
            raise ValueError('additional assets not qualified')
        return (*names, *extra)
    return names


def validate_receipt(data: bytes, names: tuple[str, ...]) -> str:
    lines = data.splitlines(keepends=True)
    if len(data) > 1024 or len(lines) != len(names) or not all(
        any(re.fullmatch(rb'[0-9a-f]{64}  ' + re.escape(name.encode('ascii')) + b'\n', line) for line in lines)
        for name in names
    ):
        raise ValueError('expected one strict checksum row for each release payload')
    return hashlib.sha256(data).hexdigest()


def load_manifest(path: Path) -> dict:
    return parse_json(path.read_text(encoding='utf-8'))


def parse_json(text: str | bytes) -> dict:
    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError('duplicate release manifest key')
        return dict(items)

    data = json.loads(text, object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError('release manifest must be an object')
    return data


def verify_set(names: Iterable[str], opener: Callable[[str], BinaryIO], pin: str, payloads: tuple[str, ...] = PAYLOADS) -> None:
    expected = {*payloads, SUMS}
    if sorted(names) != sorted(expected):
        raise ValueError(f'expected only {sorted(expected)}')
    with opener(SUMS) as stream:
        receipt = stream.read(1025)
    if len(receipt) > 1024 or hashlib.sha256(receipt).hexdigest() != pin:
        raise ValueError('SHA256SUMS does not match independent pin')
    validate_receipt(receipt, payloads)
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
    if sorted(receipt.splitlines(keepends=True)) != sorted(rows):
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


def verify(stage: Path, pin: str, payloads: tuple[str, ...] = PAYLOADS) -> None:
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
    if len(payloads) == 6:
        verify_additional(stage, payloads)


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
    # The app candidate always has its own two-payload receipt, even for a combined release.
    names = contract(manifest, manifest.get('tag'), candidate=True)[:2]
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



CUDA_DLLS = ('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll')
GEOMETRIES = ('flash_next', 'q4_lite')
COMPONENT_JSON = 'engine-component.json'
Q4_FEATURES = {'strata_on_main', 'strata_q4s_tier', 'strata_spec_long_ctx'}
FAMILIES = {'qwen4exp', 'qwen35moe', 'hy_v4_flash', 'qwen35', 'nemochonk', 'muse-glimmer',
            'deepseek41', 'ncx', 'ling32', 'hy4', 'inkling2', 'ergo', 'universal', 'glm54'}
MAX_META = 12 * 1024 * 1024


def component_dirs(version: str, platform: str = 'windows') -> tuple[str, str]:
    folder = f'{version}-{platform}-x86_64-cuda-cuda13'
    return f'components/engine/{folder}', f'components/shapes/q4_lite/engine/{folder}'


def launch_files(version: str, portable_hash: str, pins: tuple[str, str]) -> dict[str, bytes]:
    """A fresh per-user portable copy. Never modify an existing Strata installation."""
    app = 'Strata-' + version + '-windows-x64-portable.zip'
    identity = hashlib.sha256((portable_hash + ''.join(pins)).encode('ascii')).hexdigest()[:16]
    destination = version + '-' + identity
    roots = dict(zip(component_dirs(version), pins, strict=True))
    prepare = '''# Run with the bundled isolated Python, after the application archive is verified.
import hashlib
import json
from pathlib import Path
import shutil
import sys

source = Path(__file__).resolve().parent
app = Path(sys.executable).resolve().parents[2]
if not (app / 'strata-desktop.exe').is_file() or (app / 'components').exists():
    raise SystemExit('Expected a fresh Strata portable installation')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

for folder, pin in @@ROOTS@@.items():
    target = app / folder
    target.mkdir(parents=True)
    manifest = target / 'engine-component.json'
    shutil.copyfile(source / folder / manifest.name, manifest)
    if digest(manifest) != pin:
        raise SystemExit('Unexpected engine manifest')
    for entry in json.loads(manifest.read_bytes())['files']:
        name = entry['path']
        path = target / name
        if not path.resolve().is_relative_to(target):
            raise SystemExit('Unexpected component path')
        origin = source / ('cuda' if name in @@DLLS@@ else folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, path)
        if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise SystemExit('Engine component verification failed: ' + name)
(app / 'AIO-READY').write_text('@@ID@@', encoding='ascii')
'''.replace('@@ROOTS@@', repr(roots)).replace('@@DLLS@@', repr(CUDA_DLLS)).replace('@@ID@@', destination).encode('ascii')
    script = r'''@echo off
setlocal DisableDelayedExpansion
if not defined LOCALAPPDATA goto failed
set "AIO_SRC=%~dp0"
set "AIO_APP=%LOCALAPPDATA%\Strata\AIO\@@ID@@"
if exist "%AIO_APP%\AIO-READY" goto launch
if exist "%AIO_APP%" goto failed
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if ((Get-FileHash -LiteralPath (Join-Path $env:AIO_SRC '@@ZIP@@') -Algorithm SHA256).Hash -ne '@@HASH@@' -or (Get-FileHash -LiteralPath (Join-Path $env:AIO_SRC 'prepare.py') -Algorithm SHA256).Hash -ne '@@HELPER@@') { throw 'Strata input verification failed' }"
if errorlevel 1 goto failed
set "AIO_TMP=%AIO_APP%.partial-%RANDOM%-%RANDOM%"
mkdir "%AIO_TMP%" || goto failed
"%SystemRoot%\System32\tar.exe" -xf "%AIO_SRC%@@ZIP@@" -C "%AIO_TMP%" || goto failed
"%AIO_TMP%\control\python\python.exe" -I -B "%AIO_SRC%prepare.py" || goto failed
ren "%AIO_TMP%" "@@ID@@" || goto failed
:launch
if not exist "%AIO_APP%\strata-desktop.exe" goto failed
set "STRATA_NATIVE_ONLY=1"
set "STRATA_NO_ACQUIRE=1"
start "" /D "%AIO_APP%" "%AIO_APP%\strata-desktop.exe"
exit /b %errorlevel%
:failed
echo Strata could not start. Check the SHA256SUMS file, free space and the extracted files.
pause
exit /b 1
'''.replace('@@ID@@', destination).replace('@@ZIP@@', app).replace('@@HASH@@', portable_hash).replace(
        '@@HELPER@@', hashlib.sha256(prepare).hexdigest()).replace('\n', '\r\n').encode('ascii')
    guide = f"""# Strata Hakua {version} for Windows x64

Verify the downloaded ZIP against the release SHA256SUMS. Extract all files to a short local path.
Close Strata and double-click Start-Strata.cmd. Windows 10 or 11 with tar.exe and Windows PowerShell is required.
The first start verifies the portable ZIP and copies both CUDA 13.5 components to
%LOCALAPPDATA%\\Strata\\AIO\\{destination}. Later starts reuse that copy.
The regular installer is also included. It installs the app by itself.
The files are unsigned. NVIDIA drivers and model weights are not included.

## 日本語

公開された SHA256SUMS と ZIP のハッシュを照合し、短いパスにすべて展開します。
起動中の Strata を閉じて Start-Strata.cmd をダブルクリックしてください。
初回起動時にポータブル版と CUDA 13.5 の両形状を検証してユーザー用フォルダーに配置します。
同梱の通常インストーラーはアプリ本体用です。配布物は未署名です。ドライバーとモデルは含まれません。
"""
    return {'Start-Strata.cmd': script, 'prepare.py': prepare, 'INSTALL.md': guide.encode('utf-8')}


def digest_path(path: Path) -> str:
    with open_input(path) as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def checksum_rows(hashes: dict[str, str]) -> bytes:
    return ''.join(f'{hashes[name]}  {name}\n' for name in sorted(hashes)).encode('utf-8')


def file_hashes(files: dict[str, Path]) -> dict[str, tuple[int, str]]:
    return {name: (inspect_path(path).st_size, digest_path(path)) for name, path in files.items()}


def verify_component(version: str, geometry: str, members: dict[str, tuple[int, str]],
                     manifest_bytes: bytes, record_bytes: bytes, *, windows: bool) -> str:
    m = parse_json(manifest_bytes)
    r = parse_json(record_bytes)
    q4 = geometry == 'q4_lite'
    exe = 'strata.exe' if windows else 'strata'
    platform = 'windows-x86_64' if windows else 'linux-x86_64'
    proof = 'native-build.json' if windows else 'BUILD.json'
    features = m.get('features', [])
    if (m.get('id') != ('strata-q4-lite' if q4 else 'strata-engine')
            or m.get('shape') != (geometry if q4 else None) or m.get('entrypoint') != exe
            or m.get('version') != version or m.get('platform') != platform
            or m.get('backend') != 'cuda' or m.get('variant') != 'cuda13'
            or sorted(m.get('archs', [])) != ['sm_120', 'sm_86']
            or not isinstance(features, list) or (set(features) & Q4_FEATURES) != (Q4_FEATURES if q4 else set())):
        raise ValueError('wrong CUDA component identity or shape')
    allowed = {exe, proof, *CUDA_DLLS} if windows else {
        exe, proof, 'libcudart.so.13', 'libcublas.so.13', 'libcublasLt.so.13', 'SYSTEM-LIBS.txt'}
    if not allowed.issubset(members):
        raise ValueError('missing component files or CUDA runtime')
    files = m.get('files')
    if not isinstance(files, list):
        raise ValueError('missing component inventory')
    expected = {}
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            raise ValueError('invalid component file')
        name = entry['path']
        check_name(name)
        if (name not in allowed and not re.fullmatch(r'(?:licenses|notices)/[\w.-]+\.(?:txt|md|json)', name)
                and not (windows and re.fullmatch(r'(?:msvcp140(?:_atomic_wait)?|vcruntime140(?:_1)?)\.dll', name, re.I))
                and not (not windows and re.fullmatch(r'lib(?:atomic|gomp)\.so\.1', name))):
            raise ValueError(f'unapproved component file: {name}')
        if name in expected or type(entry.get('bytes')) is not int or entry['bytes'] <= 0:
            raise ValueError('duplicate or empty component file')
        expected[name] = (entry['bytes'], entry.get('sha256'))
    if members != expected:
        raise ValueError('component content differs from its manifest')
    commit = m.get('build_id')
    recipe = r.get('recipe') if windows else r
    if not isinstance(recipe, dict) or not isinstance(recipe.get('flags'), dict):
        raise ValueError('missing native build recipe')
    families = recipe.get('families')
    if (not isinstance(commit, str) or not re.fullmatch('[0-9a-f]{40}', commit)
            or r.get('sourceCommit') != commit or r.get('version') != version or r.get('sha256') != members[exe][1]
            or recipe['flags'].get('STRATA_GEOMETRY') != geometry
            or not isinstance(families, list) or sorted(families) != sorted(FAMILIES | ({geometry} if q4 else set()))):
        raise ValueError('stale native build or mismatched family list')
    if windows:
        link = r.get('linkProvenance')
        if (r.get('entrypoint') != exe or recipe.get('cudaToolkit') != '13.5'
                or recipe.get('cudaArchs') != '86;120' or recipe.get('nativeOnly') is not True
                or recipe.get('autoAcquire') is not False or recipe.get('externalDependencies') is not False
                or not isinstance(link, dict) or link.get('complete') is not True
                or any(link.get(k) is not False for k in ('ggml', 'llamaCpp', 'mmq'))
                or not isinstance(link.get('inputs'), list) or not link['inputs']):
            raise ValueError('missing native-only provenance')
    elif (r.get('geometry') != geometry or r.get('archs') != '86-real;120-real'
          or not re.search(r'release 13\.5,', r.get('nvcc', ''))):
        raise ValueError('incorrect Ubuntu CUDA build')
    return commit


def zip_members(archive: zipfile.ZipFile, *, portable: bool = False) -> dict[str, zipfile.ZipInfo]:
    items = {}
    for entry in archive.infolist():
        name = entry.filename
        if (entry.is_dir() or entry.flag_bits & 1 or entry.external_attr & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                or entry.orig_filename != name or name.casefold() in items):
            raise ValueError(f'unsafe or duplicate ZIP member: {name}')
        if not portable or name != VECTOR:
            check_name(name)
        items[name.casefold()] = entry
    return {item.filename: item for item in items.values()}


def verify_portable(archive_path: Path, version: str) -> None:
    with open_input(archive_path) as src, zipfile.ZipFile(src) as archive:
        files = zip_members(archive, portable=True)
        required = {SHELL, 'control/python/python.exe', 'node/node.exe', 'host/package.json',
                    'host/dist/index.html', 'host/server/index.mjs', 'control/VERSION'}
        if not required.issubset(files) or any(name.casefold().startswith('components/') for name in files):
            raise ValueError('portable app is incomplete or contains embedded components')
        if (archive.read('control/VERSION').decode('utf-8').strip() != version
                or parse_json(archive.read('host/package.json')).get('version') != version):
            raise ValueError('portable application version differs')
        for name in (SHELL, 'control/python/python.exe', 'node/node.exe'):
            with archive.open(name) as member:
                if member.read(2) != b'MZ':
                    raise ValueError('invalid portable executable')
        if VECTOR in files and hashlib.sha256(archive.read(VECTOR)).hexdigest() != VECTOR_SHA256:
            raise ValueError('unapproved portable projection')
        if archive.testzip() is not None:
            raise ValueError('corrupt portable ZIP')


def verify_all_in_one(path: Path, version: str, app_hashes: dict[str, str],
                      expected_pins: tuple[str, str] | None = None) -> str:
    with open_input(path) as src, zipfile.ZipFile(src) as archive:
        entries = zip_members(archive)
        def metadata(name: str) -> bytes:
            if name not in entries or entries[name].file_size > MAX_META:
                raise ValueError(f'missing or oversize bundle metadata: {name}')
            return archive.read(name)

        hashes = {}
        for name, entry in entries.items():
            if name == SUMS:
                continue
            with archive.open(entry) as stream:
                hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        if metadata(SUMS) != checksum_rows(hashes):
            raise ValueError('wrong internal All-in-One checksums')
        if any(hashes.get(k) != v for k, v in app_hashes.items()):
            raise ValueError('All-in-One does not contain the approved Windows app')
        paths = component_dirs(version)
        pins = tuple(hashes.get(f'{p}/{COMPONENT_JSON}') for p in paths)
        if None in pins or (expected_pins and pins != expected_pins):
            raise ValueError('wrong Windows component manifest pins')
        startup = launch_files(version, app_hashes[payload_names('v' + version)[1]], pins)
        if any(metadata(name) != data for name, data in startup.items()):
            raise ValueError('unapproved All-in-One startup files')
        shared = {f'cuda/{dll}' for dll in CUDA_DLLS}
        roots = set(app_hashes) | set(startup) | shared
        if not roots.issubset(hashes) or any(n not in roots and not n.startswith(tuple(p + '/' for p in paths)) for n in hashes):
            raise ValueError('unexpected All-in-One inventory')
        commits = set()
        for geometry, directory in zip(GEOMETRIES, paths, strict=True):
            prefix = directory + '/'
            members = {name[len(prefix):]: (entries[name].file_size, hashes[name])
                       for name in hashes if name.startswith(prefix) and name != prefix + COMPONENT_JSON}
            if any(n in members for n in CUDA_DLLS):
                raise ValueError('expected exactly one shared CUDA DLL set')
            members.update({dll: (entries['cuda/' + dll].file_size, hashes['cuda/' + dll]) for dll in CUDA_DLLS})
            commits.add(verify_component(version, geometry, members, metadata(prefix + COMPONENT_JSON),
                                         metadata(prefix + 'native-build.json'), windows=True))
        if len(commits) != 1:
            raise ValueError('Windows engine source mismatch')
        return commits.pop()


def verify_ubuntu(path: Path, version: str, geometry: str) -> tuple[str, dict]:
    members, metadata, names = {}, {}, set()
    with open_input(path) as source, tarfile.open(fileobj=source, mode='r|gz') as archive:
        for item in archive:
            name = item.name
            check_name(name)
            if not item.isfile() or name.casefold() in names:
                raise ValueError('unsafe or duplicate Ubuntu archive member')
            names.add(name.casefold())
            with archive.extractfile(item) as stream:
                if name in (COMPONENT_JSON, 'BUILD.json'):
                    if item.size > MAX_META:
                        raise ValueError('oversize component metadata')
                    metadata[name] = stream.read()
                    data = hashlib.sha256(metadata[name])
                else:
                    head = stream.read(4)
                    if name == 'strata' and (not item.mode & 0o111 or head != b'\x7fELF'):
                        raise ValueError('Ubuntu entry point is not executable ELF')
                    data = hashlib.sha256(head)
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        data.update(chunk)
                if name != COMPONENT_JSON:
                    members[name] = (item.size, data.hexdigest())
    if set(metadata) != {COMPONENT_JSON, 'BUILD.json'}:
        raise ValueError('missing Ubuntu manifest or build record')
    commit = verify_component(version, geometry, members, metadata[COMPONENT_JSON], metadata['BUILD.json'], windows=False)
    manifest = metadata[COMPONENT_JSON]
    members[COMPONENT_JSON] = (len(manifest), hashlib.sha256(manifest).hexdigest())
    return commit, members


def ubuntu_launcher() -> bytes:
    return Path(__file__).with_name('start-strata.sh').read_text(encoding='utf-8').encode('utf-8')


def verify_ubuntu_app(path: Path, version: str, commit: str, engines: dict) -> None:
    """Compare both expanded engines byte-for-byte with the two reviewed standalone archives."""
    metadata = {'start-strata.sh', 'host/package.json', 'control/VERSION', 'control/COMMIT', 'control/BUNDLE.json'}
    programs = {'node/node', 'start-strata.sh', 'control/python/bin/python3', 'control/python/bin/python3.12'}
    programs.update(folder + '/strata' for folder in component_dirs(version, 'linux'))
    required = metadata | programs | {'host/dist/index.html', 'host/server/index.mjs', 'control/strata.py',
                                       'node/LICENSE', 'LICENSE'}
    found, seen, data, components = set(), set(), {}, {}
    with open_input(path) as source, tarfile.open(fileobj=source, mode='r|gz') as archive:
        for entry in archive:
            name = entry.name
            if name != VECTOR:
                check_name(name)
            if not entry.isfile() or name.casefold() in seen or entry.mode & 0o7000:
                raise ValueError('unsafe or duplicate Ubuntu app member')
            found.add(name)
            seen.add(name.casefold())
            if name in programs and not entry.mode & 0o100:
                raise ValueError(f'non-executable Ubuntu program: {name}')
            with archive.extractfile(entry) as stream:
                if name.startswith('components/'):
                    components[name] = (entry.size, hashlib.file_digest(stream, 'sha256').hexdigest())
                elif name == VECTOR:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != VECTOR_SHA256:
                        raise ValueError('unapproved Ubuntu projection')
                elif name in metadata:
                    if entry.size > MAX_META:
                        raise ValueError('oversize Ubuntu app metadata')
                    data[name] = stream.read()
                elif name not in required and not name.startswith(('host/dist/', 'host/server/', 'control/', 'notices/')) and name != 'host/hakua-chatbot.enabled':
                    raise ValueError(f'unexpected Ubuntu app path: {name}')
    if components != engines or not required <= found:
        raise ValueError('incomplete Ubuntu app or different engine contents')
    control = parse_json(data['control/BUNDLE.json'])
    if (data['start-strata.sh'] != ubuntu_launcher() or data['control/COMMIT'].decode().strip() != commit
            or data['control/VERSION'].decode().strip() != version or control.get('version') != version
            or control.get('target') != 'linux-x86_64' or parse_json(data['host/package.json']).get('version') != version):
        raise ValueError('wrong Ubuntu launcher, version or source')


def verify_additional(stage: Path, names: tuple[str, ...]) -> None:
    setup, portable, aio, flash, q4, ubuntu_app = names
    version = setup[len('Strata-'):-len('-windows-x64-setup.exe')]
    verify_portable(stage / portable, version)
    commit = verify_all_in_one(stage / aio, version, {name: digest_path(stage / name) for name in (setup, portable)})
    engines = {}
    for name, geometry, folder in zip((flash, q4), GEOMETRIES, component_dirs(version, 'linux'), strict=True):
        source, members = verify_ubuntu(stage / name, version, geometry)
        if source != commit:
            raise ValueError('Ubuntu and Windows engine source mismatch')
        engines.update({folder + '/' + member: info for member, info in members.items()})
    verify_ubuntu_app(stage / ubuntu_app, version, commit, engines)


def build_all_in_one(output: Path, manifest_path: Path, app: Path, app_pin: str,
                     components: tuple[Path, Path], pins: tuple[str, str], dry_run: bool = False) -> tuple[str, str]:
    manifest = load_manifest(manifest_path)
    names = contract(manifest, manifest.get('tag'), candidate=True)
    if len(names) != 6 or manifest['additional_assets_qualified'] is not False:
        raise ValueError('declare the unqualified additional release assets before packaging')
    if not output.is_absolute() or '..' in output.parts or os.path.lexists(output):
        raise ValueError('provide a fresh absolute All-in-One output directory')
    plain_dir(output.parent)
    roots = (ROOT, app, *components, output)
    for i, path in enumerate(roots):
        if path != output:
            plain_dir(path)
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in roots[:i]):
            raise ValueError('all input and output trees must be separate')
    version = manifest['product_version']
    verify(app, app_pin, names[:2])
    verify_portable(app / names[1], version)
    with open_input(app / names[0]) as stream:
        if stream.read(2) != b'MZ':
            raise ValueError('invalid Windows installer')
    inputs = {name: app / name for name in names[:2]}
    commits = set()
    for directory, geometry, component, pin in zip(component_dirs(version), GEOMETRIES, components, pins, strict=True):
        members = inventory(component)
        if COMPONENT_JSON not in members or 'native-build.json' not in members or digest_path(members[COMPONENT_JSON]) != pin:
            raise ValueError('missing or unapproved component manifest')
        hashes = file_hashes(members)
        hashes.pop(COMPONENT_JSON)
        commits.add(verify_component(version, geometry, hashes, members[COMPONENT_JSON].read_bytes(),
                                     members['native-build.json'].read_bytes(), windows=True))
        for name, source in members.items():
            if name in CUDA_DLLS:
                shared = 'cuda/' + name
                if shared in inputs and digest_path(inputs[shared]) != hashes[name][1]:
                    raise ValueError('Windows components disagree on a CUDA DLL')
                inputs[shared] = source
            else:
                inputs[directory + '/' + name] = source
    if len(commits) != 1:
        raise ValueError('Windows engine source mismatch')
    if dry_run:
        return names[2], ''
    app_hashes = {name: digest_path(app / name) for name in names[:2]}
    if validate_receipt((app / SUMS).read_bytes(), names[:2]) != app_pin:
        raise ValueError('application receipt changed during packaging')
    for name, digest in app_hashes.items():
        if f'{digest}  {name}\n'.encode('ascii') not in (app / SUMS).read_bytes().splitlines(keepends=True):
            raise ValueError('application bytes changed during packaging')
    with tempfile.TemporaryDirectory(prefix='aio-', dir=output.parent) as scratch:
        ready = Path(scratch) / 'ready'
        ready.mkdir()
        path = ready / names[2]
        with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            hashes = {}
            for name in sorted(inputs):
                with open_input(inputs[name]) as src, archive.open(name, 'w') as member:
                    hashes[name] = stream_copy(src, member)
            for name, content in launch_files(version, app_hashes[names[1]], pins).items():
                archive.writestr(name, content)
                hashes[name] = hashlib.sha256(content).hexdigest()
            archive.writestr(SUMS, checksum_rows(hashes))
        verify_all_in_one(path, version, app_hashes, pins)
        digest = digest_path(path)
        if os.path.lexists(output):
            raise ValueError('All-in-One output already exists')
        ready.rename(output)
    return names[2], digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, nargs='?')
    parser.add_argument('--sums-sha256', help='independently frozen lowercase SHA-256')
    parser.add_argument('--manifest', type=Path, help='Windows release.json at the exact release commit')
    parser.add_argument('--tag', help='expected tag for the release manifest')
    parser.add_argument('--candidate', action='store_true', help='check the candidate declaration without qualifying a release')
    parser.add_argument('--build-stage', type=Path, help='assemble a fresh unsigned candidate outside this checkout')
    parser.add_argument('--installed', type=Path, help='isolated current NSIS installation for byte comparison')
    parser.add_argument('--build-all-in-one', type=Path, help='assemble a fresh native-only Windows bundle')
    parser.add_argument('--app-stage', type=Path)
    parser.add_argument('--app-sums-sha256')
    parser.add_argument('--flash-component', type=Path)
    parser.add_argument('--flash-manifest-sha256')
    parser.add_argument('--q4-component', type=Path)
    parser.add_argument('--q4-manifest-sha256')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    bundle_inputs = (args.app_stage, args.app_sums_sha256, args.flash_component, args.flash_manifest_sha256,
                     args.q4_component, args.q4_manifest_sha256)
    if args.build_all_in_one:
        if (not args.manifest or not all(bundle_inputs) or args.stage or args.tag or args.candidate or args.sums_sha256
                or args.installed or args.build_stage):
            parser.error('All-in-One requires a manifest, an app stage, both engine components and independent pins')
    elif any(value is not None for value in bundle_inputs) or args.dry_run:
        parser.error('All-in-One options require --build-all-in-one')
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
        if args.build_all_in_one:
            name, digest = build_all_in_one(args.build_all_in_one, args.manifest, args.app_stage, args.app_sums_sha256,
                                            (args.flash_component, args.q4_component),
                                            (args.flash_manifest_sha256, args.q4_manifest_sha256), args.dry_run)
            print(f'{digest}  {name}' if digest else f'Inputs verified for {name}. Nothing written.')
            return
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
            print('Verified unsigned manual release payloads. Updater approval is separate.')
        else:
            print(f'Verified qualified manifest and frozen checksums for {tag}. Payloads still need verification.')
    except (OSError, ValueError, TypeError, zipfile.BadZipFile, tarfile.TarError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')


if __name__ == '__main__':
    main()
