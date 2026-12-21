"""Offline integrity only. Never qualifies an updater feed or a signed release."""
import argparse
import hashlib
import json
import re
import os
import stat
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, nargs='?')
    parser.add_argument('--sums-sha256', help='independently frozen lowercase SHA-256')
    parser.add_argument('--manifest', type=Path, help='Windows release.json at the exact release commit')
    parser.add_argument('--tag', help='expected tag for the release manifest')
    parser.add_argument('--candidate', action='store_true', help='check the candidate declaration without qualifying a release')
    args = parser.parse_args()
    if args.candidate and (not args.manifest or args.stage or args.sums_sha256):
        parser.error('candidate mode checks only the manifest')
    if args.tag and not args.manifest:
        parser.error('--tag requires --manifest')
    try:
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
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')


if __name__ == '__main__':
    main()
