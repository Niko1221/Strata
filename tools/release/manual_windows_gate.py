"""Offline integrity only. Never qualifies an updater feed or a signed release."""
import argparse
import hashlib
import os
import stat
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import BinaryIO

PAYLOADS = ('Strata-0.12.7-windows-x64-setup.exe', 'Strata-0.12.7-windows-x64-portable.zip')
SUMS = 'SHA256SUMS'
EXPECTED = {*PAYLOADS, SUMS}


def verify_set(names: Iterable[str], opener: Callable[[str], BinaryIO], pin: str) -> None:
    if sorted(names) != sorted(EXPECTED):
        raise ValueError(f'expected only {sorted(EXPECTED)}')
    with opener(SUMS) as stream:
        receipt = stream.read(1025)
    if len(receipt) > 1024 or hashlib.sha256(receipt).hexdigest() != pin:
        raise ValueError('SHA256SUMS does not match independent pin')
    rows = []
    for name in PAYLOADS:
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


def verify(stage: Path, pin: str) -> None:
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

    verify_set(os.listdir(stage), checked_open, pin)
    if set(os.listdir(stage)) != EXPECTED:
        raise ValueError('stage changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--sums-sha256', required=True, help='independently frozen lowercase SHA-256')
    args = parser.parse_args()
    try:
        verify(args.stage, args.sums_sha256)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')
    print('OK: unsigned Windows x64 manual integrity only; not updater approval')
