"""Read existing Strata startup evidence. Never start the engine or load CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re

GPU = re.compile(r'strata generate: GPU (\d+): ([^,]+), compute capability (\d+\.\d+)'
                 r'(?: \(volta-forever ([^():]+): remapped from reported 7\.5\))?')
VOLTA = re.compile(r'(?i)^(?:NVIDIA )?(?:Tesla )?(?:V100S?|TITAN V)(?:[- ].*)?$')
RUNTIME = re.compile(r'libcudart\.so\.(\d+\.\d+)(?:\.\d+)*')


def devices(lines):
    for line in lines:
        match = GPU.fullmatch(line.rstrip('\r\n'))
        if not match:  # includes STRATA_EMULATE_CC test runs
            continue
        ordinal, name, effective, version = match.groups()
        yield dict(ordinal=ordinal, name=name, engine_cc=effective,
                   reported_cc='7.5' if version else effective,
                   volta_forever=version,
                   volta_candidate=bool(VOLTA.fullmatch(name) and effective == '7.0'))


def mapped_library_paths(lines):
    for line in lines:
        fields = line.rstrip('\n').split(None, 5)
        if len(fields) == 6 and 'x' in fields[1] and fields[5].startswith('/'):
            yield Path(fields[5]), fields[3], fields[4]


def driver_match(entries, expected):
    # Compare only the supplied local artifact, never open paths supplied by a process.
    import os
    import stat
    path, digest = expected
    if not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('expected lowercase SHA-256')
    with Path(path).open('rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('expected regular driver artifact')
        major, minor = getattr(os, 'major'), getattr(os, 'minor')
        dev = f'{major(info.st_dev):02x}:{minor(info.st_dev):02x}'
        return (any(device == dev and inode == str(info.st_ino) for _, device, inode in entries)
                and hashlib.file_digest(stream, 'sha256').hexdigest() == digest)


def report(lines, entries, release, kernel=None, driver=None):
    versions = sorted({m[1] for path, _, _ in entries if (m := RUNTIME.fullmatch(path.name))})
    return dict(devices=list(devices(lines)), kernel_release=release,
                custom_kernel_release_match=release == kernel if kernel else None,
                rust_nvdriver_mapping_match=driver_match(entries, driver) if driver else None,
                mapped_cudart_versions=versions, inference_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='startup stderr for one existing run')
    parser.add_argument('--pid', type=int, help='same running engine, Linux only')
    parser.add_argument('--rust-nvdriver', nargs=2, metavar=('FILE', 'SHA256'))
    parser.add_argument('--custom-kernel-release')
    args = parser.parse_args()
    if args.rust_nvdriver and not args.pid:
        parser.error('--rust-nvdriver requires --pid')
    entries = []
    try:
        if args.pid is not None:
            if args.pid <= 0 or platform.system() != 'Linux':
                parser.error('expected a positive Linux PID')
            with Path(f'/proc/{args.pid}/maps').open(errors='replace') as maps:
                entries = list(mapped_library_paths(maps))
        with args.log.open(encoding='utf-8', errors='replace') as lines:
            result = report(lines, entries, platform.release(), args.custom_kernel_release, args.rust_nvdriver)
        result['maps_pid'] = args.pid
        print(json.dumps(result, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
