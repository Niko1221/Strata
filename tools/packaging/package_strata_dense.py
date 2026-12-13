"""Stage the pinned Strata Dense library, Python interface and license notices."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from verify_hakua_assets import (
    DENSE_DLL, DENSE_DLL_SHA256, DENSE_DLL_SIZE, DENSE_NAME, DENSE_SOURCES,
    dense_source, verify_strata_dense,
)


def package(directory: Path, dll: Path) -> Path:
    if dll.name != DENSE_DLL or dll.is_symlink() or not dll.is_file() or dll.stat().st_size != DENSE_DLL_SIZE:
        raise ValueError("Expected the reviewed strata_dense.dll")
    binary = dll.read_bytes()
    if hashlib.sha256(binary).hexdigest() != DENSE_DLL_SHA256:
        raise ValueError("Unapproved Strata Dense DLL")
    contents = {name: dense_source(name) for name in DENSE_SOURCES}
    contents[DENSE_DLL] = binary
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / DENSE_NAME
    with ZipFile(target, "x") as archive:
        for name, data in contents.items():
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, compress_type=ZIP_DEFLATED)
    verify_strata_dense(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dll", required=True, type=Path, help="Reviewed Strata Dense native build")
    args = parser.parse_args()
    print(package(args.directory, args.dll))
