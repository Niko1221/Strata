"""Create the optional Windows Control add-on from a closed list of sources."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import argparse

from verify_hakua_assets import SC_FILES, SC_NAME, SC_SOURCE, verify_constellations


def package(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / SC_NAME
    with ZipFile(target, "x") as archive:
        for name in SC_FILES:
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, (SC_SOURCE / name).read_bytes().replace(b"\r\n", b"\n"), compress_type=ZIP_DEFLATED)
    verify_constellations(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(package(parser.parse_args().directory))
