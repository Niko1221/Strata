#!/usr/bin/env python3
"""Embed compiled strata-dsv41 Metal .metallib binary as a C++ header."""
import hashlib
import os
import sys


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: embed_metallib.py <input.metallib> <output.h>\n")
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, "rb") as f:
        data = f.read()
    digest = hashlib.sha256(data).hexdigest()
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8") as out:
        out.write("#pragma once\n")
        out.write("// Auto-generated cleanroom Metal shader archive for strata-dsv41.\n")
        out.write("#include <cstddef>\n#include <cstdint>\n\n")
        out.write("namespace strata::ds4::metal {\n\n")
        out.write(f'static constexpr const char* kDs4MvMetallibSha256 = "{digest}";\n')
        out.write(f"static constexpr size_t kDs4MvMetallibSize = {len(data)}u;\n")
        out.write("alignas(16) static constexpr uint8_t kDs4MvMetallibBytes[] = {\n")
        for i in range(0, len(data), 16):
            chunk = data[i : i + 16]
            out.write("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",\n")
        out.write("};\n\n} // namespace strata::ds4::metal\n")
    os.replace(tmp, dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
