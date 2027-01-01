"""Generate exact 2-stage Unicode category lookup tables matching Python regex module."""
import pathlib
import sys
import regex

UC_L     = 1 << 0   # \p{L}
UC_M     = 1 << 1   # \p{M}
UC_N     = 1 << 2   # \p{N}
UC_P     = 1 << 3   # \p{P}
UC_S     = 1 << 4   # \p{S}
UC_WS    = 1 << 5   # \s
UC_LL    = 1 << 6   # \p{Ll}
UC_LU_LT = 1 << 7   # [\p{Lu}\p{Lt}]

pats = [
    (UC_L,     regex.compile(r"\p{L}")),
    (UC_M,     regex.compile(r"\p{M}")),
    (UC_N,     regex.compile(r"\p{N}")),
    (UC_P,     regex.compile(r"\p{P}")),
    (UC_S,     regex.compile(r"\p{S}")),
    (UC_WS,    regex.compile(r"\s")),
    (UC_LL,    regex.compile(r"\p{Ll}")),
    (UC_LU_LT, regex.compile(r"[\p{Lu}\p{Lt}]")),
]

cjk_str = "一龥぀ゟ゠ヿ"
print("CJK endpoints:", [(c, hex(ord(c))) for c in cjk_str])

flags = bytearray(0x110000)
for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    ch = chr(cp)
    f = 0
    for bit, pat in pats:
        if pat.fullmatch(ch):
            f |= bit
    flags[cp] = f

p_upper = regex.compile(r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}]")
p_lower = regex.compile(r"[\p{Ll}\p{Lm}\p{Lo}]")
for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    f = flags[cp]
    if f & UC_L:
        ch = chr(cp)
        assert bool(p_upper.fullmatch(ch)) == bool((f & UC_L) and not (f & UC_LL)), hex(cp)
        assert bool(p_lower.fullmatch(ch)) == bool((f & UC_L) and not (f & UC_LU_LT)), hex(cp)
    if f & UC_N:
        assert (f & (UC_L | UC_M | UC_P | UC_S | UC_WS)) == 0, hex(cp)
print("All Unicode property identities VERIFIED across 1,112,064 scalar values!")

pages = []
page_map = {}
page_idx = []
for p in range(0x1100):
    chunk = bytes(flags[p * 256 : (p + 1) * 256])
    idx = page_map.get(chunk)
    if idx is None:
        idx = len(pages)
        page_map[chunk] = idx
        pages.append(chunk)
    page_idx.append(idx)

print(
    f"Unique 256-byte pages: {len(pages)} ({len(pages)*256} bytes) + index ({len(page_idx)*2} bytes) "
    f"= {len(pages)*256 + len(page_idx)*2} bytes total"
)

out = []
out.append("#pragma once")
out.append("#include <cstdint>")
out.append("")
out.append("namespace strata_uc {")
out.append("constexpr uint8_t UC_L     = 1u << 0;")
out.append("constexpr uint8_t UC_M     = 1u << 1;")
out.append("constexpr uint8_t UC_N     = 1u << 2;")
out.append("constexpr uint8_t UC_P     = 1u << 3;")
out.append("constexpr uint8_t UC_S     = 1u << 4;")
out.append("constexpr uint8_t UC_WS    = 1u << 5;")
out.append("constexpr uint8_t UC_LL    = 1u << 6;")
out.append("constexpr uint8_t UC_LU_LT = 1u << 7;")
out.append("")
out.append("alignas(64) static constexpr uint8_t ASCII_FLAGS[128] = {")
for i in range(0, 128, 16):
    out.append("    " + ", ".join(f"0x{flags[j]:02x}" for j in range(i, i + 16)) + ",")
out.append("};")
out.append("")
out.append("static constexpr uint16_t UC_PAGE_IDX[4352] = {")
for i in range(0, len(page_idx), 16):
    out.append("    " + ", ".join(str(x) for x in page_idx[i : i + 16]) + ",")
out.append("};")
out.append("")
out.append(f"static constexpr uint8_t UC_PAGES[{len(pages)}][256] = {{")
for pg in pages:
    out.append("    {")
    for i in range(0, 256, 16):
        out.append("        " + ", ".join(f"0x{pg[j]:02x}" for j in range(i, i + 16)) + ",")
    out.append("    },")
out.append("};")
out.append("")
out.append("static inline uint8_t flags(uint32_t cp) noexcept {")
out.append("    if (cp < 128u) [[likely]] return ASCII_FLAGS[cp];")
out.append("    if (cp > 0x10FFFFu) [[unlikely]] return 0;")
out.append("    return UC_PAGES[UC_PAGE_IDX[cp >> 8]][cp & 0xFFu];")
out.append("}")
out.append("} // namespace strata_uc")

out_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent / "unicode_tables.hpp"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print(f"Wrote {out_path}")
