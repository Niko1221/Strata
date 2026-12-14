"""Lossless CPU reference for one 128-element little-endian BF16 PLE row.

The caller supplies a shared canonical exponent book and the exact row size.
256 bytes always means raw. Smaller rows contain 128 sign/mantissa bytes,
four little-endian uint16 bit lengths, then one MSB-first bit string. Streams
1 and 3 run right to left. Only the end of the whole string is zero padded.
"""

from array import array
from heapq import merge
from operator import itemgetter
import struct


MAX_BITS = 11
ROW = struct.Struct("<128H")
HEADER = struct.Struct("<4H")
PAYLOAD = 128 + HEADER.size
Book = dict[int, tuple[int, int]]


def _check_table(values):
    if len(values) != 256 or any(type(x) is not int or x < 0 for x in values):
        raise ValueError("expected 256 nonnegative integers")


def lengths(hist: list[int]) -> list[int]:
    """Binary package-merge. Zero frequencies consume no codes.

    Equal-weight leaves come first in symbol order. Equal-weight packages
    retain their creation order, making ties independent of object identity.
    """
    _check_table(hist)
    result = [0] * 256
    leaves = sorted((weight, symbol) for symbol, weight in enumerate(hist) if weight)
    n = len(leaves)
    if n <= 1:
        if n:
            result[leaves[0][1]] = 1
        return result

    level = leaves
    for _ in range(MAX_BITS - 1):
        pairs = zip(level[::2], level[1::2])
        packages = ((a + b, (x, y)) for (a, x), (b, y) in pairs)
        level = list(merge(leaves, packages, key=itemgetter(0)))

    # A leaf's multiplicity in the 2n-2 cheapest final items is its depth.
    pending = [node for _, node in level[: 2 * n - 2]]
    while pending:
        node = pending.pop()
        if isinstance(node, int):
            result[node] += 1
        else:
            pending.extend(node)
    return result


def codes(lengths: list[int]) -> Book:
    """Return symbol -> (right-aligned canonical MSB-first code, bit count)."""
    _check_table(lengths)
    book = {}
    code = previous = 0
    for width, symbol in sorted((w, s) for s, w in enumerate(lengths) if w):
        if width > MAX_BITS:
            raise ValueError("exponent code exceeds 11 bits")
        code <<= width - previous
        if code >= 1 << width:
            raise ValueError("oversubscribed code lengths")
        book[symbol] = (code, width)
        previous = width
        code += 1
    return book


def _check_book(book: Book) -> None:
    widths = [0] * 256
    for symbol, pair in book.items():
        if type(symbol) is not int or not 0 <= symbol < 256 or not isinstance(pair, tuple) or len(pair) != 2 or type(pair[0]) is not int or type(pair[1]) is not int:
            raise ValueError("invalid exponent book entry")
        widths[symbol] = pair[1]
    if codes(widths) != book:
        raise ValueError("noncanonical exponent book")


def decode_lut(book: Book) -> array:
    """Expand every code prefix to 11 bits. Invalid prefixes remain zero."""
    _check_book(book)
    table = array("H", [0]) * (1 << MAX_BITS)
    for symbol, (code, width) in book.items():
        span = 1 << (MAX_BITS - width)
        start = code * span
        table[start : start + span] = array("H", [(width << 8) | symbol]) * span
    return table


def lut_bytes(book: Book) -> bytes:
    """Little-endian uint16 lookup table, independent of host byte order."""
    return struct.pack("<2048H", *decode_lut(book))


def _reverse_bits(value: int, width: int) -> int:
    # Preserve every leading zero, including unaligned stream boundaries.
    return int(f"{value:0{width}b}"[::-1], 2)


def encode_row(row: bytes, book: Book) -> bytes:
    """Return a compressed row only if it is shorter than the raw bytes."""
    if len(row) != ROW.size:
        raise ValueError("expected exactly 128 BF16 values")
    _check_book(book)
    words = ROW.unpack(row)
    signs = bytes(((w >> 8) & 0x80) | (w & 0x7F) for w in words)
    counts = []
    payload = 0
    for group in range(4):
        stream = width = 0
        for word in words[32 * group : 32 * (group + 1)]:
            entry = book.get((word >> 7) & 255)
            if entry is None:
                return row
            code, bits = entry
            stream = (stream << bits) | code
            width += bits
        if group & 1:
            stream = _reverse_bits(stream, width)
        payload = (payload << width) | stream
        counts.append(width)
    bits = sum(counts)
    size = (bits + 7) // 8
    if PAYLOAD + size >= ROW.size:
        return row
    payload <<= size * 8 - bits
    return signs + HEADER.pack(*counts) + payload.to_bytes(size, "big")


def decode_row(data: bytes, book: Book) -> bytes:
    """Decode exactly 32 exponents per stream and reject malformed framing."""
    if len(data) == ROW.size:
        return data
    if not PAYLOAD + 16 <= len(data) < ROW.size:
        raise ValueError("invalid compressed row size")
    counts = HEADER.unpack_from(data, 128)
    if any(not 32 <= n <= 32 * MAX_BITS for n in counts):
        raise ValueError("invalid stream length")
    remaining = (len(data) - PAYLOAD) * 8
    pad = remaining - sum(counts)
    if not 0 <= pad < 8 or data[-1] & ((1 << pad) - 1):
        raise ValueError("wrong payload length or nonzero padding")
    lut = decode_lut(book)
    payload = int.from_bytes(data[PAYLOAD:], "big")
    words = []
    for group, width in enumerate(counts):
        remaining -= width
        stream = (payload >> remaining) & ((1 << width) - 1)
        if group & 1:
            stream = _reverse_bits(stream, width)
        # Look ahead within this stream only. No adjacent stream contributes.
        stream <<= MAX_BITS
        left = width
        for _ in range(32):
            entry = lut[(stream >> left) & ((1 << MAX_BITS) - 1)]
            used = entry >> 8
            if not 0 < used <= left:
                raise ValueError("unknown or incomplete exponent code")
            left -= used
            sm = data[len(words)]
            words.append(((sm & 0x80) << 8) | ((entry & 255) << 7) | (sm & 0x7F))
        if left:
            raise ValueError("trailing bits after 32 exponents")
    return ROW.pack(*words)
