"""Shared Qwen4 STRP v1 reader and writer for the server and offline tool."""
import struct


def read_layout(layout, profile):
    return decode_layout(layout.read_text(encoding="utf-8-sig"), profile.read_bytes())


def decode_layout(descriptors, raw):
    if len(raw) < 24:
        raise ValueError("Truncated STRP header")
    magic, version, layers, experts, slots, count = struct.unpack_from("<4s5I", raw)
    if (magic, version, layers, experts) != (b"STRP", 1, 40, 256):
        raise ValueError("Expected a 40-layer, 256-expert Qwen4 STRP v1 ranking")
    if slots > count or count != layers * experts or len(raw) != 24 + count * 8:
        raise ValueError("A complete expert ranking is required")
    pairs = list(struct.iter_unpack("<HH", raw[24:24 + count * 4]))
    if len(set(pairs)) != count or any(i >= layers or j >= experts for i, j in pairs):
        raise ValueError("Invalid or duplicate expert coordinates")
    sizes = layer_sizes(descriptors)
    return pairs, [sizes[layer] for layer, _ in pairs]


def layer_sizes(descriptors):
    sizes = {}
    for line in descriptors.splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) < 8:
            raise ValueError("Expected native_experts.txt v3")
        layer, size = int(fields[0]), int(fields[4])
        if layer in sizes or not 0 <= layer < 40 or size <= 0:
            raise ValueError("Invalid layer or expert size")
        sizes[layer] = size
    if len(sizes) != 40:
        raise ValueError("Missing layer sizes")
    return sizes


def write_profile(path, pairs, tiers):
    raw = encode_profile(pairs, tiers)
    with path.open("xb") as out:
        out.write(raw)


def encode_profile(pairs, tiers):
    order = [pairs[i] for tier in tiers for i in tier]
    table = [-1] * len(order)
    for slot, (layer, expert) in enumerate(order):
        table[layer * 256 + expert] = slot
    if -1 in table:
        raise ValueError("Incomplete placement")
    return (struct.pack("<4s5I", b"STRP", 1, 40, 256, len(order), len(order))
            + b"".join(struct.pack("<HH", *pair) for pair in order)
            + struct.pack(f"<{len(table)}i", *table))
