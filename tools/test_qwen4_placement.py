"""The planner is offline. These tests use no model or GPU."""
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_placement as placement  # noqa: E402


@pytest.mark.parametrize("video,host,expected", [(4, 3, [4, 3, 2]), (4, 6, [4, 5, 0]), (0, 0, [0, 0, 9])])
def test_assignment(video, host, expected):
    pytest.importorskip("scipy.optimize", minversion=None)
    sizes = [4096, 3072, 2048]
    tiers, _ = placement.place(sizes, video * 1024, host * 1024, 87, 3300)
    assert sorted(i for tier in tiers for i in tier) == [0, 1, 2]
    assert [sum(sizes[i] for i in tier) // 1024 for tier in tiers] == expected


def test_profile_round_trip(tmp_path):
    layout = tmp_path / "native_experts.txt"
    layout.write_text("".join(f"{i} 16 22 0 {i + 1000} 0 0 0\n" for i in range(40)))
    profile = tmp_path / "ranking.bin"
    pairs = [(layer, expert) for layer in range(40) for expert in range(256)]
    tiers = [[555], [2], [i for i in range(len(pairs)) if i not in (2, 555)]]
    placement.write_profile(profile, pairs, tiers)
    ranked, sizes = placement.read_layout(layout, profile)
    assert ranked[:2] == [pairs[555], pairs[2]]
    assert sizes[:2] == [1002, 1000]
    table = struct.unpack_from("<10240i", profile.read_bytes(), 24 + 10240 * 4)
    assert [table[layer * 256 + e] for layer, e in ranked] == list(range(len(pairs)))
    with pytest.raises(FileExistsError):
        placement.write_profile(profile, pairs, tiers)
    corrupt = bytearray(profile.read_bytes())
    corrupt[24:28] = corrupt[28:32]
    profile.write_bytes(corrupt)
    with pytest.raises(ValueError, match="duplicate"):
        placement.read_layout(layout, profile)
