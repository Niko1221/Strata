"""Exercise the Qwen4 startup cache without a GPU or a network listener."""
import concurrent.futures
import os
from pathlib import Path
import struct
import time

import pytest

from strata_control import qwen4_placement_cache as cache
from strata_control.qwen4_strp import write_profile, read_layout


@pytest.fixture
def pack(tmp_path, monkeypatch):
    gguf = tmp_path / "same.gguf"
    gguf.write_bytes(b"GGUF" + b"abc" * 100)
    layout = tmp_path / "native_experts.txt"
    layout.write_text("# layout\n" + "".join(f"{i} 16 21 0 512 0 0 0\n" for i in range(40)))
    pairs = [(l, e) for l in range(40) for e in range(256)]
    write_profile(tmp_path / "rank.bin", pairs, [range(len(pairs))])
    args = ["--native", gguf.name, "--pack", ".", "--expert-profile", "rank.bin",
            "--expert-cache", "2", "--resident-budget-gib", "5.5",
            "--expert-profile-save", "updated.bin", "--kv", "int8", "--kv-resident", "20480",
            "--gpu", "0", "--max-context", "131072"]
    env = {"STRATA_QWEN4_PLACEMENT_CACHE": str(tmp_path / "cache")}
    calls = []

    def solve(sizes, vram, ram, file_mbps, host_mbps):
        calls.append((vram, ram))
        time.sleep(.02)
        return [[0, 1], list(range(2, len(sizes))), []]

    monkeypatch.setattr(cache, "_solve", solve)
    return tmp_path, args, env, calls


def output(cmd):
    return Path(cmd[cmd.index("--expert-profile") + 1])


def test_once_across_reloads_and_updates(pack, monkeypatch):
    cwd, args, env, calls = pack
    original = args.copy()
    first, status = cache.prepare(args, env, cwd)
    assert status == "solved"
    monkeypatch.setattr(cache, "decode_layout", lambda *_: pytest.fail("reparsed the ranking on hit"))
    (cwd / "updated.bin").write_bytes(b"unrelated learning")
    second, status = cache.prepare(args, env, cwd)
    assert status == "hit" and first == second
    assert calls == [(1024, 5632 << 20)]
    assert args == original
    assert first[first.index("--expert-profile-save")+1] == "updated.bin"
    assert output(first).is_file() and output(first).parent == cwd / "cache"
    assert (cwd / "rank.bin").read_bytes() == output(first).read_bytes()
    assert len(read_layout(cwd / "native_experts.txt", output(first))[0]) == 10240


def test_save_directory_does_not_control_original_model(pack):
    cwd, args, env, calls = pack
    blocked = cwd / "not-a-directory"
    blocked.write_bytes(b"untouched")
    assert cache.prepare(args, {cache.CACHE: str(blocked)}, cwd) == (args, "unavailable")
    assert blocked.read_bytes() == b"untouched" and not calls


def test_new_model_and_changed_budgets_are_independent(pack):
    cwd, args, env, calls = pack
    one, _ = cache.prepare(args, env, cwd)
    other = args.copy()
    other[1] = "other.gguf"
    (cwd / other[1]).write_bytes(b"GGUF-second")
    two, _ = cache.prepare(other, env, cwd)
    assert output(one) != output(two)
    stamp = (cwd / args[1]).stat()
    (cwd / args[1]).write_bytes(b"GGUF" + b"def" * 100)
    os.utime(cwd / args[1], ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    three, _ = cache.prepare(args, env, cwd)
    assert output(three) != output(one)
    for flag, value in (("--kv-resident", "8192"), ("--gpu", "1"), ("--max-context", "65536")):
        change = args.copy()
        change[change.index(flag) + 1] = value
        assert cache.prepare(change, env, cwd)[1] == "solved"
    assert len(calls) == 6
    assert cache.prepare(args, env, cwd) == (three, "hit")


def test_corruption_and_no_partial_cache(pack, monkeypatch):
    cwd, args, env, calls = pack
    first, _ = cache.prepare(args, env, cwd)
    dest = output(first)
    expected = dest.read_bytes()
    dest.write_bytes(expected[:-1] + bytes([expected[-1] ^ 1]))
    assert cache.prepare(args, env, cwd)[1] == "solved"
    assert dest.read_bytes() == expected
    dest.unlink()
    monkeypatch.setattr(cache, "_solve", lambda *a: (_ for _ in ()).throw(TimeoutError()))
    assert cache.prepare(args, env, cwd) == (args, "unavailable")
    assert not dest.exists() and len(calls) == 2


def test_disabled_unsupported_and_no_aliasing(pack):
    cwd, args, env, calls = pack
    assert cache.prepare(args, {}, cwd) == (args, "disabled")
    assert cache.prepare(["--kv", "int8"], env, cwd)[0] == ["--kv", "int8"]
    for bad in (args + ["--expert-cache", "2"], args + ["--expert-profile=alias.bin"]):
        assert cache.prepare(bad, env, cwd)[0] == bad
    (cwd / "same.gguf").write_bytes(b"junk")
    assert cache.prepare(args, env, cwd)[0] == args
    assert not calls


@pytest.mark.parametrize("extra", [
    ["--layer-split", "auto"], ["--layer-split", "20"], ["--split-device", "1"],
    ["--peer-device", "1"], ["--expert-cache-device1", "auto"],
    ["--expert-cache-device2", "128"], ["--expert-cache-device3", "128"],
    ["--remote-expert-opt"], ["--expert-cache-remote-placement", "layer"],
])
def test_split_and_peer_layouts_leave_ranking_untouched(pack, extra):
    cwd, args, env, calls = pack
    args += extra
    assert cache.prepare(args, env, cwd) == (args, "skipped")
    assert not calls and not (cwd / "cache").exists()


@pytest.mark.parametrize("selection, visible", [
    (["--gpu", "1,0"], {}),
    ([], {"CUDA_VISIBLE_DEVICES": "1,0"}),
    ([], {"CUDA_VISIBLE_DEVICES": "GPU-first,GPU-second"}),
    ([], {"HIP_VISIBLE_DEVICES": "0,1"}),
])
def test_multiple_selected_devices_skip_single_gpu_solver(pack, selection, visible):
    cwd, args, env, calls = pack
    index = args.index("--gpu")
    args[index:index + 2] = selection
    assert cache.prepare(args, {**env, **visible}, cwd) == (args, "skipped")
    assert not calls and not (cwd / "cache").exists()


def test_single_device_or_explicit_gpu_overriding_visibility_still_solves(pack):
    cwd, args, env, calls = pack
    env["CUDA_VISIBLE_DEVICES"] = "1,0"
    assert cache.prepare(args, env, cwd)[1] == "solved"
    index = args.index("--gpu")
    del args[index:index + 2]
    env["CUDA_VISIBLE_DEVICES"] = "GPU-first"
    assert cache.prepare(args, env, cwd)[1] == "solved"
    assert len(calls) == 2


def test_concurrent_first_load_only_solves_once(pack):
    cwd, args, env, calls = pack
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda _: cache.prepare(args, env, cwd), range(4)))
    assert len(calls) == 1
    assert sorted(status for _, status in out) == ["hit"] * 3 + ["solved"]
    assert len({output(cmd) for cmd, _ in out}) == 1


def test_real_server_hook_is_lazy_and_restart_reuses_seed(pack, monkeypatch):
    from serve import server

    cwd, args, env, calls = pack
    observed = []

    def capture(what, argv, **kwargs):
        observed.append(argv)
        raise OSError("test stopped before native spawn")

    monkeypatch.setattr(server, "popen", capture)
    engine = server.StrataEngine("strata.exe", args, str(cwd), env=env, lazy=True)
    assert not calls and not observed
    for _ in range(2):
        with pytest.raises(OSError, match="test stopped"):
            engine.__init__(*engine.spawn)
        assert engine.spawn[1] == args
    assert len(calls) == 1 and observed[0] == observed[1]
    assert output(observed[0]).is_file()


def test_all_shards_and_adaptive_seed(pack):
    cwd, args, env, calls = pack
    args[1] = "model-00001-of-00002.gguf"
    (cwd / args[1]).write_bytes(b"GGUF-shard1")
    assert cache.prepare(args, env, cwd)[0] == args
    shard = cwd / "model-00002-of-00002.gguf"
    shard.write_bytes(b"GGUF-shard2")
    args[args.index("--expert-profile-save") + 1] = "rank.bin"
    first, status = cache.prepare(args, env, cwd)
    assert status == "solved" and output(first) != cwd / "rank.bin"
    pairs, _ = read_layout(cwd / "native_experts.txt", cwd / "rank.bin")
    write_profile(cwd / "next.bin", pairs, [reversed(range(10240))])
    os.replace(cwd / "next.bin", cwd / "rank.bin")
    assert cache.prepare(args, env, cwd) == (first, "hit")
    shard.write_bytes(b"GGUF-other")
    assert cache.prepare(args, env, cwd)[1] == "solved"
    assert len(calls) == 2


def test_external_ple_is_one_file_even_with_a_shard_name(pack):
    cwd, args, env, calls = pack
    tables = cwd / "external"
    tables.mkdir()
    table = tables / "UD-Q6_K_XL-00002-of-00002.gguf"
    table.write_bytes(b"GGUF-table1")
    args += ["--ple-gguf", str(table)]
    first, status = cache.prepare(args, env, cwd)
    assert status == "solved"
    assert cache.prepare(args, env, cwd) == (first, "hit")
    (tables / "UD-Q6_K_XL-00001-of-00002.gguf").write_bytes(b"GGUF-unrelated")
    assert cache.prepare(args, env, cwd) == (first, "hit")
    stamp = table.stat()
    table.write_bytes(b"GGUF-table2")
    os.utime(table, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    second, status = cache.prepare(args, env, cwd)
    assert status == "solved" and output(second) != output(first)
    assert cache.prepare(args, env, cwd) == (second, "hit")
    table.unlink()
    assert cache.prepare(args, env, cwd) == (args, "unavailable")
    assert len(calls) == 2


def test_ple_changed_during_solve_leaves_no_cached_profile(pack, monkeypatch):
    cwd, args, env, calls = pack
    table = cwd / "table-00002-of-00002.gguf"
    table.write_bytes(b"GGUF-original")
    args += ["--ple-gguf", table.name]
    solve = cache._solve

    def change_table(*params):
        result = solve(*params)
        table.write_bytes(b"GGUF-replaced")
        return result

    monkeypatch.setattr(cache, "_solve", change_table)
    assert cache.prepare(args, env, cwd) == (args, "unavailable")
    assert len(calls) == 1
    assert not list((cwd / "cache").glob("*.bin"))
