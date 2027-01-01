"""The ncx hot K/V cache (--kv-resident) never serves a row older than the pinned host copy.

Compiles k_kv_hot_init_prefix, k_kv_hot_forget and k_kv_hot_plan from ncx_kernels.cu for the CPU, one thread per block,
and replays decode windows whose drafts are partly rejected and then rewritten.  Covers the cache bookkeeping, not the
GPU stream order.

    python -m unittest tools.test_ncx_kv_hot_cache -v        (from terminal/)
"""
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

KERNELS = pathlib.Path(__file__).resolve().parents[2] / "engine/src/nemochonk/ncx/ncx_kernels.cu"
CXX = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")

HARNESS = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define __global__ static
#define __restrict__
#define __shared__ static
#define __syncthreads() ((void)0)
struct Dim { int x = 0; };
static Dim blockIdx, threadIdx, blockDim{1};
static void atomicAdd(uint32_t* p, uint32_t v) { *p += v; }
@KERNELS@
int main(int, char** argv) {
    const bool forget = std::atoi(argv[1]) != 0, accept_all = std::atoi(argv[2]) != 0;
    const int ctx = 6000, res = 700, sink = 64, topk = 64;
    long reads = 0, stale = 0;
    for (int seed = 0; seed < 8; ++seed) {
        std::mt19937 rng(seed);
        std::vector<int32_t> t2s(ctx, -1), s2t(res, -1), want, out(8 * topk), miss_tok(8 * topk), miss_slot(8 * topk);
        std::vector<uint32_t> epoch(res, 0);
        std::vector<long> host(ctx, -1), vram(res, -1);  // the version each row holds
        KvHotCacheMeta meta{};
        meta.cursor = sink;
        long version = 0;
        int written = 0;
        bool streamed = false;
        for (int pos = 0; pos + 8 < ctx;) {
            const int T = 1 + (int)(rng() % 6);  // the current token and up to 5 drafts
            if (streamed && forget)
                for (blockIdx.x = 0; blockIdx.x < T; ++blockIdx.x) k_kv_hot_forget(t2s.data(), s2t.data(), pos, T);
            blockIdx.x = 0;
            for (int i = 0; i < T; ++i) {
                host[pos + i] = ++version;
                if (!streamed && pos + i < res) vram[pos + i] = version;
            }
            if (!streamed) written = std::min(res, std::max(written, pos + T));
            if (!streamed && pos + T > res) {
                for (blockIdx.x = 0; blockIdx.x < written; ++blockIdx.x) k_kv_hot_init_prefix(t2s.data(), s2t.data(), written);
                blockIdx.x = 0;
                streamed = true;
            }
            if (streamed) {
                want.clear();
                for (int t = 0; t < T; ++t)
                    for (int k = 0; k < topk; ++k)
                        want.push_back(k < 12 ? std::max(0, pos + t - k) : (int)(rng() % (pos + t + 1)));
                k_kv_hot_plan(want.data(), out.data(), (int)want.size(), t2s.data(), s2t.data(), epoch.data(),
                              miss_tok.data(), miss_slot.data(), &meta, res, sink);
                for (int i = 0; i < meta.n_misses; ++i) vram[miss_slot[i]] = host[miss_tok[i]];
                for (size_t i = 0; i < want.size(); ++i) {
                    ++reads;
                    stale += vram[out[i]] != host[want[i]];
                }
            }
            pos += accept_all ? T : 1 + (int)(rng() % T);  // rejected drafts are rewritten by the next window
        }
    }
    std::printf("%ld %ld\n", reads, stale);
}
"""


def hot_cache_source() -> str:
    src = KERNELS.read_text(encoding="utf-8")
    parts = [r"struct KvHotCacheMeta \{.*?\n\};"]
    parts += [rf"__global__ void {name}\(.*?\n\}}" for name in ("k_kv_hot_init_prefix", "k_kv_hot_forget", "k_kv_hot_plan")]
    found = [re.search(p, src, re.S) for p in parts]
    assert all(found), "the hot-cache kernels moved or were renamed: update this test"
    return "\n".join(m.group(0) for m in found)


@unittest.skipUnless(CXX, "no C++ compiler")
class HotCacheRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        d = pathlib.Path(tmp.name)
        (d / "t.cpp").write_text(HARNESS.replace("@KERNELS@", hot_cache_source()), encoding="utf-8")
        cls.exe = d / "t"
        subprocess.run([CXX, "-std=c++17", "-O2", str(d / "t.cpp"), "-o", str(cls.exe)], check=True)

    def stale(self, forget: bool, accept_all: bool) -> int:
        out = subprocess.run([str(self.exe), str(int(forget)), str(int(accept_all))], check=True, capture_output=True, text=True)
        reads, stale = map(int, out.stdout.split())
        self.assertGreater(reads, 0)
        return stale

    def test_rewritten_rows_are_read_fresh(self):
        self.assertEqual(self.stale(forget=True, accept_all=False), 0)

    def test_the_replay_catches_a_missing_forget(self):
        self.assertGreater(self.stale(forget=False, accept_all=False), 0)

    def test_nothing_is_stale_when_every_draft_is_accepted(self):
        self.assertEqual(self.stale(forget=False, accept_all=True), 0)


if __name__ == "__main__":
    unittest.main()
