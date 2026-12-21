"""CPU boundary oracle and CUDA source checks for PHOTON's per-query prefix.

Run with python -I -B engine/tests/qwen4/test_photon_causal_prefix.py.
The oracle deliberately gives a shared tail arbitrary bounds. It checks the
control dependencies, without assuming any floating-point bound is sound.
It does not execute CUDA or model its floating-point arithmetic.
"""

from pathlib import Path
import unittest


CUDA = Path(__file__).resolve().parents[2] / "src/kernels/cuda/qsa_select.cu"
BLOCK = 4
L1 = 16
L2 = L1 * 16


def trace(n_kv, later, poison, *, old=False):
    """Return coarse reads, fine scores and top candidates for a synthetic row."""
    n = n_kv // BLOCK
    shared = (n_kv + later) // BLOCK
    full = n // L2 * L2
    # A partial parent can change when the last row completes another block.
    # Inject a bad upper bound on demand, regardless of whether CUDA could
    # compute one. This exposes even a hidden dependence on that parent.
    reads = []
    fine = []
    for g in range((n + L1 - 1) // L1):
        first = g * L1
        parent = first // L2 * L2
        if old or first < full:
            end = min(shared, parent + L2)
            reads.append((parent, end))
            pruned = poison and end > n
            if pruned and 0 < g < max(0, n - L1) // L1:
                continue
        # Give block 1024 the winning score in the 5119 -> 5120 fixture.
        for b in range(first, min(n, first + L1)):
            fine.append((int(b == 1024), b))
    # The spare key at b == n is constant. No pooled[n] access is permitted.
    winners = sorted(fine, reverse=True)[:512]
    return reads, fine, winners


class PhotonPrefix(unittest.TestCase):
    def test_cuda_guards_precede_shared_reads(self):
        src = CUDA.read_text(encoding="utf-8")
        self.assertIn("constexpr int kPhotonL1 = 16;", src)
        self.assertIn("constexpr int kPhotonL2 = 16;", src)
        self.assertIn("return (n_bid / kPhotonL2Blocks) * kPhotonL2Blocks;", src)
        for level, index, size, load in (
            (2, "s", "kPhotonL2Blocks", "c2 + s * IDX_DIM"),
            (1, "g", "kPhotonL1", "ub2_in[qi * max_l2"),
        ):
            code = src.split(f" photon_l{level}_score_kernel(", 1)[1].split("\n}", 1)[0]
            guard = code.index(f"if ({index} * {size} >= photon_coarse_end(n_bid))")
            self.assertLess(code.rindex("__syncthreads()"), guard)
            self.assertLess(guard, code.index(load))
            guarded = code[guard:code.index(load)]
            self.assertIn(f"ub{level}_out[qi * max_l{level} + {index}] = INFINITY;", guarded)
            self.assertIn(f"lb{level}_out[qi * max_l{level} + {index}] = -1.0f;", guarded)
            self.assertIn("return;", guarded)
        self.assertIn("const int64_t n_full = n_bid / blocks_per_node;", src)
        self.assertIn("const int64_t n_full = photon_coarse_end(n_bid) / kPhotonL1;", src)
        self.assertIn("(g >= n_full)", src)
        self.assertIn("keep = prot ||", src)
        fine = src.split(" photon_fine_score_kernel(", 1)[1].split("\n}", 1)[0]
        self.assertIn("const int64_t coarse_end = photon_coarse_end(n_bid);", fine)
        self.assertIn("const bool is_protected = b >= coarse_end ||", fine)
        self.assertIn("if (b >= n_bid) continue;", fine)
        self.assertIn("(b == n_bid) ? dead : pooled", fine)
        self.assertIn("!is_protected && router_eps", fine)
        self.assertIn("!is_protected) ? tau : -1.0f;", fine)

    def test_crossing_changes_old_control_flow(self):
        base = trace(5119, 1, False, old=True)
        bad = trace(5119, 1, True, old=True)
        self.assertNotEqual(base[2], bad[2])
        self.assertEqual(trace(5119, 0, False), trace(5119, 1, True))

    def test_single_row_and_wider_windows(self):
        for edge in (4, 64, 1024, 2051, 4096, 5120, 8192, 16384):
            for offset in (-3, -2, -1, 0, 1):
                kv = edge + offset
                single = trace(kv, 0, False)
                for width in (1, 2, 3, 4, 8, 16):
                    with self.subTest(kv=kv, width=width):
                        row = trace(kv, width - 1, True)
                        self.assertEqual(row, single)
                        n = kv // BLOCK
                        self.assertTrue(all(end <= n and end - start == L2 for start, end in row[0]))
                        self.assertEqual([b for _, b in row[1]], list(range(n)))


if __name__ == "__main__":
    unittest.main()
