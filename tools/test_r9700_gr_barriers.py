"""#10247: isolate R9700 GR banks; shared generation leaves fast slot 2 behind after exact calls."""

import re
import unittest
from pathlib import Path


class TestR9700GrBarriers(unittest.TestCase):
    def test_barrier_banks_isolated(self) -> None:
        src = Path(__file__).resolve().parents[1] / "engine/src/kernels/cuda/fused_gr.cu"
        compact = "".join(src.read_text(encoding="utf-8").split())
        for fragment in (
            "kWideBarBankWords=64u;", "kWideBarWords=2u*kWideBarBankWords;",
            "b_bar=kWideBarWords*sizeof(uint32_t);", "cudaMalloc(&s.bar,b_bar)",
            "cudaMemset(s.bar,0,b_bar)", "exact_bar=scr.bar+kWideBarBankWords;",
        ):
            self.assertTrue(fragment in compact, fragment)
        for kernel, bar in (
            ("fused_gr_coop_r97_kernel", "scr.bar"),
            ("fused_gr_coop_exact_r97_kernel", "exact_bar"),
        ):
            launches = re.findall(rf"{kernel}(?:<[^>]+>)?<<<[^>]+>>>\(([^;]+)\);", compact)
            self.assertTrue(launches, kernel)
            for args in launches:
                self.assertEqual(args.split(",")[-2], bar)


if __name__ == "__main__":
    unittest.main()
