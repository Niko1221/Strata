# FULL_RUN_REPORT IMG-HQ

- window: 768x1152, seed 42, 4 steps, FlowMatch dynamic sigmas, same prompt as FAST
- hardware: RTX 3060 Ti 8 GiB, 32 GiB RAM, CUDA 13.3

| run | DiT | TE | mode | total | steps | per step ms | driver peaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q5_768 | Viggle Q5_K_M | TE4 streamed | resident | 12.48 s | 7.59 s | 1887 / 1762 / 1761 / 1761 | 6.70 GB steps |
| q8_768 | Viggle Q8_0 | TE8 streamed | streamed 4 slots, 35 360 MB copied | 14.51 s | 10.39 s | 3669 / 2113 / 2110 / 2074 | 2.79 GB steps |
| reference vg4_r768 (Q4 probe) | Viggle Q4_K_M | TE4 | resident | 11.82 s | 7.58 s | — | 5.87 GB steps |

Quality vs the Q4 probe: PSNR 16.87 dB (Q8), 16.66 dB (Q5); SSIM 0.827 / 0.830. Visual: same composition and
details, Q8 fur/edge rendering is cleaner than Q4; the per-pixel gap is edge micro-drift, not lost content.

Verdict: runs PASS, PNG PASS, 8 GiB PASS; Q8 streamed holds only 2.79 GB of driver memory at 768x1152 and the
whole model goes through 4 slots over PCIe (35.4 GB of copied blocks for 4 steps).

- evidence: `glm/2026-12-11_session/evidence/hq_q5_768.*`, `hq_q8_768.*`, `vg4_r768.*`
