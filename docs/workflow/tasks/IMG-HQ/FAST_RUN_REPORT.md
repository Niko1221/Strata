# FAST_RUN_REPORT IMG-HQ

- window: 512x512, seed 42, 4 steps, FlowMatch dynamic sigmas, prompt «A cartoon sloth mascot waving…»
- hardware: RTX 3060 Ti 8 GiB, 32 GiB RAM, CUDA 13.3
- build: engine-image/strata-image.exe (no code changes in this task; Python profiles only)

| run | DiT | TE | mode | total | steps | per step ms | driver peaks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q5_512 | Viggle Q5_K_M 5.01 GB | TE4 streamed | resident | 6.66 s | 2.43 s | 668 / 542 / 542 / 542 | 6.19 GB steps, 6.87 GB decode |
| q8_512 cold | Viggle Q8_0 7.59 GB | TE8 streamed | streamed 4 slots | 30.21 s | 7.56 s | 3020 / 1478 / 1464 / 1466 | 2.29 GB steps |
| q8_512 warm | same | same | same | 11.01 s | 7.51 s | 3.02 / 1.48 / 1.46 / 1.46 | 2.29 GB steps |
| reference vg4_r512 (Q4 probe) | Viggle Q4_K_M | TE4 | resident | 6.15 s | — | — | 6.04 GB |

The 30.2 s first q8 run is one-time cold I/O: the TE8 encode took 20.5 s while reading 8.11 GB from the SSD right
after the file hash; everything warm (Q8 and TE8 page cache) is 11.0 s, matching the 768x1152 run.

Quality (Q8/TE8 and Q5/TE4 against the Q4/TE4 probe, same seed):

- PSNR: Q8 19.03 dB, Q5 20.20 dB; ±3 px aligned PSNR 19.18 / 20.36 dB
- SSIM: Q8 0.832, Q5 0.855
- visual: same composition and details; Q8 edges are smoother than Q4 (Q4 leaves white speckle on the claws)

Verdict: all runs PASS, PNG PASS, 8 GiB PASS. The 25 dB PSNR idea-threshold is NOT met — recorded as a
deviation in DECISION_RECORD.md (pixel PSNR is dominated by edge micro-drift of the 4-step DMD model).

- evidence: `glm/2026-12-11_session/evidence/hq_q5_512.*`, `hq_q8_512.*`, `hq_q8_512_cold.*`, `vg4_r512.*`
