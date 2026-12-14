# FAST_RUN_REPORT IMG-DEFQ8

- 512x512, seed 42: quality (Sakura Q8+TE8, 8 steps) — total 36.47 s cold (TE8 8.11 GB read from SSD),
  steps 31.50 s, driver 2.29 GB steps / 2.96 GB decode; warm repeat of the same steps block earlier: 7.5 s.
- chatr_bf16+TE8 512x512, 35 steps, CFG 5: total 237.54 s, steps 231.77 s (GPU 97.9 s; the rest is PCIe
  streaming of 14.2 GB per pass), driver 3.20 GB steps / 3.88 GB decode.
- PNG PASS for all runs; driver peak 4.82 GB (quality 1024 decode).
