# FAST_RUN_REPORT ADAPTER-EXTRACTION — Stage A

- window: 32k
- runs: 3 baseline + 3 candidate, чередование B/C
- hardware: RTX 3060 Ti 8 GiB, i7-4790K, 31.87 GiB RAM; CUDA 13.3
- build_flags: Release, CUDA 86/89/120, `STRATA_PF_FUSED_I8_PARITY=1`, `STRATA_PF_FUSED_I8_DP4A=0`, graph on, MTP=0, q4_0
- baseline_exe: `d239b775c58e0459f8deabbae7cf8924a4f83e06e5a283dc5871cb665fc8c80f`
- candidate_exe: `cf98c40af9bdb5aed8aca809d2acde6d204e4976895b439db27a48a9cc42e7a4`
- baseline_pp: 1470.3 / 1468.0 / 1465.0; median 1468.0; spread 5.3
- candidate_pp: 1480.8 / 1469.3 / 1466.5; median 1469.3; spread 14.3
- baseline_tg: 21.5 / 21.7 / 23.0; median 21.7; spread 1.5
- candidate_tg: 22.8 / 22.3 / 23.0; median 22.8; spread 0.7
- median: pp delta +0.08855585831062385%; tg delta +5.069124423963145%
- sanity_threshold: все 6 runs rc=0, completionTokens=32; content SHA одинаковая `60a3efbf594d9fb272555ecc57a9a9cf85bd6aa0e47eb835dec265b8432653e3`
- delta_vs_32k_baseline: behavior-pure refactor, сильной регрессии нет; скорость descriptive, не acceptance цели
- raw: `glm/2026-11-29_session/adapter-extraction/fast-32k-2026-11-29`
