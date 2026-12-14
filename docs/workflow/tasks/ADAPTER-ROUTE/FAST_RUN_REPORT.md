# FAST_RUN_REPORT ADAPTER-ROUTE — Stage B

- window: 32k
- runs: 3 baseline Stage A + 3 candidate Stage B, чередование B/C
- hardware: RTX 3060 Ti 8 GiB, i7-4790K, 31.87 GiB RAM; CUDA 13.3
- build_flags: Release, CUDA 86/89/120, graph on, MTP=0, q4_0, parity env on
- baseline_exe: `cf98c40af9bdb5aed8aca809d2acde6d204e4976895b439db27a48a9cc42e7a4`
- candidate_exe: `c1dfb9cbc70e281ca2f351475cd8147190a50c9832a073312b498c0a13f0eaf2`
- baseline_pp: 1468.9 / 1469.5 / 1463.2; median 1468.9; spread 6.3
- candidate_pp: 1464.4 / 1481.3 / 1480.5; median 1480.5; spread 16.9
- baseline_tg: 21.4 / 22.6 / 21.1; median 21.4; spread 1.5
- candidate_tg: 21.3 / 21.3 / 22.5; median 21.3; spread 1.2
- median: pp delta +0.7897065831574679%; tg delta −0.4672897196261627%
- sanity_threshold: 6/6 valid, completionTokens=32, exact content/answer parity
- delta_vs_32k_baseline: behavior-pure refactor, сильной регрессии нет
- raw: `glm/2026-11-29_session/adapter-extraction/stage-b-fast-32k-2026-11-29`
