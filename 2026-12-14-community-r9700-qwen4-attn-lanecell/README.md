# Community benchmark on AMD Radeon AI PRO R9700 (gfx1201), Windows: `STRATA_ATTN_LANECELL=0` — Qwen4-35B-A3B UD-Q8_K_XL: 2.7× prompt throughput, +30–47 % agent decode

Measured on 2026-12-14 by Gurdi75. A/B test of the gfx12 default speed switch `STRATA_ATTN_LANECELL` on one Radeon AI PRO R9700 (gfx1201) under Windows 11, model Qwen4-35B-A3B UD-Q8_K_XL (native GGUF, q4-lite shape engine 0.1.79). Setting the switch to `0` (off) is in the engine's **exact** (answer-preserving) switch class and yields, replicated across two independent runs of the same arm:

- prompt 4K/16K/32K: **1348/1182/1148 → 3270/3180/3079 tok/s (2.7×)**
- 132K-token prompt time-to-first-token: **117.8 s → 44.3 s (2.65×)**
- agent-session decode: **156.2 → 202–230 tok/s (+30–47 %)**
- long-context (132K) decode: **95.2 → 121–123 tok/s (+28 %)**

This extends the RX 9070 XT (gfx1200) finding recorded in COMMUNITY_BENCHMARKS.md (2026-12-06: `STRATA_ATTN_LANECELL=0` ≈ 2× prefill) with R9700/gfx1201 data covering decode and the full suite. Main limitation: one machine, one model build, one engine version; the switch's effect on other models or cards is not tested here.

## Hardware and software

- GPU and VRAM: AMD Radeon AI PRO R9700, 32 GB (32,624 MiB visible), gfx1201 (RDNA4), one card; power limit unchanged (default).
- CPU: AMD Ryzen 9 7900X3D (12 cores, 24 threads); installed RAM: 64 GB (63.1 GiB); storage: Samsung SSD 990 EVO Plus 2 TB NVMe (D:).
- OS: Windows 11 (10.0.26300); GPU driver: 32.0.32015.16001; backend: HIP (`windows-x86_64-hip-rx9070` engine build).
- Strata: installed release build, not a git checkout: Control 0.1.79, q4-lite shape engine **0.1.79**, terminal 0.1.51.
- Background workloads: Windows desktop and one LLM-client session on the same server; no other GPU load recorded.

## Model and configuration

- Model: Qwen4-35B-A3B UD-Q8_K_XL (unsloth/Qwen4-35B-A3B-GGUF), prepared single-file trunk `trunk40-UD-Q8_K_XL.gguf` (38,811,802,752 bytes, sha256 `bfa3e92049721f81b4f7d9da30bfaee3b4c9b034591d185e11c96700a315929f`) + pack + shared 21.76 GB PLE/n-gram shard (sha256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`); experts are **Q8_0** (native GGUF, `gu_type 8`). Full provenance and hashes: see the companion report `2026-12-14-community-r9700-qwen4-strata-vs-gguf-decode` in this series.
- Served by the production launch config (context 262,144; KV int8; `--kv-resident 32768`; expert-cache auto → 6,571/10,240 slots; `--prefill 4096`; MTP + lookup drafting; vision on; `--vram-reserve-mib 1664`, `STRATA_SPEC_COST=1` — both applied earlier the same day and held constant across all arms). Each arm differs **only** by the tested override (env var or CLI arg), applied to a copy of that config with a fresh server per arm.
- Engine log evidence for the switch class (recorded per arm, `engine-log-excerpt.txt` in each arm folder):
  - Baseline (switch on): `strata: gfx12 (RDNA4): 12 exact speed switches on by default (STRATA_GFX12_DEFAULTS=0 turns them off; a switch you set is kept): GDN_HEAD GDN_PP GDN_CONVL2 GDN_NOY CVEC_FUSE ATTN_LANECELL ATTN_MERGE_V2 TSUM EXPDEC SMALL_UNR GR_Q32_G GR_Q8_PFS`
  - With `STRATA_ATTN_LANECELL=0`: `strata: gfx12 (RDNA4): 11 exact speed switches on by default (...): GDN_HEAD GDN_PP GDN_CONVL2 GDN_NOY CVEC_FUSE ATTN_MERGE_V2 TSUM EXPDEC SMALL_UNR GR_Q32_G GR_Q8_PFS` — the switch is dropped from the default list and the user-set value is kept; no warning, no answer-affecting note (it is in the exact class).

## Method

- Harness: fresh server per arm from a copy of the production config; `python tools/strata_bench.py --long --runs 2` (suite 1: chat ×3, fresh 4K/16K/32K prompts, agent session ×2), then a **132,828-token long-context probe** (64 generated tokens; above the engine's 28,672-token QSA block-scorer threshold). The probe always runs **after** the bench: a probe-first run pollutes the expert cache and inflates later prompt numbers.
- Arms (this report's tables): **B0** baseline (switch on, production config), **B1** `STRATA_ATTN_LANECELL=0`, **B1b** B1 rerun (replication, ~25 min later, same day), **C1** B1 + `--prefill 8192`.
- Also tested the same day and **not adopted** (data in `D:\...\ab-z2\` of the author's workspace; one-line results): `--prefill 8192` alone (B2: +9–10 % at 16K/32K over baseline, but answer-affecting note and no added value on top of `=0` per C1), `STRATA_PREFILL_CPU_SHARE_MAX=8192` (B3: similar magnitude, answer-affecting), `STRATA_PF_FUSED=1` (B4: prefill flat on Q8_0 experts — the switch targets IQ3_S/IQ3_XXS/Q2_0 formats — and answer-affecting), `STRATA_MMQ_KQ` (inert: K-quant formats only, our experts are Q8_0), `--spec 6` (worse: draft acceptance 87→78 %), `--kv-resident 98304` (flat, −208 expert slots).
- Per-arm data: `b0-baseline/`, `b1-attncell-off/`, `b1b-attncell-off-rerun/`, `c1-b1-prefill8192/` (each: `results.json`, `probe.json`, `engine-log-excerpt.txt`).

## Results

Median over the arm's runs; ranges are min–max. Chat/agent decode in tok/s, prompts in tok/s, TTFT in seconds.

| Arm | Configuration | Chat decode | 4K prompt | 16K prompt | 32K prompt | Agent-session decode | 132K probe decode | 132K probe TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | default (`ATTN_LANECELL` on) | 111.2 (106.4–150.2) | 1348 (1347–1349) | 1182 (1180–1184) | 1148 (1148–1149) | 156.2 | 95.2 | 117.8 |
| B1 | `STRATA_ATTN_LANECELL=0` | 114.0 (110.3–136.1) | **3270 (3232–3308)** | **3171 (3157–3186)** | **3075 (3066–3084)** | **230.2** | **122.7** | **44.4** |
| B1b | `=0`, rerun | 133.2 (120.7–140.5) | **3270 (3232–3307)** | **3180 (3165–3195)** | **3079 (3074–3083)** | **202.4** | **121.4** | **44.3** |
| C1 | `=0` + `--prefill 8192` | 114.4 (104.9–143.1) | 2706 (2700–2713) | 3242 (3227–3256) | 3153 (3145–3161) | 194.9 | 122.0 | 43.5 |

Notes:

- Agent-session decode = median of two independent sessions' medians (each session: system turn + 5 follow-up turns of ~1,500 words). Chat decode carries ±10 % run-to-run variance on this machine (B1 vs B1b: 114.0 vs 133.2); the prompt, TTFT and probe numbers replicate to <1 % (B1 vs B1b), and the agent gain (+30–47 %) is far outside the variance.
- C1 (`--prefill 8192` on top of `=0`): 4K prompt −17 %, 16K/32K +2 %, probe TTFT −2 % (noise) → no consistent added value; chunk 4096 kept.
- The 132K probe decode numbers carry ±10 tok/s noise on this machine; reported as measured, single probe per arm.

## Correctness and limitations

- `STRATA_ATTN_LANECELL=0` is in the engine's **exact** switch class (answer-preserving; engine log excerpt above). The rejected alternatives (`STRATA_PF_FUSED`, CPU-share) are approximate-class (the engine notes answers may differ slightly) — another reason they were not adopted.
- One machine (R9700/gfx1201, Windows 11), one model build (UD-Q8_K_XL native GGUF, Q8_0 experts), engine 0.1.79, one day. Generalisation to other cards/models not tested.
- Speed only; no correctness or expected-answer check was run (all suite requests returned successfully).
- The baseline arm (B0) already included the two same-day tuning steps `--vram-reserve-mib 1664` and `STRATA_SPEC_COST=1` (quantified separately: +6 % chat, +16 % agent, and elimination of a VRAM-eviction worst case); they were held constant across all arms, so the `ATTN_LANECELL` effect above is isolated.