# Community benchmark: RTX 5080 (sm_120), Qwen4-35B-A3B custom GGUF — engine 0.1.76 vs 0.1.79 across the December 19 update, and why the chat-decode gap was the server's age

Measured on 2026-12-19 (Linux, `tools/strata_bench.py --long`, 3 runs per test, medians) on one box serving a
custom-label `Qwen4-35B-A3B-abliterated UD-Q4_K_M` GGUF (the #8092/#8472 case) with MTP `--spec 3 --spec-min-p 0.5`
and the #8698 opt-in combo in a systemd drop-in. Six arms around `strata update` (q4_lite engine 0.1.76 → 0.1.79,
control 0.1.76 → 0.1.85, strata 0.2.35, feed sequence 160) and the rollback that followed. Written up in
[#10320](https://github.com/Niko1221/Strata/issues/10320); every arm's own tool-generated report and per-request
`results.json` (including `drafts_accepted`/`drafts_offered`) are in the subfolders.

Speed only: no correctness or quality gate was run here (see Limits).

## Verdict

**The update buys nothing measurable on this machine**: fresh-vs-fresh (B/C vs D/E, same control, same day),
prefill at 16K/32K is equal within ±0.5%, 4K is -1.5 to -1.8% on 0.1.79, decode is equal inside the warm-state
noise, and the MTP draft acceptance rate is the same in every arm (79.1-81.8%). The box stays on 0.1.76 + combo.

**The apparent chat-decode "regression" (A 229.7 vs B-E ~170-180) is server age, not software**: a fresh-server
run of the same suite on December 8 — same engine, no conversation-cache flag at all — measured 180.6, and today's
E2 (control 0.1.85 + engine 0.1.76 + combo, ~1.5-2 h of serving traffic) climbed back to 192.4 with a 242.0 top
sample. Decode on this stack warms with sustained load; arm A was an 11-day-old server. Bench a warmed server, or
report the server age with the numbers.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5080, 16 GiB VRAM (GB203, sm_120), driver 620.85.02; CPU AMD Ryzen 7 9700X, 60.4 GiB RAM
- OS: CachyOS, Linux 7.3.8-1-cachyos (the same kernel on both measurement days)
- Strata Terminal 0.2.28; control 0.1.76 (arm A) / 0.1.85 (arms B-E2); q4_lite engine `linux-x86_64-cuda-cuda13`
  0.1.76 / 0.1.79 from the signed feed; generic engine 0.1.73 / 0.1.84 (not used by this profile)
- The server is the one serving this machine's agent sessions; the bench runs against its HTTP API (`--url`),
  thinking off for the suite, temperature 0, one tool copy (`strata_bench.py` + its imports, frozen before the update)
  for every arm

## Model and configuration (identical in every arm apart from the versions and the drop-in)

- SC117 `Qwen4-35B-A3B-abliterated UD-Q4_K_M` GGUF, custom label `qwen4-35b-a3b-custom-sc117-qwen4-abl`,
  native experts + `--expert-profile`, `--expert-cache auto`, `--kv int8`, `--max-context 1048576`,
  `--kv-resident 32768`, `--rope-scaling yarn --rope-scale 4`, `--prefill 4096`, `--vram-reserve-mib 512`,
  MTP runtime folder with `--spec 3 --spec-min-p 0.5`, CPU picture reader on
- Combo drop-in (arms A, B, D, E, E2): `STRATA_SM120_PERF=1 STRATA_PF_MXFP8=1 STRATA_PF_MXFP8_MIN_N=512
  STRATA_QSA_SPLIT_ATTN=1 STRATA_DENSE_I8_TC_MIN_T=5`; arm C ran 0.1.79 with the drop-in removed
- The conversation-cache flag differs by arm because control computes it from the free RAM at start: arm A's
  December 8 start got no `--conversation-cache-mib` (budget under the engine's 8 GiB cap), the 0.1.85 starts got
  10240-10496 MiB. December 8 shows the flag does not move decode (180.6 absent vs 185.7 present, both fresh).

## Results (medians; per-request data and ranges in the subfolders)

| Arm | Engine / control | Combo | Server age at bench | chat dec tok/s | chat TTFT s | 4K pf tok/s | 16K pf tok/s | 32K pf tok/s | agent dec tok/s | agent TTFT s | MTP drafts accepted |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.1.76 / 0.1.76 | on | 11 days | 229.7 (193.2-244.9) | 0.16 | 7103.7 | 7566.3 | 7514.4 | 317.9 | 0.42 | 485/593 = 81.8% |
| B | 0.1.79 / 0.1.85 | on | fresh (~10 min) | 179.8 (137.4-228.6) | 0.23 | 6841.4 | 7480.3 | 7423.9 | 262.9 | 0.36 | 495/617 = 80.2% |
| C | 0.1.79 / 0.1.85 | off | fresh | 168.6 (132.3-225.5) | 0.22 | 6821.7 | 7409.9 | 7322.6 | 425.2 | 0.37 | 480/607 = 79.1% |
| D | 0.1.76 / 0.1.85 | on | fresh (rollback) | 172.8 (136.5-211.7) | 0.22 | 6943.0 | 7448.7 | 7418.6 | 450.4 | 0.37 | 487/616 = 79.1% |
| E | 0.1.76 / 0.1.85 | on | fresh, re-run | 175.9 (129.3-199.0) | 0.23 | 6968.3 | 7486.6 | 7426.7 | 315.1 | 0.36 | 477/598 = 79.8% |
| E2 | 0.1.76 / 0.1.85 | on | ~1.5-2 h warm | 192.4 (129.5-242.0) | 0.22 | 6950.2 | 7525.2 | 7438.6 | 313.3 | 0.37 | 487/598 = 81.4% |

December 8 cross-check (same suite, same box, fresh servers, engine 0.1.76): no combo 185.7 chat decode / 6943.0 4K /
7429.1 16K / 7342.4 32K; with combo 180.6 / 7008.4 / 7486.2 / 7417.0 — the fresh-server chat-decode band, and the
combo's agent-decode win of that day (226.3 → 243.0) reproduces in scale but not in today's noisy agent cells.

## Limits

- **Parity is not measured here.** The combo includes Tier-2 parts (MXFP8 prefill per #7813, 22-bit Ozaki split
  attention); the repo keeps them opt-in until a gate shows them bit-exact. No KLD or needle gate was run.
- Arms B/C (0.1.79) were benchmarked cold; a warm 0.1.79 was not measured before the rollback, so "0.1.79 warm ==
  0.1.76 warm" is inferred from the equal cold numbers and the equal acceptance rates, not measured end-to-end.
- The agent-decode cells are noise-dominated on this box today (ranges 186-496 overlap across every arm); the
  decode verdicts rest on the chat cells, the acceptance rates and the E2 warm climb.
- One machine, one model, one context size per test; the three arms of December 8 (#8698) are the comparable
  engine-update report for the combo switches themselves.
- The `strata update` kept the previous engine packages (0.1.76, 0.1.73) for `strata components rollback`; the
  losing 0.1.79/0.1.84 are still installed on the box for a round-trip re-test.