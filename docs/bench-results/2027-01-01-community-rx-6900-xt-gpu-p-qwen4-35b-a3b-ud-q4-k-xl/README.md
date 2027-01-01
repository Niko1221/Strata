# Community benchmark: Qwen4-35B-A3B UD-Q4_K_XL on an AMD Radeon RX 6900 XT (RDNA2, gfx1030) in a Windows 11 Hyper-V VM with GPU-P

Measured twice on 2027-01-01 with `tools/strata_bench.py` (suite 1, three runs per test in each suite run; medians with ranges). The two suite runs agree within about 2.5% on every metric; both are reported in full (`results-run1.json`, `results-run2.json`) — neither is cherry-picked. Speed only: no correctness check was run. To our knowledge this is the first community report from a Windows Hyper-V GPU-P guest; related: #12036.

**Note on hardware detection:** the benchmark's machine probe labels the run "CPU only": inside the VM `Win32_VideoController` reports no usable VRAM (AdapterRAM 0) and the storage is a virtual disk, so the tool could not name the GPU. The model ran on the GPU: the engine reports its own VRAM allocations (9,065 MiB expert cache, 692 MiB free VRAM at start) and GPU-class speeds. The hardware lines below were filled in from the machine after the runs; every measured number in this report is the tool's untouched output.

## Hardware and software

- GPU: AMD Radeon RX 6900 XT 16 GB (RDNA2, gfx1030), GPU-P partition of a Windows 11 Hyper-V guest. VRAM size not read by the tool inside the VM; the engine reported a 9,065 MiB expert cache (4,558 of 10,240 expert slots), 692 MiB free VRAM, and `pcie_frac 0.25`
- CPU: AMD Ryzen 9 5950X 16-Core Processor, 8 cores / 16 threads visible (VM vCPUs); installed RAM: 80 GB; storage: Msft Virtual Disk (virtualized), backed by an iSCSI NAS (1 Gbit) on mechanical HDDs in RAID 5
- OS: Windows 11 Enterprise, build 26300, inside a Microsoft Virtual Machine (Hyper-V); GPU driver: not read (the VM lists the Microsoft Hyper-V video driver, 10.0.26100.1150)
- Strata: project 0.1.99, commit not a git checkout; engine 0.1.99 — a self-built gfx1030 HIP distribution (the bench folder is labelled 0.2.47), not an official release binary
- Background workloads: not recorded; a VMware Workstation VM was in use on the host around the measurement window; GPU power limit not read

## Model and configuration

- Model and quantization: `Qwen4-35B-A3B` `UD-Q4_K_XL` (reported by the engine as `qwen4-35b-a3b-ud-q4_k_xl`)
- Settings: the server's own configuration, unchanged between the two runs; thinking off for the suite; temperature 0. From the engine at run time (identical in both runs): KV int8, `kv_resident` 32,768; expert cache 9,065 MiB (4,558 of 10,240 slots, 44.5%); RAM expert arena 20,400 MiB; drafting DFlash2, `spec 8`, `mtp_max 6`, lookup chain 3; prefill cap 4,096; conversation cache 13,824 MiB / 4 slots; 1 parallel slot; vision enabled
- Context: 1,048,576 tokens configured — past the model's trained 262,144, and no rope scaling was noted; every measured prompt was at most 16,058 tokens

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running on localhost, port 18093); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`). Corpus: `repo_docs` (09e89451be28)

The two suite runs are about 20 minutes apart on the same day, same server session: run 1 at 17:18 with VSCode open, run 2 at 17:39 with VSCode closed.

## Results

Medians (min–max over the requests of the suite run). `n` counts requests that returned a token.

| Test | Run 1 (17:18) | Run 2 (17:39) |
| --- | --- | --- |
| chat decode tok/s (n=9) | 98.2 (87.6–149.1) | 97.1 (89.7–139.4) |
| chat first token s (n=9) | 0.402 (0.367–0.434) | 0.407 (0.366–0.441) |
| 4K prompt tok/s, fresh (n=3) | 1,577.0 (1,529.0–1,605.6) | 1,572.2 (1,540.2–1,584.0) |
| 4K first token s (n=3) | 2.624 (2.583–2.705) | 2.638 (2.613–2.685) |
| 16K prompt tok/s, fresh (n=3) | 1,619.1 (1,510.9–1,652.3) | 1,612.9 (1,611.2–1,628.6) |
| 16K first token s (n=3) | 9.978 (9.765–10.701) | 10.003 (9.910–10.042) |
| agent turn decode tok/s (n=15) | 110.6 (97.6–122.5) | 113.2 (102.1–119.5) |
| agent turn first token s (n=15) | 2.557 (2.428–5.185) | 2.543 (2.407–5.106) |
| agent conversation-cache hit % (n=3) | 69.49 | 69.50 |
| agent earlier-turn tokens re-read per session (n=3) | 564 (562–564) | 562 (562–562) |

Prompt sizes: chat 54–62 tokens; 4K tests 4,020 tokens each, 0 reused; 16K tests 16,058 tokens each, 0 reused; agent sessions end at 15,950–15,962 prompt tokens with about 15,174 new file tokens read once. DFlash2 draft acceptance on short chat (`drafts_accepted`/`drafts_offered`, per request): 38.4–85.7% across the 18 chat requests of the two runs (min 43/112 and max 78/91, both in run 1); per question the medians are 79.7% / 47.3% / 44.6% (six requests each across both runs), and per run 50.5% (run 1) / 48.0% (run 2) — the spread follows the question, not the run.

### Agent session detail (run 1, turn by turn)

| Turn | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 314.6 | 1.775 | 97.0 |
| 1 | 5509 | 0 | 5509 | 1108.0 | 5.05 | 100.5 |
| 2 | 7043 | 5572 | 1471 | 617.6 | 2.428 | 112.6 |
| 3 | 10327 | 7096 | 3231 | 1313.9 | 2.504 | 111.1 |
| 4 | 12762 | 10379 | 2383 | 951.0 | 2.554 | 108.1 |
| 5 | 15962 | 12817 | 3145 | 1225.7 | 2.621 | 99.9 |

Run 2 follows the same shape (first turn 1.78–1.79 s; cache hit 69.5% in all three sessions of both runs).

Per-request data: `results-run1.json` and `results-run2.json`. No engine log: the server was already running when each suite started, so the tool did not capture engine start-up lines.

## Comparison with published reports (external references, not measured here)

Same model family (Qwen4-35B-A3B), from `docs/COMMUNITY_BENCHMARKS.md`:

| Setup | Chat decode | Agent decode | 4K prompt | 16K prompt |
| --- | ---: | ---: | ---: | ---: |
| **This report** — RX 6900 XT in a GPU-P VM, UD-Q4_K_XL, engine 0.1.99, server's own settings (run 1 / run 2) | 98.2 / 97.1 | 110.6 / 113.2 | 1,577 / 1,572 | 1,619 / 1,613 |
| RX 6800 XT bare metal (Linux NixOS), Balanced native pack, engine 0.1.97 (`2026-12-29-community-rx-6800xt-qwen4-35b-a3b-balanced`) | not reported | 80.9 | 1,594 | 1,700 |
| RX 6900 XT bare metal (Linux), custom build with 7 gfx1030 patches, Q6_K derivative, ~half the experts on CPU (`2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k`) | 103.8 | 107.9 | 2,105 | 2,457 |
| Radeon VII (gfx906), UD-IQ3_XXS (`2026-12-04-community-radeon-vii-qwen4`) | 49.9 | — | 479 | 515 |

The engine versions and packs differ between rows (0.1.99 here vs 0.1.97/0.1.75.x elsewhere; the 6900 XT row is a heavily patched custom build), so the comparison is indicative only. The prefill of this report sits next to the other RDNA2 (gfx1030) row; #12878 reports an RDNA2 prefill regression in engine 0.1.99 vs 0.1.98 on an RX 6700 XT — not verified on this setup, but the engine version matches, and it is a reason not to read the ~1,600 tok/s prefill as a hardware ceiling.

## Correctness and limitations

- This is a speed suite: no correctness, needle or quality check was run. The agent conversation uses the model's own replies, so token counts differ a little between runs.
- The machine is a VM with GPU-P: the results include virtualization overhead and a virtualized storage path, and the engine reported `pcie_frac 0.25`. Only 44.5% of the experts fit the VRAM cache; the rest run from the RAM expert arena (20,400 MiB, about the whole expert set at this quantization), so prompt processing should not read experts from storage once warm — disk activity during the measured prompts was not recorded, and the suite's warm-up and repeated runs leave the model files in the guest's 80 GB of RAM. The storage backend (1 Gbit iSCSI on HDD RAID 5) would matter mainly for model loading, cold starts and very long prompts, none of which this suite measured.
- The 1,048,576-token context is configured past the model's trained 262,144; nothing here tests long-context quality, and no request went past 16,058 prompt tokens.
- GPU driver version, power limit and background load are not recorded; a VMware Workstation VM was in use on the host around the runs. Background load was not isolated as a variable between the two suite runs.
- These are not standard `strata bench run` results: they come from `tools/strata_bench.py` suite 1 against an already-running server, which the guide treats as valid but non-standard.
- The hardware section was added after the runs (see the note at the top): the benchmark's own probe could not read the GPU inside the VM.