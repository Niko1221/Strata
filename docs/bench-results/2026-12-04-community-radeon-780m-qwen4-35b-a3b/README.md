# Community benchmark: Qwen4-35B-A3B Compact on the Radeon 780M (gfx1103)

Measured on 2026-12-04 with `tools/strata_bench.py` (3 runs per test, medians with ranges; speeds are the engine's own timings, first-token
times are measured by the client over HTTP). Speed only, apart from the quality check below. 0.2.26 and 0.2.27 do not offer Qwen4-35B-A3B on
gfx1103; these runs use `strata-q4-lite` built for gfx1103 from source.

## Hardware and software

- GPU: AMD Radeon 780M (gfx1103, integrated; shares the system memory, 8 GiB set as VRAM in the firmware, the rest reached through GTT)
- CPU and memory: AMD Ryzen 7 255 (8 cores, 16 threads), 60 GiB DDR5 (two SO-DIMMs), NVMe SSD
- OS: Fedora 45, kernel 7.3.4; ROCm 10.1 in Docker (`rocm/dev-ubuntu-24.04:10.1.0-full`), engine built with
  `-DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1103`
- Model: Qwen4-35B-A3B-Compact.strata + Qwen4-35B-A3B-PLE-Q4.gguf + Qwen4-35B-A3B-MTP.strata (SHA-256 as pinned in 0.2.26)
- Run: `strata-q4-lite --serve --max-ctx 32768 --kv int8`, served by `terminal/serve/server.py`; thinking off for the suite, temperature 0.
  All 10,240 experts are resident (8.00 GiB), load about 7 s.

## Results

| Run | Engine | chat decode | 4K prompt | 16K prompt (first token) | agent decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [stock](stock/README.md) | v0.2.26 source, no MTP | 21.3 tok/s | 146.2 tok/s | 141.8 tok/s (113.3 s) | 20.5 tok/s |
| [mtp-fix](mtp-fix/README.md) | main (0.2.27) + the `--serve` MTP fix, `--mtp MTP.strata --spec 1`, `STRATA_Q4_SPEC_WIN=eager` | 25.2 | 137.4 | 131.4 (122.2 s) | 24.7 |
| [all-switches](all-switches/README.md) | the 780M branch (all pull requests below), MTP `--spec 1` | 26.1 | 321.4 | 321.4 (50.0 s) | 23.8 |

The same day, main (0.2.27) with `--mtp` but without the fix decoded at 20.6 tok/s (chat) and 19.9 (agent): the server never drafted.

`all-switches` environment: `STRATA_Q4_SPEC_WIN=eager STRATA_Q4_MTP_TAIL=1024 STRATA_HIP_WMMA=1 STRATA_Q4_SMALL_ROWS=1 STRATA_Q4_SH_W2=1
STRATA_Q4_TRUNK_TILE=1 STRATA_Q4_MOE_TC_MODE=4 STRATA_GDN_FWD2=2`.

Each prompt switch on its own (CLI `--prompts`, 4096-token prompt, 3 runs, default 28.5-29.0 s): `STRATA_Q4_TRUNK_TILE=1` 19.8-20.0 s,
`STRATA_GDN_FWD2=2` 26.6-27.1 s, `STRATA_Q4_SMALL_ROWS=1` 27.8-28.0 s, `STRATA_Q4_SH_W2=1` 28.1-28.3 s.

## Quality

Next-token negative log-likelihood over 1024 teacher-forced positions of four repository documents (`--jobs`, top-256 logits): 3.206 for the
default path, 3.184-3.210 for every switch set above. The default path itself is not bit-identical run to run on this machine (KL 0.0009
between two default runs). MTP output (greedy) is identical to plain decoding on the four test prompts.

## Limits

- One machine, one model build (Compact), 32K context for the suite (the long-running Docker stack uses 256K).
- Not measured: Balanced and Ultra, other gfx11 cards, Windows, long-context needles.
- The GPU detector of the tool does not read amdgpu, so the per-run READMEs were edited by hand for the GPU line and the CPU name (the
  tool's privacy filter had replaced "Ryzen", the machine's host name).
