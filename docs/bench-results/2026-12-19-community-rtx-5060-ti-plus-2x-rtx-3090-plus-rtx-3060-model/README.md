# Community benchmark on NVIDIA GeForce RTX 5060 Ti + NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3060

Measured on 2026-12-19 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run. The model ran on the **two RTX 3090s** (peer-direct); the RTX 5060 Ti ran a different model and the RTX 3060 was idle (see Background workloads).

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5060 Ti + NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3060, 76 GiB VRAM
- CPU: Intel(R) Xeon(R) W-1350 @ 3.30GHz (? cores, 12 threads); installed RAM: 123.3 GiB; storage: sda     MILAN II 1TB         usb; sdb     SD/MMC CRW           usb; sdc     WDC WD80EDBZ-11B0ZA0 usb; nvme0n1 INTEL SSDPEKNU020TZ  nvme
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: install 0.2.35. The measured engine is `strata-nemochonk` built from source at `main` `1503ce9f3` (`engine/src/nemochonk`, the GGUF-native multi-GPU engine), out-of-tree CMake+Ninja build, CUDA 13.5 toolkit, `sm_86` only — not a release binary. The release `strata-nemochonk` 0.1.85 (ncx) is a different engine; see Field notes.
- GPU detail (after the run, near idle): power_limit_w=180.00, power_draw_w=7.90, pcie=gen1 x8, pstate=P8, temp_c=37
- GPU detail (after the run, near idle): power_limit_w=225.00, power_draw_w=222.98, pcie=gen3 x4, pstate=P2, temp_c=67
- GPU detail (after the run, near idle): power_limit_w=225.00, power_draw_w=195.85, pcie=gen3 x4, pstate=P2, temp_c=53
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=10.70, pcie=gen1 x4, pstate=P8, temp_c=39
- Background workloads: a second Strata server (Qwen4-35B-A3B `ud-iq4_xs`, 15.2 GiB on the RTX 5060 Ti) was loaded and serving agent traffic for the whole suite. It shares system RAM and PCIe roots with the measured engine, but not the model's two cards. The RTX 3060 was idle.

## Model and configuration

- Model and quantization: NemoChonk-Nano-95B-A7B (Mistral 5 Nano preview; 95.2B MoE, 6.7B active) — unsloth `NemoChonk-Nano-95B-A7B-Preview-GGUF` **UD-Q4_K_XL** (2 shards, 53.4 GB) plus the separate **mtp-Q8_0** MTP draft (3.53 GB); all three files sha256-verified
- Context: 262144 tokens; parallel slots: 1
- Settings: hand-configured launch (not an install preset); thinking off for the suite; temperature 0. Exact command:

  ```
  CUDA_VISIBLE_DEVICES=0,1 strata-nemochonk \
    --model …/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
    --mtp 1 --mtp-gguf …/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --mtp-depth 2 \
    --gpus 1 --peer-device 1 --peer-direct 1 --elastic 1 --promote 3 \
    --ctx 262144 --port 8091 --host 127.0.0.1 --served-model-name mistral-5-nano
  ```

  Note `CUDA_VISIBLE_DEVICES=0,1`, not `1,2` — on this machine the CUDA enumeration order differs from the `nvidia-smi` index order (Field notes). Expert pool: primary 3090 17.33 GiB (37.5% of expert slots) + peer 3090 22.75 GiB (49.2%) = **86.7% static VRAM residency**, 23.47 GiB of experts in host RAM.

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 33 (30-39) | 0 | 100 (100-100) | 9 | not measured | 116.1 (96.5-131.6) | 0.11 (0.10-0.20) |
| 4K prompt, fresh | 4086 (4086-4086) | 0 (0-0) | 24 cap | 3 | 1905.1 (1675.3-1913.9) | not measured | 2.16 (2.15-2.45) |
| 16K prompt, fresh | 16226 (16226-16226) | 0 (0-0) | 24 cap | 3 | 1881.0 (1873.3-1894.2) | not measured | 8.64 (8.58-8.68) |
| agent session, follow-up turns | 9540 (9540-9541) at the last turn | see below | up to 64 | 3 | see below | 148.5 (107.1-156.8) | 1.17 (1.10-1.21) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 68.6 % (68.6-68.6); earlier-turn tokens read again per session: 296 (296-297) (earlier turns that the cache did not hold; the 8900 (8900-8900) new tokens of the files are read once); first turn (nothing cached) first token: 0.43 s (0.41-0.47). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 354 | 0 | 354 | 780.45 | 0.47 | 92.4944 |
| 1 | 2164 | 352 | 1812 | 1651 | 1.12 | 109.471 |
| 2 | 4008 | 2162 | 1846 | 1591.72 | 1.183 | 148.909 |
| 3 | 5852 | 4006 | 1846 | 1558.22 | 1.208 | 148.479 |
| 4 | 7696 | 5850 | 1846 | 1612.61 | 1.168 | 156.224 |
| 5 | 9540 | 7694 | 1846 | 1586.63 | 1.187 | 149.372 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Field notes: failed arms on the released engine, and two tooling findings

**Baseline arm — release ncx engine 0.1.85 (Strata 0.2.35), Ultra `.strata`, 1×3090**, same tool, 3 runs:
chat decode **17.80** tok/s; 4K prompt **710.70**; 16K **818.10**; agent TTFT **9.46 s**; agent cache hit **27.6%**.
The configuration above is **6.5×** the baseline's decode and **2.3–2.7×** its prefill on the same model family.
Baseline root cause: 26% expert residency, the rest streamed from pinned RAM over PCIe Gen3/4 x4 links
(measured 2.75–3.7 GiB/s host-to-device).

**The release ncx engine cannot run MTP on a single 24 GB card (either build).** With the sha256-verified
DMTP5 shard on disk and `--mtp on`:
- Ultra + vision-gpu: OOM at vision load. Ultra + vision-off: `cudaMalloc 192.00 MiB failed: out of memory`
  after READY. Compact + vision-off: the same 192 MiB OOM.
- The engine's 3090 arch table reserves 0.375 GiB and defaults drafting off; the planner fills VRAM with the
  expert pool first (Compact: 12.73 GiB), leaving no room for the ~1.2 GiB drafter.
- Suggestion: reserve drafter space when MTP is requested, or fail at plan time with a clear message instead
  of OOMing at load time.

**Peer mode refuses Ultra on 2×3090** (expected behaviour, recorded for completeness): "the two cards cannot
hold all experts (experts 42.21 GiB, room 11.93 GiB on GPU0 + 22.44 GiB on GPU1)". The GGUF engine's peer
expert tier is what makes 2×3090 viable for this model at all.

**Control plane: `strata launch --mtp on` is a silent no-op without a pre-downloaded DMTP5 shard.**
`runner.py` appends `--dmtp5 FILE` only when `companion_of(model, DMTP5_FILE)` finds the shard already on disk;
the launch path never downloads it. A warning, or auto-fetch, would save a debugging cycle.

**Device-index trap (rig-dependent, cost about an hour).** On this machine the CUDA device enumeration order is
not the `nvidia-smi` index order. `CUDA_VISIBLE_DEVICES=1,2` — nvidia-smi's two 3090s — gave the engine
{RTX 3090-B, RTX 5060 Ti}: the peer context (278 MiB) landed on the 5060 Ti (a card another model was
serving) while the intended second 3090 stayed empty, silently dropping expert residency to 37.5%.
`CUDA_VISIBLE_DEVICES=0,1` selects both 3090s. The engine's plan lines print device name + SM version but not
PCI bus ID or UUID; printing bus IDs would let users map engine indices to physical slots without trial and
error on multi-GPU rigs. Filed as #10396.

**`tools/strata_bench.py` cannot benchmark the nemochonk engine as shipped.** `is_strata()` requires
`service == "strata"` in `/health`; the engine returns `{"status":"ok","arch":"nemochonk",…}` (no `service`
key), so the tool prints "No Strata server answers" against a healthy, serving server. Workaround used: a
one-line local patch accepting `arch == "nemochonk"`. Suggestion: accept the nemochonk health shape, or add
`"service":"strata"` to the engine's health payload. Filed as #10395.

**Comparison with the dev report** (`docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md`,
2×3090 @ PL 280 W, `--expert-profile off`, ctx 262272): our agent decode **148.5** and chat decode **116.1**
land on their ladder — their cold MTP d=2 peer-direct runs decode 111.5–116.1 tok/s across 2K–32K
(acceptance 69–80%), and `--elastic 1` + warm expert-profile at full 256K reaches 147.55 decode /
1,221.57 prefill. Our warm-suite 4K/16K prefill (1,905/1,881) is above their cold-MTP prefill (940–1,018 at
2K–32K); ours is measured warm after calibration, theirs cold at full context. MTP acceptance here: 83.3%
(first request, server log). Their "VRAM Hit%" (91.7–94.2%) is a dynamic sweep metric; our 86.7% is static
pool occupancy — not directly comparable. Cards here are capped at 225 W (vs their 280 W) with no visible
shortfall at these lengths.

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 73 s.
