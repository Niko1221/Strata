# Community benchmark on NVIDIA GeForce RTX 5070 Ti — Qwen4-35B-A3B Q4_K_M, lookup vs MTP

Measured on 2026-12-04. Two configurations on the SAME machine and engine: prompt-lookup
speculation (`--spec 2`, no neural drafter) versus a neural MTP draft layer packed from the
**Q4_K_M** GGUF sidecar with `qwen4_mtp_rt.py` (PR #7786). To our knowledge this is the first
published run of #7786's non-Q8_0 GGUF MTP path on a third-party Q4_K_M sidecar — the PR author
noted it "have not been tested against a third-party non-Q8_0 MTP file yet". It loads and runs,
quality probes unchanged, decode +20-25%.

Speeds below are the engine's own timings (`tools/strata_bench.py --long --runs 3`, medians with
ranges). A separate internal wall-clock A/B with correctness probes is included as supporting data.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5070 Ti, 16303 MiB VRAM; PCIe gen4 x16; power limit 300 W; driver 580.196.07; CUDA 13.0.
- CPU: AMD Ryzen 5 7600X (6 cores / 12 threads); RAM 61.7 GiB; storage NVMe.
- OS: Linux 6.8.0-149-generic.
- Engine: Strata 0.1.73, source build from PR #7774 head `ac85058ca`, `-DSTRATA_GEOMETRY=q4_lite
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=120`, CUDA 13.0.88.
  Frontend: suite 0.2.23 `terminal/serve`. Not an official release (latest release v0.2.25 has no qwen4).
- MTP pack tool: PR #7786 head `0eed9de89` (`terminal/tools/qwen4_mtp_rt.py`).
- Background workloads: not recorded; GPU near idle after the run (power_draw 251 W, temp 54 C).

## Model and configuration

- Model: Qwen4-35B-A3B (`qwen4exp`), Unsloth GGUF, Q4_K_M. 40 trunk blocks + 1 nextn (MTP) layer.
- Trunk-view: `qwen4_split_gguf.py` → 40-block trunk (21927607936 B); PLE `per_layer_token_embd`
  served from the official Q4_K_M shard via `--ple-gguf`.
- MTP sidecar: `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (1288913120 B, sha256
  `f77f351497d0f9143b8164a20170468715b77265370f75b5bc06e08c78e54330`), 32 tensors, `blk.40.*`,
  256 experts width 512, merged `hc_*_down_inject` BF16.
- MTP runtime pack (IQ4_NL): `qwen4_mtp_rt.py --gguf <sidecar> --out mtp-rt-iq4nl --experts iq4_nl`.
  `experts.bin` 452984832 B (sha256 `e0bc5eae8911221384ca61eee60efdea6b600b643f2b7a3deb492311b7da252e`),
  `dense.bin` 67713024 B (sha256 `ee45848a2d398c890fee2af5aa9a66376e7257869b80f11222e9b827ffc744ea`).
  `experts.txt`: format native, gu_type 20 (IQ4_NL), d_type 20, n_expert 256, n_embd 2048, n_ff 512,
  blob_bytes 1769472. RMSNorm written F32 without re-applying the Gemma +1.0 offset (already in GGUF).
- Context 131072; parallel slots 1; thinking off for the speed suite; temperature 0.

```text
# lookup (before)
strata --pack pack-trunk40 --native qwen4-35b-a3b-trunk40.gguf --native-dense-gguf qwen4-35b-a3b-trunk40.gguf \
  --ple-gguf Qwen4-35B-A3B-Q4_K_M.gguf --expert-profile expert-profile.bin --expert-cache auto \
  --prefill 4096 --max-context 131072 --kv int8 --spec 2 --vram-reserve-mib 512 --conversation-cache-mib 8192
# MTP (after) — same, plus:
  --mtp mtp-rt-iq4nl --spec 4 --spec-min-p 0.5 --mtp-hnorm stream
```

Environment: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_NO_ARENA_THP=1`. Sanitized configs attached.

## Method

`python terminal/tools/strata_bench.py --config <cfg> --port <p> --gpu 0 --long --runs 3` against the
HTTP API; the benchmark starts/stops the server, model loading not timed, one warm-up chat + 1K prompt
discarded, every prompt carries a unique tag (no cache help on fresh-prompt tests). Suite: short chat
(3 questions, 100 new tokens), 4K/16K/32K fresh word-list prompts (24 cap), agent session (system + 4
tools, 5 turns adding ~1500 words each, continuing from the model's own replies, 64 cap). Medians of 3.
Both configurations run back-to-back on the same card, same engine binary, same suite.

Supporting internal A/B (`internal-ab-bench.sh`, wall-clock `curl time_total`, 3 runs/probe): pp ~50k
(50345-token haystack, unique nonce each run), pp ~4k, tg 256 (Fibonacci), plus correctness probes.

## Results

Engine timings, medians (min-max), tok/s unless noted:

| Configuration | short chat decode | agent decode | 4K prompt | 16K prompt | 32K prompt | chat TTFT s | agent TTFT s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lookup `--spec 2` | 143.9 (140.4-148.9) | 152.2 (141.8-153.8) | 4541.9 (4515.3-4571.3) | 5105.7 (5098.4-5108.6) | 5158.8 (5117.2-5168.1) | 0.16 (0.15-0.20) | 0.72 (0.51-1.40) |
| MTP IQ4_NL `--spec 4` | 172.9 (161.1-192.4) | 190.2 (175.7-203.9) | 4490.1 (4299.9-4511.8) | 5041.0 (5018.4-5050.0) | 5076.2 (5071.8-5106.2) | 0.17 (0.16-0.19) | 0.72 (0.51-1.41) |
| delta | **+20.2 %** | **+25.0 %** | -1.1 % | -1.3 % | -1.6 % | ~ | ~ |

- MTP draft acceptance (chat, from `results-mtp-iq4nl.json` `drafts_accepted/drafts_offered`):
  **456/609 = 74.9 %**. Per-request draft counts are in the JSON.
- Draft layer VRAM (engine log): `draft layer loaded (native IQ4_NL/IQ4_NL), 657 MiB of VRAM
  (experts 432, dense 61), files read in 0.27 s`. Net process VRAM +34 MiB vs lookup
  (15210 → 15244 MiB, `nvidia-smi --query-compute-apps`): `--expert-cache auto` gives up slots.
- Agent conversation cache hit 70.7 % both configs; re-read 5 tokens/session both.
- Internal wall-clock A/B: tg Fibonacci 147.4 → 178.2 tok/s (**+20.9 %**); pp ~50k 4491.6 → 4408.4;
  pp ~4k 3005.9 → 3057.6. Engine decode on Fibonacci tg: 193.5 tok/s, drafts accepted 135/224 (60 %).

## Correctness and limitations

Correctness (internal A/B, IDENTICAL on both configs):
- 21 × 4 = **84** / 84.
- Fibonacci F30-F35 = 832040, 1346269, 2178309, 3524578, 5702887, 9227465 — all correct both sides.
- Needle in a 50k-token haystack = **BRUME-42** found both sides (finish=stop).
- Anti-cache verified: prompt_tokens = 50345 on EVERY pp50k run (both configs).

Limitations:
- PRs #7774 and #7786 are unmerged; code is moving. Engine is a source build (`ac85058ca`), not a release.
- Source sidecar is Q4_K_M (already lossy); the IQ4_NL pack re-quantizes it. A Q8_0 pack was also built
  (855638016 B experts) but NOT benched here. Acceptance may differ from a Q8_0-source pack.
- Mono-request (slots 1), 3 runs/config, one session; no long soak, no multi-slot/concurrency.
- `ADAPT_FETCH` is on for ≤16 GiB cards: not bit-for-bit deterministic (quality probes correct, not bit-exact).
- Speed suite + 3 correctness probes, not a full quality evaluation. Background load not recorded.
- The non-Q8_0 dense path of #7786 (dequantize-and-requantize) was exercised here for the first time on a
  Q4_K_M sidecar; it loaded and ran without error, but this is a single hardware/quant data point.

Per-request data: `results-lookup.json`, `results-mtp-iq4nl.json`. Engine logs: `engine-log-lookup.txt`,
`engine-log-mtp-iq4nl.txt`, `engine-log-mtp-iq4nl-full.txt` (includes the draft-layer-loaded line and
per-request draft acceptance). Pack build steps and hashes: `mtp-pack-provenance.md`.