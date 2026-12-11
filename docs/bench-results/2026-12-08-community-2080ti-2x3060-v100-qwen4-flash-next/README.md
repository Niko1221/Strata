# Community benchmark: RTX 2080 Ti + 2x RTX 3060 + Tesla V100 (4-card layer split), Qwen4-35B-A3B and Qwen3.8 Flash-Next

Two kinds of measurement on my own server:

- **Standard benchmark**, 2026-12-11: `strata bench run` (draft protocol `strata-qwen38-thinking-v1-draft.1`) on four
  setups, each on a freshly started engine. The full output of each run is in [`standard/`](standard/). See
  [Standard benchmark](#standard-benchmark-strata-bench-run).
- **My own scripts**, 2026-12-06 to 2026-12-08: direct single-request timings (in `scripts/`), for decode, thinking
  decode and long prompts up to 1M context. These are not standard results. See [Results (my own
  scripts)](#results-my-own-scripts).

## Hardware

- GPUs used: RTX 2080 Ti 11 GB (sm_75), RTX 3060 12 GB (sm_86), RTX 3060 12 GB (sm_86), Tesla V100-PCIE 16 GB (sm_70),
  in that stage order. Every card is on a PCIe Gen3 x8 link; the engine's own probe reads 6.2-6.7 GB/s host to
  device.
- Two Tesla P100 16 GB in the same machine run a separate llama.cpp server (another model) the whole time. Qwen4's
  picture reader also sits on one of them, idle during these runs (no image requests).
- CPU Xeon W-2150B (10 cores, 20 threads, governor `performance`), 188 GB RAM, models on a local NVMe SSD.
- Linux 6.8.0-151-generic, NVIDIA driver 580.196.07, everything in Docker.

## Software

- Strata v0.2.27 (`117c554a8`) built from source with `tools/docker/Dockerfile.src` on CUDA 12.9.1 for
  `60;70;75;86`, plus two extra engine builds in the same image: the GGUF engine with `-DSTRATA_GEOMETRY=q4_lite`
  (Qwen4) and `strata-q4-lite`. Engine 0.1.74.2. The build needed `-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
  -DCMAKE_INSTALL_RPATH=$ORIGIN` added (#7894).
- The build tree was a clean checkout of the `v0.2.27` tag; the only extra file was the generated Dockerfile with the
  RPATH flags and the two extra builds. No tracked file was changed.
- The Swift row ran that image (`local/strata:0.2.27-cuda12-p100-v100-q4`) as built. Every Qwen4 row ran
  `local/strata:qwen4-vision-1`, which is that image plus one layer: two server-side Python files
  (`serve/qwen4_kind.py`, `serve/server.py`) patched so the picture reader starts on this quant (UD-Q6_K_XL is not in
  0.2.27's quant list) and `/health` reports pictures only when the engine was started with `--vision`. Nothing in the
  engine or the text path changed: both images carry the same engine files.
- One standard run (UD-IQ4_XS, fused-buffer fix) ran `local/strata:qwen4-vision-3`. This is `qwen4-vision-1` with
  the main engine rebuilt from v0.2.27 plus one prompt-reading change, fork commit
  [`82df26cb3`](https://github.com/Joe11221/Strata/commit/82df26cb3eae4f48639d3c715b873cc934b38b88)
  (`engine/src/prefill/prefill.cpp`, +18/-2). It decides the fused prompt kernel per card, so the RTX 3060s no
  longer use a buffer layout sized for the RTX 2080 Ti's plan. On this mixed split, stock 0.2.27 stops prompt reading
  with "the fused layout's MoE buffers are too small" unless `STRATA_PF_FUSED=0` is set. Upstream fixed the same bug
  differently in #7836 (v0.2.29). This run is not a stock engine.

  | File | sha256 | Used by |
  | --- | --- | --- |
  | `/opt/strata/q4gguf/strata` | `79d7af3ddc44a5289037f95f753c320309b0df4a9fbd520805d3d76583c8bced` | every Qwen4 row |
  | `components/engine/0.1.74.2-linux-x86_64-cuda-cuda12/strata`, stock | `9b1f4eff38a6b6b8d46fd30897019fd2c9f293a5db288ab4509564fd4f0d627a` | Swift rows; UD-IQ4_XS with `STRATA_PF_FUSED=0` |
  | same file with `82df26cb3` | `7782be1e10058d560c2aecaba65b6c73947d5f0fd1b481c28069cd71e7411b13` | UD-IQ4_XS, fused-buffer fix |
  | `strata-vision` (picture reader, idle in every run) | `5c7e271e87cca2f858319719ef904a8cc1b3c5606e194d4b8a14d3ce0a05c8f6` | all |

  For the standard runs I checked the engine's sha256 inside the running container before each run.

## Models

- **Qwen4-35B-A3B**, [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q6_K_XL`
  at revision `85a51187d937d87d799be9a10fa30732ee31432c`. Shard sha256s as Hugging Face lists them at that revision:
  `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d` (1 of 2) and
  `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` (2 of 2). I hashed shard 2 here and it
  matches. Shard 1 is no longer on this machine, so I could not hash it again. Prepared as in `docs/QWEN4_35B.md`:
  - **The trunk view** (`qwen4_split_gguf.py`): a single GGUF made from shard 1. It leaves out the built-in MTP
    block (`blk.40`) and the n-gram table, which the engine still reads from the original shard 2 with
    `--ple-gguf`. It splits three merged tensor kinds (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`)
    into their parts, as byte-exact slices of the source rows, with no re-quantization. It sets the layer count to
    40. The rest of the metadata is kept, including `qwen4exp.context_length` (1,048,576), the frequency base and the
    (absent) rope-scaling keys. This is why the standard results list `trunk40.gguf` with its own hash
    (`c7beaa4e...`), not Unsloth's file names.
  - **The pack** (`iq_pack.py --compat-bf16`): it stores 302 small Q8_0 tensors as BF16, because the engine reads
    those projections only in BF16. This rounds to nearest even, so at most 0.39% per value, and adds no precision.
    The 80 router tensors are exact: their F32 values are already BF16's. Experts and the attention projections the
    engine reads natively are not converted.
  - **The MTP drafter**: Unsloth's published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, re-laid out by `mtp_qwen4_rt.py`
    without re-quantizing. Its draft head is limited to `terminal/data/draft_vocab_en.bin` (40,525 tokens; the file
    is the repository's own, same sha256).
  - The uniform 40 x 256 expert profile (`make_profile.py`). Every expert fits in VRAM (10,240 of 10,240 pairs).

  No weights were changed beyond these steps.
- **Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_S** (two-shard GGUF) with a native-experts pack, the shipped expert profile and
  Strata's Q2_0 MTP drafter with its default draft vocabulary. About 16,800 of 24,576 expert pairs fit in VRAM. The
  files were downloaded on 2026-10-16, and I cannot name their source revision. Their sha256s are
  `9cdb79ad99ef066064628f13b67ace8ef077d02d9d3848a53b11d5c3cbe94332` and
  `04e1f010edbeacbce3a8948abf0044e858d73a37fc74a0e58abeeff98cbe4f0f`. They are **not** the IQ3_S files in the public
  [`ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF):
  - The file names, sizes and tensor layout are the same.
  - The sha256s match none of that repository's commits (there it is `46cb3996...` and `70ce6fb4...`).
  - In a byte comparison at 1,000 places per shard, the routed gate/up experts and the other sampled tensors match.
    Every sample in the expert down projections (`ffn_down_exps`) differs, and so does every sample in `ssm_out` and
    `attn_output`.

  So the Swift rows measure another build of this quant, not the published one. The Swift standard run's
  `model.revision` text says the files came from "a ukisai Swift repo that is no longer public". That was my
  guess when I started the run, and I have not confirmed it.
- **Qwen3.8-Flash-Next UD-IQ4_XS** (standard runs only),
  [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) at revision
  `f5d175de2cf7f720d45d6064019a81fcf056e986`: the four `UD-IQ4_XS` shards and the repository's Q8_0 engram table
  (`engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file`, sha256 `e3d76a2747c1fe53...`), used as `--ple-gguf` with
  `--ple-io ram`. The standard run hashed the four shards, and all four match Hugging Face's sha256s at that
  revision. The engram table matches as well. It gets a native-experts pack (`iq_pack.py`, no `--compat-bf16`), the
  shipped expert profile and Strata's Q2_0 MTP drafter. No weights or metadata were edited.

## Settings

The saved profiles are in `config/` and the exact config each run started with is in `config/runs/` (paths replaced
by placeholders). The parts of the saved profiles that matter most:

| | Qwen4 (`qwen4-q6-3s-agent-v7`) | Swift (`swift-iq3-agent-v4`) | UD-IQ4_XS (`fn-ud-iq4xs-agent`) |
| --- | --- | --- | --- |
| Slots x context | 3 x 371,712 | 3 x 262,144 | 3 x 178,176 |
| Layer split | `9,19,28` | `12,25,34` | `12,25,34` |
| KV | `int8`, `--kv-resident 20480` | `int8`, `--kv-resident 20480` | `int8`, `--kv-resident 20480` |
| Prompt chunk | `--prefill 1536` | `--prefill auto --prefill-pipe 12288` | `--prefill auto --prefill-pipe 12288` |
| Drafting | MTP, `--spec 2 --spec-min-p 0.5` | MTP, `--spec 3 --spec-min-p 0.5` | MTP, `--spec 3 --spec-min-p 0.5` |
| Decode | `--pipeline-windows 2`, `STRATA_PW_WITH_BATCH=1`, `STRATA_PIPELINE_HIT_MIN=0` | same | same |
| Other | `STRATA_EXP_MODE=8`, `STRATA_ARGMAX_ROWS_SM70=1`, `STRATA_PIPED_CONCURRENT=1`, `--pool-workers 10` | `STRATA_EXP_MODE=8`, `--pool-workers 9`, `--adapt-*` | `STRATA_EXP_MODE=8`, `--pool-workers 9`, `--adapt-*` |

The UD-IQ4_XS run on the stock engine used `config/runs/bench-fn-ud-iq4xs-stock.json`. That is
`fn-ud-iq4xs-agent` with one line added, `STRATA_PF_FUSED=0`, and the log name changed.

## Standard benchmark (`strata bench run`)

Run on 2026-12-11 between 15:02 and 15:34 UTC, one run per setup. Each setup was a fresh `docker compose up` of
its saved profile. The run started only after the server had no request in flight for 120 s. The engine's sha256
was checked against the table above before each run.

```text
strata bench run --url http://127.0.0.1:8080 --credential-env BENCH_KEY --track custom --out <out> \
  --model-revision <rev> --track-notes <text> --custom-pack <text> --background <text> (x6)
```

The exact command of each run, with every note, is in its `results.json` (`run.command`). The runner was the
0.2.27 one inside the image (`117c554a8`).

| Setup | Image / engine | Prompt tok/s 4K | Prompt tok/s 16K | Decode tok/s short / 4K / 16K | TTFT 16K | Sanity | Folder |
| --- | --- | ---: | ---: | --- | ---: | --- | --- |
| Qwen4-35B-A3B UD-Q6_K_XL, `qwen4-q6-3s-agent-v7` | `qwen4-vision-1`, stock | 2,699 | 4,518 | 134.6 / 130.0 / 127.3 | 3.65 s | 10/12 | [link](standard/qwen4-35b-a3b-ud-q6-k-xl-v7/) |
| Swift-Qwen3.8-Flash-Next IQ3_S, `swift-iq3-agent-v4` | 0.2.27, stock | 684 | 1,426 | 87.0 / 77.0 / 77.9 | 11.53 s | 12/12 | [link](standard/swift-flash-next-iq3-s-v4/) |
| Qwen3.8-Flash-Next UD-IQ4_XS, `STRATA_PF_FUSED=0` | 0.2.27, stock | 566 | 1,165 | 81.8 / 75.5 / 73.1 | 14.11 s | 12/12 | [link](standard/flash-next-ud-iq4-xs-stock-pf-fused-0/) |
| Qwen3.8-Flash-Next UD-IQ4_XS, `fn-ud-iq4xs-agent` | `qwen4-vision-3`, fused-buffer fix | 548 | 1,232 | 83.3 / 82.4 / 72.5 | 13.33 s | 12/12 | [link](standard/flash-next-ud-iq4-xs-fused-fix/) |

Each cell is the median of 3. The ranges, first-answer times and totals are in each folder's `README.md`. All four
runs are `complete`: 21 of 21 required requests, 0 failed, 0 skipped.

Read these with the following in mind:

- **Only the two UD-IQ4_XS runs are inside the protocol's profile.** The profile `qwen3.8-flash-next-thinking` covers
  Qwen/Qwen3.8-Flash-Next and its quantizations. It says Swift and other derivative models need a separate profile,
  and Qwen4-35B-A3B is a different model. The Qwen4 and Swift rows used the same requests and settings, but they are
  not comparable standard results.
- **Qwen4's two failed sanity checks** (I2, R4) had the right values, but the model wrapped them in a ```` ```json ````
  code fence. The check accepts only one strict JSON value. Its tool calls passed 4/4.
- **The fused-buffer fix against `STRATA_PF_FUSED=0`**: 16K prompt reading is 6% faster with the fix (1,232 against
  1,165 tok/s), and 4K prompt reading is 3% slower (548 against 566). Decode is within the run-to-run range. One run
  each, so this is not a measured speed-up. The fix makes the fused path run on this split; it does not buy much speed
  here.
- **Fields the runner left empty, with its reasons in `results.json` `missing`.**
  - `source_revision` and `tokenizer_revision`: not given. Unsloth does not state which Qwen commit it quantized from.
  - `model_card_revision`: the protocol is still a draft.
  - Engine options (`configuration.kv_cache`, `prefill`, `mtp` and others): the runner connected to a server Docker
    had already started, so it could not read them. The exact profiles are in `config/`.
  - Driver, runtime, card memory and power limit: the container's tools did not report them. The machine is
    described under Hardware.
- **The generated `README.md` of each run reads "OS: `<user>` 24.04.5 LTS".** The runner's redaction seems to have
  replaced "Ubuntu" with its user-name placeholder. `results.json` has the right name (`Ubuntu 24.04.5 LTS`). I left
  the generated files as they were written.
- Background programs during the runs are listed in each run's `README.md`. The picture reader and the other model
  on the P100s got no requests.

## How I measured (my own scripts)

Every step waited until the server had no request in flight for 120 s, and was redone if another request arrived
meanwhile (`scripts/live-sniff-swift.py`). All runs below were clean.

- Short decode: `scripts/sniff-qwen4.py`, two fresh prompts asking for about 350 words, 400 tokens out, thinking off,
  temperature 0. The table gives the median of the two and the two runs.
- 16K prompt: one fresh prompt of 13,568 tokens (Qwen4) or 13,556 (Swift), 24 tokens out.
- Thinking decode: one coding question, reasoning effort high, temperature 0, 3,000 tokens out.
- Long prompts: `scripts/benchmark-60k.py`, one fresh prompt of the given size, then 512 tokens decoded.

Speeds are the engine's own timings from the response. The raw rows are in `raw/`; each row's `ex` field names the
profile it started from and the flags added to it.

## Results (my own scripts)

Qwen4-35B-A3B UD-Q6_K_XL, the saved profile with no flags added (raw label `qwen4-v7-check`), plus two repeats of the
same profile from another session (`raw/qwen4-v7-repeats.jsonl`, label `qwen4-v7-pw10`):

| Test | Result |
| ---: | --- |
| Short decode | 147.8 tok/s (154.2, 141.3); repeats 137.8 (142.8, 132.8) and 144.9 |
| Draft acceptance (short decode) | 78% |
| Thinking decode, 3,000 tokens | 145.1 tok/s; repeat 145.9 |
| 16K prompt | 4,310 tok/s; repeats 4,153 and 4,326 |
| 60K prompt, then 512 tokens | 5,020 tok/s, then 135.4 tok/s (repeat session) |

Longer prompts. These three runs used the v7 settings with the flags in the second column added; no rope scaling
flag in any of them, so RoPE is the model's own (Qwen4's native context is 1,048,576 tokens: its `config.json` and
the GGUF's `qwen4exp.context_length`).

| Context x 3 slots | Flags added to v7 | Short decode | Thinking decode | 16K prompt | 60K prompt / decode after | 200K prompt / decode after | Pinned K/V per slot |
| ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| 371,712 | `--yarn-orig-ctx 1048576` | 142.5 (146.2, 138.8) | 143.0 | 4,335 | 5,026 / 138.2 | 4,269 / 129.7 | 3.66 GiB |
| 524,288 | `--max-context 524288 --yarn-orig-ctx 1048576` | 144.4 (151.0, 137.9) | 144.3 | 3,259 | 4,027 / 137.6 | not run | 5.16 GiB |
| 1,048,576 | `--max-context 1048576 --yarn-orig-ctx 1048576` | 141.9 (147.5, 136.3) | 148.6 | 2,319 | 2,978 / 137.3 | not run | 10.31 GiB |

About `--yarn-orig-ctx 1048576`: at a context past 262,144, 0.2.27 prints "--max-context N is past the model's
trained context of 262144 and no rope scaling is active" for this model, because it reads the trained context only
from `rope.scaling.original_context_length` and this GGUF has no such key (#8373; open PRs #8612 and #8873). I passed
the flag to silence that warning. The help describes it as "the trained context the correction targets"; in the
0.2.27 source (`engine/src/program/generate.cpp`), when no rope scaling is active, the rope settings are reset to
their defaults except the frequency base, and this value is only used for the warning. At the same 371,712 context
the saved v7 profile, which does not have the flag, measured 147.8 short / 145.1 thinking / 4,310 tok/s at 16K, and
137.8 and 144.9 / 145.9 / 4,153 and 4,326 in the repeats, against 142.5 / 143.0 / 4,335 with it; the 60K test gave
5,020 / 135.4 without it and 5,026 / 138.2 with it.

So prompt reading gets slower as the configured context grows (-24% at 512K and -46% at 1M for a 16K prompt), even
for prompts that are much shorter than the context. Decode does not.

Swift-Qwen3.8-Flash-Next GSQ-RCO IQ3_S, the saved profile with no flags added (raw label `swift-3s-256k`):

| Test | Result |
| ---: | --- |
| Short decode | 84.0 tok/s (83.9, 84.1), expert cache hits 96.4% |
| Thinking decode, 3,000 tokens | 95.8 tok/s |
| 16K prompt | 1,263 tok/s |
| 60K prompt, then 512 tokens | 2,414 tok/s, then 92.0 tok/s |
| 240K prompt, then 512 tokens | 3,002 tok/s, then 82.7 tok/s |

## What this does not cover

- No quality or recall checks beyond the standard run's 12 sanity checks. One run per row, so expect a few percent
  of noise. The short-decode repeats show about +-5% between runs of the same profile.
- Only one request at a time. The standard run's optional concurrency stage was not run, and I did not measure
  several requests at once with these exact profiles.
- The prompt speed at larger contexts was measured only up to the sizes in the table.
- Strata 0.2.27, not current `main`. One UD-IQ4_XS standard run has a fork change in the engine (see Software).
