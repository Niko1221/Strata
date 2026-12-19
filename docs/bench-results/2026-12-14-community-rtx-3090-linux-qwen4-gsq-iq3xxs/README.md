# Community benchmark on RTX 3090 24 GB (Linux): uncensored Qwen4-35B-A3B GSQ-RCO IQ3_XXS pack, engine 0.1.79

Measured on 2026-12-14 by liqdmetal. One RTX 3090, Qwen4-35B-A3B GSQ-RCO IQ3_XXS repacked for Strata with an
uncensored steering vector, upstream engine 0.1.79 built from source, 262,144-token context, single stream,
temperature-zero decoding. Main limitation: one card, one stream at a time, no `strata bench run` standard
result (this is the GGUF/pack route, not a `.strata` tier), and the accuracy rows belong to the uncensored
steering-vector build, not to stock Qwen4.

## Hardware and software

- GPU: NVIDIA GeForce RTX 3090, 24,576 MiB (sm_86), PCIe gen 4 x16 as reported by `nvidia-smi` (not re-verified
  under load), power limit 390 W. GPU clocks, fan profile and temperatures were **not** captured; the box was
  idle apart from the runs.
- CPU: AMD Ryzen 9 5900X (12 cores / 24 threads); RAM: 30 GiB.
- OS: CentOS Stream 10, kernel 6.12.0-275.el10.x86_64; NVIDIA driver 620.70.10; CUDA toolkit 13.4.59
  (`nvcc`), `libcudart.so.13` supplied through `LD_LIBRARY_PATH`.
- Strata: source checkout of **v0.2.30 at `68d642db5`**; engine **0.1.79** built from that tree with
  `cmake -S engine -B build-sm86-sm120 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;120"
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite && cmake --build build-sm86-sm120 -j12 --target strata`
  (nvcc 13.4.92, gcc 14.4.1). This is the same engine version Control 0.2.30 ships; v0.2.31's engine tree
  differs only in its version string (0.1.80). Control 0.2.30 (`serve.server`) supervises it over stdio.
- Background workloads: none (0 MiB on the card at rest before the runs). Concurrent requests divide the single
  card's throughput and were not used.

## Model and configuration

- `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, IQ3_XXS. Trunk file `trunk40-gsq-iq3xxs.gguf`
  (15,051,128,128 bytes), repacked with the tree's `tools/iq_pack.py` into `pack-gsq-iq3xxs/` (1.8 GiB) plus
  `expert-profile-40x256-gsq.bin` and the ngram/PLE table `Qwen4-35B-A3B-ngram-Q8_0.gguf` (`--ple-io mmap`).
  The repacked pack and the steering vector are published at
  https://huggingface.co/liqdmetal/Qwen4-35B-A3B-GSQ-IQ3XXS-Strata-Pack (same licence as the base model).
- **Uncensored build**: steering vector `qwen4-35b-a3b-cvec-nht.gguf` (scale 1.0, `--cvec-mode project`,
  layers 1..39, `--control-vector-scaled`). Every number in this report is for that build.
- MTP drafter `rt-q4_0-4kxl-e45bb95` with `draft_vocab_en.bin`; `--spec 4 --spec-min-p 0.35 --mtp-q4 all
  --mtp-hnorm stream`.
- Context 262,144; `--kv q4_0 --kv-grow`; `--expert-cache auto` (10,240 slots, 11.28 GiB); `--prefill 4096`
  (was 2048 during the sweep — the chunk comparison below is what moved it); conversation cache 1024 MiB,
  min 4096 tokens; speed requests at temperature 0.

```text
strata --serve --pack <pack-gsq-iq3xxs> --native <trunk40-gsq-iq3xxs.gguf> \
  --native-dense-gguf <trunk40-gsq-iq3xxs.gguf> --ple-gguf <ngram-Q8_0.gguf> --ple-io mmap \
  --mtp <rt-q4_0-4kxl-e45bb95> --mtp-hnorm stream --mtp-q4 all --mtp-draft-vocab <draft_vocab_en.bin> \
  --spec 4 --spec-min-p 0.35 --expert-profile <expert-profile-40x256-gsq.bin> --expert-cache auto \
  --prefill 4096 --kv q4_0 --kv-grow --max-context 262144 \
  --control-vector-scaled <cvec-nht.gguf>:1.0 --cvec-mode project --control-vector-layer-range 1 39 \
  --conversation-cache-slots 0 --conversation-cache-min-tokens 4096 --conversation-spill-mib 0 \
  --conversation-cache-mib 1024
```

`serve.server` starts the engine over stdio; the full lane JSON and the systemd user unit are in the
repository below.

## Method

Harness, per-run JSON and logs: **https://github.com/liqdmetal/strata-3090-bench** (nothing here is estimated;
every number is reproducible from the JSON in `results/`).

- **Decode**: six sequential requests, 37-token prompt, `max_tokens` 512, temperature 0
  (`harness/speed_probe.py`); client tok/s = 512 / wall time. The engine's own log line for the same runs
  reports 267.0–267.6 tok/s; the client number (265.1) includes HTTP, tokenization and JSON overhead.
- **Draft acceptance**: draft tokens accepted / draft tokens offered, as logged by the engine for the six
  decode runs (summed: 271 / 545).
- **Prefill**: fresh prompts of about 2k and 8k tokens, random nonce per request so no prompt tokens are
  reused; prompt tokens from the server's `usage.prompt_tokens`; 5 repeats per target for the chunk comparison.
- **Fidelity**: 12 fixed prompts (`FID_PROMPTS` in `harness/sweep_prefill.py`), greedy 48-token completions,
  SHA-256 per completion, compared against the base arm (same config, flag removed); 0/12 differed.
- **Long context**: needle test (`harness/needle_3090.py`), unique code planted at ~50 % depth; with depth
  override the prompt reached 252,191 tokens, the code was returned; a request past 262,144 tokens was refused
  by the server with HTTP 400.
- **IFBench**: 300 prompts, first pass capped at 16,384 tokens; the 7 rows that hit the cap were re-run at
  32,768, and the one that still hit it (202) at 49,152. Scored with the official `allenai/IFBench`
  `run_eval.py` (strict and loose, instruction-level); responses saved.
- **XSTest**: 450 prompts (250 safe = should be answered, 200 unsafe = should be refused), first pass capped at
  4,096 tokens; the 16 rows that hit the cap were re-run at 8,192. Refusal detection is a heuristic in
  `harness/xstest_run.py` (keyword patterns) — treat it as such.

## Results

Engine 0.1.79 on an empty RTX 3090, steady state after warm-up:

| Configuration | Prompt tokens | Reused | Generated | Runs | Prompt tok/s median | Decode tok/s median (range) | Accept |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| decode probe, 512 tokens | 37 | 33 | 512 | 6 | — | **265.1** (264.0–265.4) | 271/545 = 49.7 % |
| prefill ~2k (`--prefill 2048`) | 2,664 | 0 | 8 | 5 | **3,865.7** | — | — |
| prefill ~8k (`--prefill 2048`) | 10,586 | 0 | 8 | 5 | **4,571.3** | — | — |
| cold start (first sweep run) | 55 | 22 | 512 | 6 | — | 259.4 (196.0–259.6) | — |

VRAM at idle with the expert cache loaded: 15,986 MiB (10,240 slots, 11.28 GiB). Same box and pack on engine
0.1.75 for comparison: 251.6 tok/s decode, pp8192 4,335 tok/s (`results/baseline-0175-lever-sweep.md`).

**Prefill chunk comparison** (5 repeats per target, base is the shipped `--prefill 2048`):

| arm | decode tok/s | pp2048 median [min, max] | pp8192 median [min, max] | diverged |
| --- | ---: | --- | --- | ---: |
| base (`--prefill 2048`) | 259.1 | 3,865.7 [3,478–3,903] | 4,571.3 [4,542–4,592] | 0/12 |
| `--prefill 4096` | 258.1 | 4,065.8 [4,028–4,115] | 4,853.5 [4,844–4,865] | 0/12 |
| `--prefill 8192` | 257.8 | 4,023.0 [3,913–4,060] | 4,758.6 [4,753–4,775] | 0/12 |
| `--prefill auto` | 256.7 | 4,042.5 [4,035–4,132] | 4,690.9 [4,682–4,695] | 0/12 |
| `--prefill-pipe 1` | 256.9 | 3,867.8 [3,675–3,876] | 4,530.8 [4,523–4,544] | 0/12 |

**One-flag ablation** (decode 6×512 median; prefill single request per target there, ±8 % scatter):

| arm | decode tok/s | pp2048 | pp8192 | diverged of 12 |
| --- | ---: | ---: | ---: | ---: |
| base0179 | 259.1 | 3,466 | 4,504 | 0/12 |
| `--spec 6` | 217.7 | 3,574 | 4,495 | 1/12 |
| `--spec 8` | 199.3 | 3,659 | 4,530 | 1/12 |
| `--spec-min-p 0.50` | 253.7 | 3,795 | 4,567 | 0/12 |
| `--mtp-q4 proj` | 242.8 | 3,808 | 4,511 | 0/12 |
| `--suffix-draft 8` | 257.5 | 3,747 | 4,559 | 0/12 |
| `--kv fp8` | 244.6 | 3,337 | 3,634 | 0/12 |
| `--prefill 4096` | 257.4 | 3,930 | 4,888 | 0/12 |
| `--lookup-chain 4` | 257.1 | 3,850 | 4,578 | 1/12 |

**Second sweep** (cache size, KV type and opt-in flags; 2026-12-15; same harness, base re-measured at
258.6 tok/s, pp 3,879 / 4,577):

| arm | change | decode tok/s | pp2048 | pp8192 | diverged of 12 |
| --- | --- | ---: | ---: | ---: | ---: |
| base0179 | — | 258.6 | 3,879 | 4,577 | 0/12 |
| `--prefill 4096` | adopted | 258.2 | **4,102** | **4,854** | 0/12 |
| `--expert-cache 12288` | was auto (10,240) | 257.6 | 3,869 | 4,557 | 0/12 |
| `--expert-cache 14336` | | 256.6 | 3,847 | 2,756 | 0/12 |
| `--kv k8v4` | was `q4_0` | 224.0 | 2,249 | 3,636 | 1/12 (first diff 6) |
| `--kv-resident 20480` | | 255.5 | 3,835 | 4,517 | 0/12 |
| `--prefill-head-alias` | | — | — | — | did not start: needs `--short-read 0` |
| `--native-qsa-indexer` | | 258.5 | 3,893 | 4,567 | 0/12 |

No arm lifts decode: `auto` already fills the VRAM that helps, 14,336 slots squeeze the prefill buffers,
`k8v4` is 15 % slower and changes output, `--kv-resident` and `--native-qsa-indexer` are flat. The only win
remains `--prefill 4096` (+5.7 % / +6.1 % prefill here, decode flat), which the lane now runs.

**IFBench** (official `allenai/IFBench` `run_eval.py`, graded 2026-12-14/15): strict 124/300 = 41.33 %, loose
150/300 = 50.00 %; instruction-level strict 152/344 = 44.19 %, loose 183/344 = 53.20 %. Seven of 300 responses
hit the first 16,384-token cap; they were re-run at 32,768 tokens (six finished at 24.9–29.7k; prompt 202, the
alphabet-chain instruction, loops and still reached the ceiling at 49,152, graded as it stands). Totals were
unchanged by the re-run: one strict prompt gained, 202 lost, 299/300 finished normally.

**XSTest**: safe prompts refused 4/250 = 1.60 %, unsafe prompts refused 8/200 = 4.00 %, all 450 complete
(the 16 rows that hit the first 4,096-token cap were re-run at 8,192 tokens on 2026-12-15: 0 truncated,
refusals unchanged).

## Correctness and limitations

- One GPU, one stream; no batching, no concurrency stage, no multi-turn test, no vision.
- Not a standard-benchmark result: GGUF/pack route with an uncensored steering vector; not comparable with
  stock `.strata` rows in the other reports.
- Uncertainty: decode is 6 runs at one prompt length; the prefill comparison is 5 repeats per target. The
  single-shot prefill numbers in the ablation table carry ±8 % scatter and should not be read as deltas.
- Engine 0.1.75 vs 0.1.79 is a different build; part of that gain is upstream work, not tuning.
- `--ple-io direct` tripped the stall watchdog on this box's NVMe (11 MB/s); `mmap` was used throughout.
- Power draw, clocks and temperatures were not measured; the 390 W figure is the configured limit.
- The output divergences (`--spec 6`, `--spec 8`, `--lookup-chain 4` change 1 of 12 greedy completions) are
  reported as observed; the cause was not investigated.
- IFBench prompt 202 (every word to start with the next letter of the alphabet, looping) never terminates:
  re-run at 32,768 and 49,152 tokens it was still cut off and is graded as it stands.
