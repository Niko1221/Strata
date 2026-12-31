# Community benchmark: RTX 3060 12 GB — Strata 0.1.100 vs Onion-gguf

Measured on 2026-12-31 on one Linux desktop (MSI, RTX 3060 12 GB + 15.1 GiB usable RAM).
This is a quick, non-standard comparison prompted by a user question ("which engine should I run on this
machine?"), **not** a `strata bench run` result. Both engines ran the same three synthetic prompt sizes
through their OpenAI-compatible `/v1/chat/completions` endpoint. Single non-streaming request per size
with a fresh nonce per request (no prompt-cache reuse), `temperature=0`, `reasoning_effort="none"`.
The numbers are the engines' own timings plus wall time: Strata returns `timings` in the response;
Onion's response has no `timings` field, so its TTFT and decode speed come from the verbose server log
(`[Done] ... TTFT=... decode=... tok/s`).

## Hardware and software

- GPU: NVIDIA GeForce RTX 3060, 12,288 MiB VRAM, driver 580.196.07, compute capability 8.6.
- CPU: Intel Core i7-7700 (4C/8T, 3.60 GHz base). RAM: 15.1 GiB total, no extra RAM.
- Storage: ADATA SU630 SATA SSD on `/` for both models and engines.
- OS: Ubuntu Linux x86_64, kernel 7.0.0-48-generic.
- Strata: updated with `strata update` to Terminal/Control **0.2.48** (build `0.1.100`, feed
  sequence 174) and `strata-q4-lite` engine **0.1.100** (previously engine 0.1.99 in the
  2026-12-31 landscape report). Launched the existing 3060 shortcut:
  `strata launch --family qwen4-35b-a3b --model gsq-rco-iq3_xxs --context 128k --vision off --tune skip --access lan --port 8086 --mtp on --yes --no-tui`
  - Model: Qwen4-35B-A3B **GSQ-RCO IQ3_XXS** (`trunk40-GSQ-RCO-IQ3_XXS.gguf`, 15 GB, plus the
    `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` PLE shard, 21.76 GB) — the existing 3060
    shortcut configuration on the SSD.
  - Context: 131,072 tokens. With Control 0.1.100 the launched command had `--prefill auto
    --prompt-cache-spread --conversation-cache-min-tokens 1024 --expert-cache auto
    --vram-reserve-mib 512 --kv int8 --mtp ... --spec 3 --spec-min-p 0.5 --mtp-draft-vocab ...`
    (the previous 0.1.99 run used `--prefill 4096 --lookup-max-t 12`). Engine log reported
    `experts_ram_gib=3.70 experts_ssd_gib=7.58` and `KV int8/16384/streamed`.
  - Loading: "Loading the model… 90 s", ready after ~90 s.
- Onion-gguf: `javiercplus/Onion-gguf` commit `55295ec` (2026-12-30), built as `build-cuda` with
  CUDA 12.4 `nvcc`, `-DONION_GGUF_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, host compiler `g++-13`.
  Command:
  `./build-cuda/onion-gguf-cli --serve -m /home/msi/models/onion/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf --host 0.0.0.0 --port 8087 --vram-budget 11000 --ram-budget auto --experts-preload auto --ctx-size 16384 --kv-offload vram --kv-type q8_0 --flash-attn -v`
  - Model: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` **AD-IQ2_XS**, two shards (12.7 GB + 11.5 GB)
    downloaded from Hugging Face and merged with `llama-gguf-split --merge` into one 23 GB GGUF on
    the SSD (Onion does not load split GGUF shards directly).
  - Engine reported 40/41 dense layers in VRAM, 9,215 experts VRAM (8,471 MiB) + 1,025 mmap RAM
    (1,049 MiB), 0 disk experts, KV q8_0 in VRAM (170 MiB), VRAM 10,936 / 11,000 MiB, RAM 1,049 MiB.
  - The server ignored `reasoning_effort="none"`, so at the 32/64-token caps Onion's visible
    `content` was empty and the generation stayed in `reasoning_content`. Correctness was checked
    separately by repeating the same long prompt with a 256-token cap (prefix cache hit 13,312
    tokens): 256 tokens finished, 15.3 s TTFT, 22.1 tok/s decode, and the exact hidden code
    (`GIZLI-KOD-2o6u7ly3`) was returned in `content`.
- Workload client: `bench_client.py` in this folder. The prompt sizes are the same as the previous
  RTX 3060 report: `short` (52 Strata / 35–36 Onion prompt tokens, cap 32 and 64), `medium`
  (~3.35K tokens, cap 64), `long` (~13.7K tokens, asks for the hidden code, cap 32). Token counts
  differ because Onion uses its embedded ChatML tokenizer/template. Strata was run three passes
  (first pass immediately after launch = cold page cache, then two warm passes) because the long
  prompt reads a large part of the expert stack from the SSD; Onion is listed from its 2026-12-31
  run with the same flags.

## Results (Strata 0.1.100, existing 3060 shortcut)

| Request | Cache state | Prompt tokens | Prompt ms | Prefill tok/s | Generated tokens | Generate ms | Decode tok/s | Draft accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short, cap 32 | first pass, cold | 52 | 394.7 | 131.7 | 7 | 106.1 | 66.0 | 3/6 |
| short, cap 64 | first pass | 50 | 505.9 | 98.8 | 6 | 87.5 | 68.6 | 3/4 |
| medium, cap 64 | first pass | 3,354 | 10,411.5 | 322.1 | 49 | 912.8 | 53.7 | 15/36 |
| long, cap 32 | first pass | 13,718 | 30,029.0 | 456.8 | 32 | 1,012.3 | 31.6 | 17/32 |
| short, cap 64 | second pass | 52 | 1,107.7 | 46.9 | 7 | 137.0 | 51.1 | 3/6 |
| medium, cap 64 | second pass | 3,356 | 5,038.0 | 666.1 | 64 | 870.5 | 73.5 | 33/60 |
| long, cap 32 | second pass | 13,720 | 48,168.1 | 284.8 | 20 | 285.9 | 70.0 | 12/22 |
| short, cap 32 | third pass, warm | 52 | 621.7 | 83.6 | 6 | 133.3 | 45.0 | 2/5 |
| short, cap 64 | third pass, warm | 51 | 462.2 | 110.3 | 6 | 78.4 | 76.5 | 3/4 |
| medium, cap 64 | third pass, warm | 3,357 | 1,915.7 | 1,752.4 | 46 | 668.1 | 68.9 | 19/40 |
| long, cap 32 | third pass, warm | 13,722 | 47,328.0 | 289.9 | 14 | 171.4 | 81.7 | 10/15 |

All three long requests returned the exact hidden code (`GIZLI-KOD-…`) and a Turkish answer.
The long requests' engine log for the 0.1.100 run showed `conversation cache: streamed 13749 tokens
to the SSD tier (RAM cache budget is 0) in 42494.5 ms`; long prefill in the earlier 0.1.99 report
was 22.9 s (599.2 tok/s). Short/medium prefill and decode changed less: the earlier report measured
short prefill 109.7/133.0 tok/s and decode 67.5/76.2 tok/s, medium prefill 1,028.6 tok/s and decode
70.3 tok/s, long decode 112.3 tok/s. The shortcut configuration and page-cache state differ, so the
two dates are not a controlled before/after comparison.

## Results (Onion-gguf 55295ec, Qwen4-35B-A3B-Uncensored AD-IQ2_XS)

| Request | Prompt tokens | TTFT | Effective prefill tok/s | Generated tokens | Decode tok/s | Wall s |
|---|---:|---:|---:|---:|---:|---:|
| short, cap 32 (first request) | 36 | 4,101.1 ms | 8.8 | 32 | 26.0 | 5.35 |
| short, cap 64 (warm) | 35 | 962.1 ms | 36.4 | 64 | 28.2 | 3.28 |
| medium, cap 64 | 3,340 | 99,843.5 ms | 33.5 | 64 | 26.9 | 103.54 |
| long, cap 32 | 13,707 | 455,059.6 ms | 30.1 | 32 | 22.4 | 485.56 |

The medium and long numbers include the full prefill in TTFT; effective prefill is prompt tokens
divided by TTFT. The long answer stayed in reasoning at the 32-token cap (see the correctness note
above).

## Comparison and limits

On the same machine, Onion-gguf works on the 12 GB RTX 3060 and answers correctly when given room
to finish, but the updated Strata shortcut is still much faster: warm short/medium prefill is
84–1,752 tok/s versus 36–8.8 tok/s on Onion, warm decode is 45–82 tok/s versus 22–28 tok/s, and
long-prompt prefill is 285–290 tok/s (47–48 s) versus ~30 tok/s (~7.5 min). Onion uses less disk
space for weights (23 GB merged GGUF versus ~37 GB Strata model + PLE files) and no separate draft
model, but its prefill is ~9–10x slower on long prompts and decode ~3–4x slower. Note the engines
did **not** run the same quantization: Strata used GSQ-RCO IQ3_XXS (the existing shortcut),
Onion used Uncensored AD-IQ2_XS. Single runs per request, synthetic prompts, warm page cache for
the later passes, and no interleaved ABBA repeats; no quality benchmark beyond checking the hidden
code in the long prompt.
