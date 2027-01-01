# Community benchmark on RTX 3080 20 GB over OCuLink (Qwen3.8-Flash-Next Q2_0, 262K context)

Measured on 2026-11-02 by mahdidaemon with Strata 0.2.9 (engine 0.1.55). One mini PC, one external card. Main limitation: an
older release, measured with my own scripts, not with `strata bench run` or `tools/strata_bench.py`. Each long prompt was
read once.

## Hardware and software

- GPU and VRAM: GeForce RTX 3080 with its memory upgraded to 20 GB (GA102), 320 W limit, in an OCuLink dock
- PCIe link: Gen4 x4, measured 6.66 GB/s host to device and 6.58 GB/s device to host
- CPU: Ryzen 7 8845HS (8 cores, 16 threads); installed RAM: 64 GB DDR5; storage: not recorded
- OS: Fedora 44, kernel 7.2.13; driver 615.78.08; CUDA 13.4
- Strata: v0.2.9 (`c62d5e3a`), engine 0.1.55, CUDA source build made by `setup.sh`
- Kernel module, not stock: [gpu-unlock](https://github.com/Zagitta/gpu-unlock) 2.0.0 lifts the half-rate FP16 tensor limit of
  GeForce cards. On this machine it reads prompts 16 to 19% faster at 15K to 74K tokens and leaves decode unchanged.
- Background workloads: not recorded

## Model and configuration

- Model: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
  `Q2_0`, files `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` and `-00002-of-00002.gguf`; revision not recorded
- Changed weights behavior: a refusal direction is projected out at layers 4 to 44 (`--cvec-mode project`)
- Context 262,144; KV int8 with 32,768 cells in VRAM and the rest in RAM; expert cache `auto`, about 9,700 experts on the card;
  expert profile: the `data/expert-profile.bin` of the Strata checkout (`--expert-profile`)
- MTP head, `--spec 4 --spec-min-p 0.5`, French draft vocabulary (`"draft_vocab": "fr"`); thinking off; temperature 0; no vision

```text
STRATA_PREFILL_CPU_SHARE=1 STRATA_KV_PREFETCH=1 STRATA_PREFILL_MMQ=0 STRATA_ROUTE_TAIL_SKIP=4
python serve/server.py --engine strata --config strata-q2_0-bench.json --port 18090

engine arguments in that file, model paths removed:
--expert-cache auto --prefill 16384 --spec 4 --spec-min-p 0.5 --max-context 262144 --kv int8 --kv-resident 32768
--control-vector-layer-range 4 44 --cvec-mode project --cvec-dir per-layer --prompt-cache-every 2048
--vram-reserve-mib 960 --conversation-cache-mib 8192 --conversation-cache-slots 4
```

`STRATA_ROUTE_TAIL_SKIP=4` is not the default (7). It skips more experts that are not on the card: decode was 6 to 15% faster
here, and it is an approximation.

## Method

The [scripts, prompts and full config](https://github.com/mahdidaemon/strata-flash-next-egpu/tree/main/rtx-3080-20gb) are public.
Speeds come from the engine's own log line for each request. Every prompt starts with a random tag, so nothing is reused from
the cache. Model loading is not timed.

- prose, code, rewrite: one short prompt each, 700 new tokens, 3 passes on each of 4 server starts, after one short warm-up
  request per start
- document: one frozen text repeated up to the target length, then a two-sentence summary, one run per length
- The source file of the rewrite test was edited after these runs to make its paths portable, so a new run reads a slightly
  different number of tokens

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| prose | not recorded | not recorded | 700 | 12 | not measured | 110.5 (107.2-114.9) | not measured |
| new code | not recorded | not recorded | 700 | 12 | not measured | 166.0 (161.0-173.4) | not measured |
| file rewrite | not recorded | not recorded | 700 | 12 | not measured | 203.9 (199.2-205.1) | not measured |
| document, 15K | 14,690 | 0 | 80 | 1 | 1,997.9 | 94.8 | not measured |
| document, 36K | 36,053 | 0 | 79 | 1 | 1,995.0 | 114.5 | not measured |
| document, 74K | 73,891 | 0 | 88 | 1 | 2,367.3 | 105.0 | not measured |
| document, 162K | 162,343 | 0 | 32 | 1 | 2,394.8 | 87.4 | not measured |

The engine read the 162K prompt in 67.8 s. Decode after a document covers 32 to 88 tokens, so it is noisier than the first three
rows. Per-run data: `results.json`. The engine log itself was not kept. No request failed in these runs.

## Correctness and limitations

- 40 two-digit multiplications right after a server start: 38 of 40, with the same two misses at the default
  `STRATA_ROUTE_TAIL_SKIP`. The raw output of this check was not kept.
- Whole-file rewrite (934 tokens read, 890 written): only the requested rename changed.
- Recall at long context was not tested.
- These speeds say nothing about later releases. The model files are no longer on this machine, so I cannot rerun it quickly.
