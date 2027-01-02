# Community benchmark on 2x NVIDIA (RTX 5060 Ti 16 GB sm_120 + RTX 3080 10 GB sm_86)

Measured on 2026-12-06 with the q4_lite shape engine's own `GEN` protocol timings
(the engine reports per-request prefill and decode milliseconds; the 1,271-token
run also went through the OpenAI-compatible HTTP path). **These are not standard
`strata bench run` results** — the draft-protocol suite was not run; every number
below is a direct wall-clock measurement of one request on the served engine.

## The finding

For Qwen4-35B-A3B at Q4_K_M and below on two mid-range cards, **splitting the
PLE n-gram table and the MTP draft block out of the GGUF, memory-mapping the
table from NVMe, and filling the two cards' VRAM with the 40-layer dense trunk
is the difference between unusable and fast**:

- the full 36 GB file mmap'd from one card spends its life waiting on the SSD:
  **1.54 tok/s prefill, 1.10 tok/s decode** (10.5% of the experts resident);
- the same weights with the table and draft block separated, the trunk packed
  no-requant, and both cards filled edge to edge: **1,162.4 tok/s prefill,
  173.91 tok/s decode** at a 3,937-token prompt — all 10,240 experts resident,
  zero SSD reads during decode.

## Hardware and software

- GPU 0: NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell, sm_120, 15.9 GB usable); GPU 1: NVIDIA GeForce RTX 3080 10 GB (Ampere, sm_86, 10.0 GB)
- CPU: AMD Ryzen 5 4500 6-Core (12 threads); RAM 47.9 GB; model and table on a local NVMe SSD (H:)
- OS: Windows 11 (10.0.26300); NVIDIA driver 621.47; CUDA 13.5 (V13.5.37)
- Engine: strata-q4-lite shape component 0.9.0, source 0.1.75.0, built locally
  for `sm_86` + `sm_120` (unsigned local build — a hardware the maintainers do
  not have; nothing here was measured against a published package)
- Model: MouseWurX/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf (Apache-2.0), full file
  36 GB (the PLE table `per_layer_token_embd` and the MTP block `blk.40` ride in it)

## Method

The splitter (`qwen4_split_fast.py`, included) makes one pass over the source
GGUF and writes `*-trunk40.gguf` (the 40-layer dense trunk, no requantization —
tensors are byte-sliced row groups) beside it; the PLE table stays in the
original file and is referenced with `--ple-gguf` + `--ple-io mmap` (16 rows per
token are pulled on demand; the 14.1 GB table is never copied or held in RAM).
The MTP draft block stays unused (`--suffix-draft 3` covers speculation with the
trunk's own logits).

Each measurement: one `GEN` request against the served engine, one warm-up pass
per configuration, then the measured pass; the engine's own per-request
prefill/decode milliseconds are the reported speeds. The 1,271-token row also
ran through the HTTP API with the same result within noise.

The splitter needs `tqdm` and the repository's `terminal/tools/strata_gguf.py`
on its path (run it from a Strata checkout's `terminal/tools` folder); it only
reads the source file and writes the trunk beside it.

## Results

| Configuration | Experts resident | Prompt (tok) | Prefill tok/s | Decode tok/s | Output quality |
|---|---|---:|---:|---:|---|
| full GGUF, 1x RTX 3080, mmap baseline | 1,080 / 10,240 (10.5%) | 69 | 1.54 | 1.10 | normal Japanese |
| trunk40 split, 2x GPU, `--layer-split 15 --prefill 2048 --kv q4_0` | 10,240 / 10,240 (100.0%) | 1,271 | 703.7 | 121.79 | guard on |
| trunk40 split, 2x GPU, `--layer-split 15 --prefill 4096 --kv q4_0` | 10,240 / 10,240 (100.0%) | 3,937 | **1,162.4** | **173.91** | guard on |
| v2-AD-Q4_K_M pack, `--layer-split auto --prefill 2048 --kv q4_0` | 9,441 / 10,240 (92.2%) | 1,271 | 382.1 | 61.11 | guard on |
| trunk40 split, `--max-context 131072 --kv-resident 20480 --prefill 4096` | 9,951 / 10,240 (97.2%) | 3,937 | 821.1 | 39.39 | guard on |

Full engine flags for the best row: `--serve --gpu 0,1 --layer-split 15
--trim-stage-weights --kv q4_0 --ple-io mmap --prefill 4096 --spec 4
--suffix-draft 3 --mmap-experts --max-context 8192` with `STRATA_HC_Q8=1`,
`STRATA_PREFILL_CPU_SHARE=0`.

## Why the split wins

- The MoE prefill reads each expert's weights once per chunk: a longer single
  chunk amortizes the read, which is why prefill climbs from 105.9 tok/s (69
  tokens, chunk 1024) to 1,162.4 tok/s (3,937 tokens, chunk 4096).
- Decode is memory-bound: at Q4_K_M one token needs about 1.85 GB of active
  weights, so the two cards' combined bandwidth (~550-650 GB/s effective) puts
  the single-request roofline near 300 tok/s; 173.91 tok/s is close to it.
  A single-request 1,000 tok/s decode is not reachable on these two cards
  without changing the weight residency; `--batch 8` shared reads is the route
  to higher total throughput.
- The 131K row shows the cost of context: the KV cache plus the QSA sparse
  indexer take ~7.5 GiB, dropping expert residency to 59.5% (decode 29.56
  tok/s) unless `--kv-resident 20480` streams the KV to RAM and gives back
  ~6 GiB (97.2% resident, decode 39.39 tok/s).

## What was not run

- The standard `strata bench run` draft-protocol suite (the numbers above are
  direct single-request timings; no medians over the fixed prompt set).
- No MTP-sidecar decode measurement (the draft block was deliberately unused).
- Output-quality checks were informal (the runs answer in Japanese; the
  language-guard tables suppress Traditional-Chinese/English drift and were on
  for every measured run — they are a local addition, not part of the engine
  defaults, and add < 0.01 ms/tok).
