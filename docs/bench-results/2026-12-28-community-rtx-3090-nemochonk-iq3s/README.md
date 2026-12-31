# [Benchmark] NemoChonk IQ3_S on an RTX 3090: Strata 0.2.44 against a build that combines existing work

Measured on 2026-12-28 by mlg583. One PC, one model file, 1M context, three fresh starts of each engine, order alternated.

Reading prompts of about 4K to 29K tokens was 2.0 to 2.2 times as fast, reading about 1K was 16% faster, and writing was 31% faster (all tokens divided by all writing time).

Main limitation: the combined build was tuned on this PC. Other cards were not measured, and it does not give identical output to stock (see Correctness).

**Whose work this is.** I combined other people's work; the ideas are not mine.
- [antchonk](https://github.com/Makdok/antchonk) by Makdok (MIT): the batched token step and the faster kernels for GSQ-RCO GGUF files.
- Open Strata pull requests #11597, #11598, #11696, #11636, #10758 and #12029, by their authors.
- Added here: the port to 0.2.44, support for `.strata` packs in the batched step, a control-vector option (not used in this test), and settings for this PC.

**AI assistance.** An AI coding agent (Claude Code) did the merge, wrote the test script and this report, and ran the measurements on my PC. I have not reviewed every changed line of the engine. This report asks for no code to be merged.

**Related open work, not included or measured here:** #11638 speeds up reading for the same file type in a different way, and #11442, #11446 and #11608 speed up writing for it. #11742, #12020 and #12085 batch several requests; the batched step here speeds up a single one.

## Hardware and software

- NVIDIA GeForce RTX 3090, 24 GB, PCIe 4.0 at x8 while measuring, power limit 336 W. A second card (RTX 5070) only drove the desktop.
- AMD Ryzen 9 5950X, 96 GB DDR4-3600, models on a Crucial P3 1 TB NVMe drive.
- Windows 11, driver 621.47, CUDA 13.5 toolkit.
- `stock`: commit `464a7bde8` (0.2.44), unmodified, own source build for sm_86.
- `combined`: the same commit plus 44 changed files (+10,030 / -207 lines), own source build for sm_86 and sm_120a. Branch [`nemochonk-nvidia-combined`](https://github.com/mlg583/Strata/tree/nemochonk-nvidia-combined), commit `2fcf985d3`.
- Normal desktop in the background, no other GPU work.

## Model and configuration

- `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF`, revision `e91443894077fb5c48c426c242fe05e277bf9137`, file `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`.
- DMTP-5 drafting on, vision encoder on the CPU, context 1,048,576, KV bf16 (elastic).
- Launch options, the same for both: `--ctx 1048576 --spec 1 --vram-reserve-mib 384 --vram-gib 0 --tmax 1024`.
- Only `combined` also sets: `NCX_BATCH=1 NCX_CPU_EXPERTS=16 NCX_C2_BUDGET=64 NCX_C2_MIN_USES=2.0 NCX_ADMIT_MARGIN=1.6 NCX_SCRATCH_MAX=16`.
- So this compares two complete set-ups. It does not show how much each part adds.
- About half of the experts fit on the card (stock 52%, combined 54%); the rest were in pinned RAM.
- Full settings: `stock.json` and `combined.json`, with paths replaced.

## Method

`bench.py` in this folder contains every prompt. Order: stock, combined, combined, stock, stock, combined.

Each start loads the model (not timed in the results), then warms up with one short answer and one 6K prompt. It then sends:
- **Reading:** new random word lists in four sizes, twice each, thinking off, temperature 0, at most 8 tokens out.
- **Writing:** six fixed questions (advice, C++, Japanese art terms, Python, hardware, SQL), thinking on, the server's default sampling with fixed seeds, 300 tokens out.

Speeds are the engine's own timings. Time to first token is measured by the client. No prompt tokens were reused. Memory was read before and after each start, not as a peak.

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| stock, read about 1K | 1,033-1,075 | 0 | 2-8 | 6 | 1,272 (1,200-1,338) | not measured | 0.85 (0.81-0.89) |
| combined, read about 1K | 1,033-1,075 | 0 | 2-8 | 6 | 1,476 (1,392-1,562) | not measured | 0.75 (0.72-0.78) |
| stock, read about 4K | 4,138-4,179 | 0 | 2-8 | 6 | 1,625 (1,622-1,640) | not measured | 2.58 (2.57-2.60) |
| combined, read about 4K | 4,138-4,179 | 0 | 2-8 | 6 | 3,607 (3,499-3,640) | not measured | 1.18 (1.17-1.23) |
| stock, read about 7K | 7,065-7,132 | 0 | 2-8 | 6 | 2,026 (2,020-2,030) | not measured | 3.53 (3.50-3.56) |
| combined, read about 7K | 7,065-7,132 | 0 | 2-8 | 6 | 4,240 (4,183-4,292) | not measured | 1.71 (1.67-1.73) |
| stock, read about 29K | 28,711-28,905 | 0 | 8-8 | 6 | 2,410 (2,399-2,424) | not measured | 11.97 (11.93-12.09) |
| combined, read about 29K | 28,711-28,905 | 0 | 8-8 | 6 | 4,809 (4,770-4,822) | not measured | 6.05 (6.01-6.09) |
| stock, write | 41-102 | 0 | 300-300 | 18 | n/a (short prompt) | 120.2 (113.9-125.6) | 0.43 (0.34-0.58) |
| combined, write | 41-102 | 0 | 300-300 | 18 | n/a (short prompt) | 164.3 (134.8-178.8) | 0.36 (0.31-0.51) |

- Writing, all tokens divided by all writing time: stock 119.6 tok/s, combined 157.2 tok/s.
- VRAM in use at the end of each start: 23,236 MiB for stock, 23,290 to 23,298 MiB for combined.
- No failed requests and no skipped cases. Every request is in `results.json`; start-up lines are in `engine-log-excerpt.txt`.

### Earlier antchonk runs, not an even comparison

Measured a day earlier with a different set of eight prompts. antchonk 0.3 ran with its own settings and 256K context, two starts: writing 179 and 181 tok/s, reading a 32K-size prompt 4,734 and 4,706 tok/s. In that same test an earlier build of `combined` at 1M context wrote 172 to 174 tok/s and read 4,741 to 4,776.

So antchonk wrote slightly faster there, with a quarter of the context. Do not compare these numbers with the table above.

## Correctness and limitations

- **Not identical to stock.** Next-token probabilities at 3,200 fixed positions, over the 64 most likely tokens:

| | mean KL | same top token | top token changed where stock was over 90% sure |
| --- | ---: | ---: | ---: |
| combined against stock, reading in one pass | 0.0022 | 97.72% | 0 |
| combined against stock, token by token | 0.0030 | 96.75% | 0 |
| stock against itself, one pass against token by token | 0.0025 | 96.78% | 0 |

  The difference is about as large as the one stock already has between reading and writing the same text. The texts are private and not included.
- **Small task check:** my own 48 tasks, one pass: stock 48, an earlier build of `combined` 47. One task is within chance, and the check is too small to show that quality is equal.
- **Not tested:** Linux, AMD, Intel and Apple; other NVIDIA cards; long-context recall; speed beyond 29K prompt tokens in this session; several requests at once; `strata bench run`.
- The settings were tuned on this PC with similar questions, so expect smaller gains elsewhere.
