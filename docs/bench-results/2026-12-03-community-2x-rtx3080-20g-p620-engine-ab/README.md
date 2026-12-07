# Community benchmark: 2x RTX 3080 20 GB (sm_86, no NVLink), Threadripper PRO 5955WX, engine 0.1.69 vs 0.1.72

**Engine 0.1.72 is level with 0.1.69 on this machine**: decode is 120.4 tok/s against 121.7 tok/s (medians of six
repetitions each, −1.1%), and no Qwen3.8-Flash-Next prefill case moves by more than 3%. I measured this on 2026-12-02
and 2026-12-03 on the Lenovo ThinkStation P620 I own — two RTX 3080 20 GB cards, an AMD Ryzen Threadripper PRO
5955WX and 125 GiB of RAM.

The more useful result is about the measurement: with speculative decoding on, decode here has two modes, and the
twelve repetitions of the two six-rep arms span 109.2 to 172.7 tok/s (about 58%). My first pair of repetitions made
0.1.72 look 45% faster; six repetitions each put it at −1.1%.

This is the second 2x RTX 3080 20 GB report in `docs/bench-results/`. The other one is
[noon-at-cgn's 2026-10-08 report](../2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md), on a Xeon
E5-2696 v4 in a Proxmox LXC container. Mine is a different machine — different CPU, RAM, power limits and software
stack — and this report is an engine A/B plus a set of configuration contrasts, not a single-point speed number. I do
not compare the two reports' throughput.

The A/Bs are 0.1.69 → 0.1.72 on both Qwen3.8-Flash-Next quants and 0.1.70 → 0.1.72 on Inkling-2-Mini; a Hy4-Flash pair
from 0.1.64 → 0.1.67 is included as older context. The harness is my own `bench.py` in this directory, not
`strata bench run`. Per `docs/COMMUNITY_BENCHMARKS.md` this is therefore not a standard or approved result. Every
result row used here is shipped under `results/`.

## Hardware and software

| | |
| --- | --- |
| Machine | Lenovo ThinkStation P620, one socket |
| GPU 0, GPU 1 | NVIDIA GeForce RTX 3080, 20,480 MiB each (sm_86), driver 580.196.07, power limit 320.00 W each (stock, no undervolt) |
| GPU link | `nvidia-smi topo -m`: `PHB` between GPU 0 and GPU 1 — one PCIe host bridge, no NVLink. `pcie.link.gen.current` 1, width x16 on both cards in the capture |
| GPU 2 | NVIDIA RTX A3000 Laptop GPU, 12,288 MiB. Not used by any number in this report |
| CPU | AMD Ryzen Threadripper PRO 5955WX, 16 cores / 32 threads, 1 socket |
| RAM | 125 GiB total, 8.0 GiB swap. At capture: 2.3 GiB free, 89 GiB buff/cache, 77 GiB available |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic |
| CUDA | 13.2 (`nvcc` V13.2.86) |
| Engine | `0.1.69-linux-x86_64-cuda-cuda13` and `0.1.72-linux-x86_64-cuda-cuda13`, from the `engine` field of the rows |

The two 3080s are modified 20 GB cards, not an official SKU; `nvidia-smi` reports 20,480 MiB per card. The `engine`
field records the version that was requested: for the Qwen arms that is the binary that ran, and for the two
shape-engine models it records intent only ([METHOD-NOTES.md](METHOD-NOTES.md), item 3). The raw `nvidia-smi`,
`lscpu`, `free`, OS and `nvcc` output is in [machine.txt](machine.txt).

## Model and configuration

| Model | Quantization | Size (measured) | Engine versions | Parallelism |
| --- | --- | ---: | --- | --- |
| Qwen3.8-Flash-Next | Unsloth UD-Q4_K_XL, 4-bit K-quant | 103.7 GiB | 0.1.69 → 0.1.72 | layer split over both 3080s, expert cache, speculative decoding |
| Qwen3.8-Flash-Next | Unsloth UD-Q6_K_XL, 6-bit K-quant | 157.5 GiB | 0.1.69 → 0.1.72 | same |
| Inkling-2-Mini SQ-20 | — | 18.0 GiB | 0.1.70 → 0.1.72 | single card |
| Hy4-Flash SQ-96 | — | not measured | 0.1.64 → 0.1.67 | historical pair, see the Hy4 table |

Sizes are the on-disk weights recorded in [model-provenance.json](model-provenance.json) (`du -sb` on the model
directory; GiB = bytes / 2^30): 111,334,654,784 bytes for Q4, 169,165,383,114 for Q6 and 19,346,685,952 for Inkling.
The Hy4 `.strata` file is not on the machine now, so its size is not measured and not estimated here.

- The Qwen3.8-Flash-Next runs use the engine's auto layer split over the two 3080s and the expert cache, with the
  model's MTP draft: `--spec 4 --spec-min-p 0.5` and the MTP file in the Q4 and Q6 configs. The auto split resolved to
  24 in the baseline arms and to 22 in the C1 arm; that change is one reason the C1 arm supports no conclusion (see
  [Four tuning contrasts](#four-tuning-contrasts-on-0172)).
- Speculation off is `bench.py --spec off`, which removes `--spec`, `--spec-min-p`, `--mtp`, `--mtp-hnorm` and
  `--mtp-safe` from the same configuration; the off rows record `draft_n` 0. The off arms therefore differ in
  speculation as a whole, not in one flag.
- Inkling-2-Mini and Hy4-Flash carry no `--spec`/`--mtp` flags in their engine argv, and their rows record `draft_n` 0,
  so no speculative decoding is involved in those two tables.
- Hy4-Flash is the older pair, engine 0.1.64 against 0.1.67. 0.1.67 was already the active version before this
  update and 0.2.24 has no change for Hy4; read that table as context, not as an effect of 0.1.72.
- `--vision` is off and `temperature=0` in every run in this report.

The exact engine argv of each arm, with `--vision` removed, is in [start-command.txt](start-command.txt); the four
panel configs it loaded are in [configs/](configs/).

## Method

- `bench.py` in this directory produced every number here; nothing else was used. It serialises runs with `flock`,
  stops any engine the panel had started and drains its port, starts the engine for the version under test — the Qwen
  arms pin the engine binary by absolute path, the Inkling and Hy4 arms pin the shape-engine package — sends one
  warm-up request after the engine reports loaded, then sends the measured requests.
- Every request carries a unique nonce, so the prefix cache cannot turn a 31.2k-token prompt into a few-digit
  `prompt_n`. Without it the second repeat of a prompt came back with `prompt_n` 5 and a prefill rate computed over
  5 tokens ([METHOD-NOTES.md](METHOD-NOTES.md), item 1).
- Every metric is read from the engine's own `timings` line: `prompt_per_second` (prefill), `predicted_per_second`
  (decode), `draft_n_accepted`/`draft_n` (acceptance) and `prompt_ms`. No client-side rate is reported.
- Results are appended per request to `results/<tag>.jsonl`; those files ship unconverted.
- TTFT below is the engine's `prompt_ms` on the same request, not a client time-to-first-token. No client-side
  latency was measured.
- The Qwen cases: `prefill_2k` sends about 1,963–1,967 tokens and asks for 1 token of output; `prefill_32k` sends
  about 31.2k; `prefill_120k` sends about 117.1k; `decode` sends about 292 tokens and generates 256; `decode_long32k`
  sends 31.2k and generates 128. The Inkling decode prompt is about 293 tokens.
- Repetitions: 2 per prefill arm on the Qwen models and 3 on Inkling and Hy4, 6 per version for the decode comparison
  that carries the conclusion, and 1–3 elsewhere. The `n` is printed in every table.
- The prefill and `decode_long32k` rows of the Q4 table are the two repetitions of `results/qwen4-{old,new}-specon.jsonl`;
  the six-repetition decode rows are `results/fin-q4-{old,new}-cold.jsonl`. An earlier two-repetition decode arm is
  still shipped, in the same `specon` files, and is not the source of the Q4 decode comparison in the table below (see
  [The finding](#the-finding-decode-throughput-has-two-modes-under-speculative-decoding)).

## Results

### Qwen3.8-Flash-Next, UD-Q4_K_XL (both cards)

Prompt speed for the prefill rows, decode speed for the decode rows, tok/s. Brackets are [min–max].

| Case | 0.1.69 | 0.1.72 | Change |
| --- | ---: | ---: | ---: |
| `prefill_2k`, 1,963–1,967 tok, n = 2 | 1,174.2 [1,138.1–1,210.4] | 1,142.8 [1,116.1–1,169.6] | −2.7% |
| `prefill_32k`, ≈31.2k tok, n = 2 | 3,080.8 [3,053.6–3,107.9] | 3,083.5 [3,056.3–3,110.7] | +0.1% |
| `prefill_120k`, 117,120 / 117,125 tok, n = 1 | 3,803.4 | 3,856.3 | +1.4% |
| `decode`, 6 reps, median | 121.7 [116.9–172.7] | 120.4 [109.2–143.7] | −1.1% |
| `decode_long32k`, 31.2k + 128 tok, n = 2 | 118.4 [117.6–119.2] | 108.8 [99.2–118.5] | −8.1% |

`decode_long32k` has two samples per version and sits inside the same two-mode spread as `decode`; I do not read its
−8.1% as a version effect. The 120k prompt was 117,120 tokens on 0.1.69 and 117,125 on 0.1.72, one sample each.

TTFT, engine `prompt_ms` from the same request:

| Case | 0.1.69 | 0.1.72 |
| --- | ---: | ---: |
| `prefill_2k` | 1.68 s | 1.72 s |
| `prefill_32k` | 10.14 s | 10.13 s |
| `prefill_120k` | 30.79 s | 30.37 s |

### Qwen3.8-Flash-Next, UD-Q6_K_XL

| Case | 0.1.69 | 0.1.72 | Change |
| --- | ---: | ---: | ---: |
| `prefill_2k`, n = 2 | 933.8 [891.8–975.8] | 937.2 [882.0–992.5] | +0.4% |
| `prefill_32k`, n = 2 | 3,196.2 [3,185.1–3,207.3] | 3,193.8 [3,179.5–3,208.2] | −0.1% |
| `decode`, n = 2 | 105.7 [104.8–106.6] | 103.5 [103.4–103.6] | −2.1% |

`prefill_120k` is not feasible on this machine with the 6-bit weights: two attempts per version, all four not ready
within 900 s, and the case is excluded. That is 157.5 GiB of weights plus a 117k context against this machine's RAM
and I/O budget, not an engine defect.

### Inkling-2-Mini SQ-20 (one card, 0.1.70 vs 0.1.72)

| Case | 0.1.70 | 0.1.72 | Change |
| --- | ---: | ---: | ---: |
| `prefill_2k`, ≈2,350 tok, n = 3 | 1,452.4 [1,452.2–1,452.5] | 1,444.8 [1,443.6–1,445.9] | −0.5% |
| `prefill_32k`, ≈38,330 tok, n = 3 | 1,324.6 [1,317.0–1,331.1] | 1,315.5 [1,311.3–1,320.3] | −0.7% |
| `decode`, ≈293 tok + 256 tok, n = 3 | 71.4 [68.0–71.6] | 70.6 [67.6–70.9] | −1.1% |

`prefill_120k` does not apply: the case prompt is about 143,958 tokens, above Inkling's 131,072-token context, and
both versions return HTTP 400. This model runs without speculative decoding here, and these values do not show the
two-mode pattern seen on the Qwen runs.

### Hy4-Flash SQ-96 (0.1.64 vs 0.1.67, historical)

| Case | 0.1.64 | 0.1.67 | Change |
| --- | ---: | ---: | ---: |
| `prefill_2k`, ≈1,916 tok, n = 3 | 433.7 [406.6–435.3] | 404.8 [401.4–408.8] | −6.7% |
| `prefill_32k`, ≈31,035 tok, n = 3 | 849.7 [845.9–854.0] | 823.9 [823.0–827.8] | −3.0% |
| `decode`, n = 3 | 21.0 [20.6–21.6] | 22.8 [21.7–30.5] | +8.6%, very high variance |

0.1.67 was already the active version before this update, and 0.2.24 has no change for Hy4. The two columns
therefore cannot be read as a gain or a regression caused by the 0.1.69 → 0.1.72 update; the pair is here only as a
same-machine reference point for the older engine.

### Speculative decoding on and off, Q4

| Engine | speculation on | speculation off | Net |
| --- | ---: | ---: | ---: |
| 0.1.69 | 113.7 (n = 2) | 72.2 [71.5–72.7] (n = 3) | 1.57x |
| 0.1.72 | 120.4 (6-rep median) | 71.6 [71.4–72.5] (n = 3) | 1.68x |

The 0.1.69 on value is the median of the two-repetition `qwen4-old-specon` decode arm; the 0.1.72 on value is the
six-repetition median. The off arms are three repetitions each.

The base decode path is the same in both versions: with speculation off, 72.2 tok/s on 0.1.69 against 71.6 on
0.1.72 (−0.8%), and all six off values in both versions sit between 71.4 and 72.7 tok/s. So 0.1.72 does not change
plain decoding; the difference between the on arms is the acceptance rate, and that moves with the generated content.

### Four tuning contrasts on 0.1.72

Same command, same execution order, same configuration. Baseline is three repetitions of the unmodified command.

| Arm | Change | `decode` | `decode_long32k` | Verdict |
| --- | --- | ---: | ---: | --- |
| baseline | none | 116.9 [116.7–118.6] | 113.5 [103.1–117.2] | — |
| control | `--drop --pipeline-windows` | 111.0 [102.1–127.4] | 106.3 [102.9–114.0] | −5.0% / −6.3%: pipeline windows are a net gain, do not disable |
| C1 | `STRATA_MTP_STAGE0=1` | 109.9 [105.0–147.8] | 111.7 [88.7–114.4] | no evidence; auto layer split moved 24 → 22 (confound) |
| C2 | `--kv-resident 131072` | 118.6 (n = 1) | 104.7 (n = 1) | long −7.8% and expert cache slots 8,487 → 8,230 (−3.0%): excluded |
| C5 | `STRATA_PREFILL_CPU_SHARE=0` | — | — | order-confounded, no conclusion (below) |

C5 changed prefill, not decode: `prefill_2k` 737.5 [717.4–757.7] tok/s and `prefill_32k` 3,085.3 [3,058.6–3,112.1]
tok/s. In that arm the 2k case ran after the 32k case, while the historical baseline order is the reverse, so the arm
is order-confounded and I draw no conclusion from it. C2 is one sample per case; it is excluded on the expert-cache
count as well.

## The finding: decode throughput has two modes under speculative decoding

Six repetitions of each version on the Q4 configuration, listed in execution order. Acceptance is
`draft_n_accepted/draft_n` from the same request.

| Rep | 0.1.69 tok/s | 0.1.69 acceptance | 0.1.72 tok/s | 0.1.72 acceptance |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 172.7 | 86.9% | 111.4 | 68.0% |
| 2 | 116.9 | 70.8% | 143.7 | 82.0% |
| 3 | 117.8 | 73.2% | 109.2 | 71.2% |
| 4 | 135.9 | 82.5% | 123.7 | 73.3% |
| 5 | 121.7 | 77.2% | 118.8 | 74.5% |
| 6 | 121.6 | 78.3% | 122.1 | 77.5% |
| median | 121.7 | — | 120.4 | — |

Three more observations:

- The same machine, the same 0.1.72 and the same command, in a third arm (`base-clean`), gave **111.3 / 118.4 /
  177.9** tok/s over three repetitions. The 177.9 repetition had an acceptance of 88.8%.
- 0.1.69 reached 172.7 tok/s itself. The early "+45% for 0.1.72" was two single repetitions landing on opposite
  modes; with six repetitions each, the difference is −1.1%.
- Decode tracks the acceptance rate of the generation in front of it, though not monotonically: 68.0% → 111.4 tok/s
  and 88.8% → 177.9 at the ends, while 0.1.69's 82.5% repetition gives 135.9, below 0.1.72's 82.0% repetition at
  143.7. The peak is reached at 86.9% and 88.8%, not in between.

The high mode is not a warm-up curve: 0.1.69 goes high-low-low-intermediate-low-low and 0.1.72 goes
low-high-low-low-low-low, and the 177.9 sample in `base-clean` is the third repetition of that arm. In other words,
which mode a repetition lands in tracks what ran before it in the process, not only the flags. With
speculation off, the same six-value spread does not appear at all. A decode A/B with one or two repetitions per arm
reads a mode, not a setting: the 58% spread here is larger than every version and flag effect measured in this report.

## Limits

1. This is a self-built harness (`bench.py`), not the upstream `strata bench run`. Per `docs/COMMUNITY_BENCHMARKS.md`
   it is not a standard or approved result and does not reproduce a protocol run.
2. Decode is bimodal on this machine (see above). The Q4 version comparison uses six repetitions per version, and
   single values there are not usable on their own. The Q6 decode pair has n = 2 and the 0.1.69 speculation-on value
   n = 2, so those are weaker; `decode_long32k` has n = 2 and gets no conclusion.
3. Prefill has 2 samples per arm on the Qwen models, which is a low sample. The 120k case has 1 sample per version.
4. The Q6 120k case is infeasible here: both versions needed more than 900 s to become ready, twice each. That is
   this machine's RAM and I/O budget, not an engine defect.
5. Acceptance varies with the generated content, and this report does not hold the content fixed. `temperature=0` does
   not make the speculative path reproduce byte for byte.
6. I did not rerun the upstream standard protocol, did not validate any of this on a second machine, and ran no
   correctness, needle or agent checks for these arms.
7. The 3080s are modified 20 GB cards (not an official SKU), reported as 20,480 MiB by `nvidia-smi`. The 320 W limit
   is the stock limit; no undervolt was applied.
8. TTFT is the engine's `prompt_ms`, not client time-to-first-token. No client-side latency, memory or power telemetry
   was captured for this report.
9. The old-arm components are no longer installed on this machine: Control 0.1.70, engine 0.1.69 and the Inkling
   shape 0.1.70 are gone, so the Qwen and Inkling old arms cannot be re-run here as they stand. Only the Hy4 pair can
   ([start-command.txt](start-command.txt), section 3). The rows in `results/` were produced while those components
   were installed.

## What this suggests

On this machine the 0.1.69 → 0.1.72 upgrade is a wash: no Qwen prefill case moves by more than 3%, and decode is
−1.1% inside a 109–173 tok/s spread. What actually moves decode is the draft acceptance rate of the generation in
front of it, which tracks the content and what ran before it, and the flags are second-order next to it. An A/B
that wants to separate two engine versions should fix the execution order, repeat at least 3 times (6 is better) and
report the median with its range, because one or two repetitions will read a mode. That is the one addition I would
make to the Measurements section of `docs/BENCHMARK_PROTOCOL.md`, which already asks for medians, minima, maxima and
sample counts but sets no minimum number of repetitions.

## Files

- [machine.txt](machine.txt): the raw `nvidia-smi`, `nvidia-smi topo -m`, `lscpu`, `free`, OS and `nvcc` output.
- [bench.py](bench.py): the harness that made every measurement here.
- [start-command.txt](start-command.txt): how an arm is started, the effective engine argv of each model, and how the
  version is pinned.
- [configs/](configs/): the four panel configs the harness loaded (Q4, Q6, Inkling, Hy4).
- [model-provenance.json](model-provenance.json): the resolved model and engine identities.
- [METHOD-NOTES.md](METHOD-NOTES.md): the four measurement faults found while running this, and which file shows
  each one.
- `results/`: 23 JSONL files, one per arm, one row per request, the tag in each row and in the filename. The `fin-q4-{old,new}-cold` files
  hold the six-repetition decode arms, `qwen4-{old,new}-specon` the prefill and `decode_long32k` rows, `opt-*` the
  tuning arms, `base-clean` the third on-arm, and `fin-ink-*` / `fin-hy4-*` the Inkling and Hy4 tables.
  `results/SHA256SUMS` is the integrity manifest. Four `*-specon` files for Inkling and Hy4 are void pre-rerun data,
  shipped on purpose; the Inkling and Hy4 throughput numbers in this report come from the `fin-*` files.
