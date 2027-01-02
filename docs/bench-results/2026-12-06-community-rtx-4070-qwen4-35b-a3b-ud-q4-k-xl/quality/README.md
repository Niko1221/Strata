# Answer quality: five Qwen4-35B-A3B builds on an RTX 4070 12 GB

Measured on 2026-12-05 and 2026-12-06 on the machine of the [main report](../README.md) (Ryzen 7 7800X3D, 64 GB DDR5,
RTX 4070 12 GB, Linux). The question: which Qwen4 build to pick on a 12 GB card, and what it costs against
Qwen3.8-Flash-Next. These are small samples of public benchmarks, run one way; they compare the builds with each other,
they are not leaderboard numbers.

## Method

- **Questions (454):** all 164 HumanEval problems; 150 GSM8K test problems (`random.Random(0).sample` of the 1,319);
  MMLU-Pro test, the first 10 rows of each of the 14 categories (140) from the Hugging Face datasets server.
  [`prep.py`](prep.py) builds `tasks.jsonl` from
  `https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz`,
  `https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl` and
  `TIGER-Lab/MMLU-Pro`; the resulting `tasks.jsonl` has SHA-256
  `c3f475be474ef820eb32e52fbf63a551fa7e51e62a9d2ca3cfb86e15166d991b`.
- **Prompts:** HumanEval asks for the complete function in one ```` ```python ```` block; GSM8K and MMLU-Pro ask for a last
  line `ANSWER: <number>` / `ANSWER: <letter>`.
- **Requests ([`run.py`](run.py)):** OpenAI `/v1/chat/completions`, one at a time, `temperature 0`, `max_tokens 16384`,
  thinking on at the server's default effort, no system prompt.
- **Scoring ([`score.py`](score.py)):** HumanEval: the last code block is run with the problem's tests (`python -I`,
  10 s timeout); GSM8K: the last `ANSWER:` number (else the last number) must equal the reference; MMLU-Pro: the `ANSWER:`
  letter. Pairwise differences use an exact McNemar test on the discordant questions.
- **Per question:** [`per-question.csv`](per-question.csv) (id, suite, configuration, correct, completion tokens, seconds,
  finish reason) for every configuration below; full tables in [`score-all-454.txt`](score-all-454.txt) and
  [`score-mtp-vs-no-mtp-150.txt`](score-mtp-vs-no-mtp-150.txt).

## Configurations

On the RTX 4070 (Strata 0.2.26 or later, 128K context, vision off, `--tune skip`):

| Name | Build | Engine |
| --- | --- | --- |
| q4-ud-q4kxl | Unsloth UD-Q4_K_XL GGUF, prepared by setup | `q4_lite` 0.1.75.1, no MTP (`--spec 2` lookup), `--kv-resident 4096` |
| q4-ud-iq4xs | Unsloth UD-IQ4_XS GGUF | same |
| q4-ud-iq3xxs | Unsloth UD-IQ3_XXS GGUF | same |
| q4-balanced | Strata `Qwen4-35B-A3B-Balanced.strata`, PLE Q8_0 | `q4_lite` 0.1.74 (MTP left off by the engine on this card) |
| q4-compact | Strata `Qwen4-35B-A3B-Compact.strata` | `q4_lite` 0.1.74, MTP on |

References (Qwen3.8 family, not Qwen4):

| Name | Model and machine |
| --- | --- |
| fn-iq3s-4070 | Qwen3.8-Flash-Next IQ3_S on the same RTX 4070, Strata engine 0.1.69, DFlash2, `STRATA_ROUTE_TAIL_SKIP=7` (skips low-weight experts: not lossless) |
| fn-udiq4xs-2x5070ti | Qwen3.8-Flash-Next Unsloth UD-IQ4_XS on 2x RTX 5070 Ti, Ryzen 9 9950X, Windows, Strata 0.2.23 / engine 0.1.70 |
| 27b-nvfp4-5090 | Qwen3.8-27B NVFP4 (dense) on an RTX 5090 with vLLM 0.34.0, `--reasoning-parser qwen3`; vLLM has no thinking budget, so 12 answers hit 16,384 tokens with no final answer and count as wrong |

## Results (454 questions)

| Configuration | HumanEval /164 | GSM8K /150 | MMLU-Pro /140 | **All** | Tokens per answer | Seconds per answer | tok/s | Cut at 16,384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q4-ud-q4kxl | 158 | 146 | 120 | **93.4 %** | 570 | 4.9 | 116.9 | 0 |
| q4-ud-iq4xs | 158 | 146 | 116 | 92.5 % | 545 | 4.0 | 137.5 | 0 |
| q4-ud-iq3xxs | 154 | 145 | 120 | 92.3 % | 581 | 4.2 | 137.9 | 0 |
| q4-balanced | 156 | 147 | 116 | 92.3 % | 632 | 16.4 | 38.6 | 0 |
| q4-compact | 156 | 140 | 105 | 88.3 % | 1,294 | 11.6 | 112.0 | 0 |
| fn-iq3s-4070 | 160 | 145 | 122 | 94.1 % | 1,384 | 17.3 | 80.1 | 2 |
| fn-udiq4xs-2x5070ti | 161 | 147 | 126 | 95.6 % | 1,114 | 11.3 | 98.6 | 1 |
| 27b-nvfp4-5090 | 157 | 145 | 115 | 91.9 % | 1,552 | 20.1 | 77.3 | 12 |

tok/s here is completion tokens over wall time per request (thinking included, prompt time included), not the engine's
decode rate.

Paired (exact McNemar, all 454): UD-Q4_K_XL vs UD-IQ4_XS p = 0.45, vs UD-IQ3_XXS p = 0.38, vs Balanced p = 0.30,
vs Flash-Next IQ3_S on the same card p = 0.65, vs Flash-Next UD-IQ4_XS p = 0.041; Flash-Next UD-IQ4_XS vs Qwen4
UD-IQ4_XS p = 0.003; Balanced vs Compact p = 0.008.

- **The three Unsloth builds cannot be told apart on 454 questions**; UD-Q4_K_XL is ahead on paper. All three think
  briefly (545-581 tokens per answer) and none was cut off.
- **The `.strata` Compact build loses about 5 points**, mostly on MMLU-Pro (75.0 %, law 3/10), and thinks twice as long as
  the others. Balanced matches the Unsloth builds on score but runs at 38.6 tok/s on this card.
- **Against Qwen3.8-Flash-Next:** UD-Q4_K_XL is level with Flash-Next IQ3_S on the same card (p = 0.65) at 3.5x shorter
  time per answer; Flash-Next at a 4-bit quant on a larger setup is about 2 points ahead (p = 0.041).

## MTP does not change the score

UD-Q4_K_XL with MTP K=3 (`--mtp on`, the configuration of the main report) on the first 50 questions of each suite (in `tasks.jsonl` order),
against the same 150 questions of the run without MTP:

| | HumanEval /50 | GSM8K /50 | MMLU-Pro /50 | All | Seconds per answer | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no MTP | 50 | 48 | 44 | 94.7 % | 3.7 | 111.9 |
| MTP K=3 | 50 | 49 | 44 | 95.3 % | 3.2 | 147.2 |

One question differs (GSM8K 255, right only with MTP), p = 1.0. The texts are not bit-identical: 38 of 150 answers are
the same word for word, so the verify path's arithmetic changes some greedy choices, without a measurable effect on the
score.

## Limitations

One run per configuration at temperature 0; 454 questions separate differences of about 3 points or more. No tool calls,
long context or vision were tested. The Flash-Next and 27B rows come from other machines and engines and are references
only. HumanEval checks only the given tests.
