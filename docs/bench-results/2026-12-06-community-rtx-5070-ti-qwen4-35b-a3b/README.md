# Community benchmark: Qwen4-35B-A3B on one RTX 5070 Ti (Windows)

Measured on 2026-12-06 and 2026-12-07 by an owner of the machine, with
`terminal/tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own
timings; first-token times are measured by the client over HTTP. **Speed only: no correctness check was run.**

What was tested: three Qwen4-35B-A3B builds on a 16 GiB card at a 32,768-token context, each alone on the
5070 Ti, and two of them on both cards (the 4070 as the helper). The main limitation is the card: a 16 GiB card
holds only part of a 35B model, so the rest of the experts stream from RAM (the engine log says how many are
resident). The second limitation is the machine itself: repeating one configuration later in the same session
measured up to about 30 % faster (warm-up and card state), so small differences between configurations are not
reliable. The separate report
[2026-12-07-community-rtx-5070-ti-qwen4-kv-resident](../2026-12-07-community-rtx-5070-ti-qwen4-kv-resident/README.md)
measures that drift directly.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 5070 Ti, 16 GiB (16,303 MiB reported); a second NVIDIA GeForce RTX 4070,
  12 GiB, took part in the two "two cards" runs as the helper card. Power limits: 300 W (5070 Ti, as reported
  by `nvidia-smi`), 200 W (4070).
- CPU: AMD Ryzen 7 9700X, 8 cores / 16 threads. Installed RAM: 47.1 GiB. Storage: NVMe SSDs.
- OS: Windows 10 (10.0.19045). GPU driver: 617.42 (CUDA 13.4 is what the driver supports).
- Strata: project 0.1.75.2 (release 0.2.28 tree), engine `strata-q4-lite` 0.1.75.1. Not a git checkout: the
  Terminal was installed from the release, so there is no source commit.
- PCIe link as probed near idle: gen2 x16 on the 5070 Ti (idle link state; not a measured peak).
- Background workloads: not recorded. Nothing else was run on the cards during the measured runs.

## Model and configuration

- Model: Qwen Qwen4-35B-A3B. Three builds were measured:
  - **Compact** — Strata's own `.strata` tier for a 12–16 GB card, `Qwen4-35B-A3B-Compact.strata`
    (11.5 GB), with the PLE table `Qwen4-35B-A3B-PLE-Q8_0.gguf` (20.3 GiB locked in RAM).
  - **UD-IQ4_XS** — Unsloth GGUF (`unsloth/Qwen4-35B-A3B-GGUF`), shard 1 + the shared PLE shard 2,
    prepared at install into the engine's trunk view `trunk40-UD-IQ4_XS.gguf` plus a pack and the neutral
    `40x256` expert profile.
  - **UD-IQ3_XXS** — the same, smaller (shard 1 17.2 GB).
- Vision: on for the two GGUF builds (the picture reader `mmproj-BF16.gguf`, own tower, CPU, 8 threads);
  off for Compact.
- Context 32,768 tokens; KV `int8`; `--expert-cache auto`; `--prefill 4096`; `--vram-reserve-mib 512`;
  MTP sidecar on (`--mtp … --spec 2`); thinking off for the suite, temperature 0.
- The GGUF runs used the same PLE shard for both quants (`Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`):
  the second shard is the same file for every UD quant.

Exact engine arguments (one card, `.strata` Compact):

```text
strata-q4-lite.exe --model <models>\qwen4-35b-a3b\Qwen4-35B-A3B-Compact.strata
  --ple-gguf <models>\qwen4-35b-a3b\Qwen4-35B-A3B-PLE-Q8_0.gguf
  --max-ctx 32768 --kv int8
```

Exact engine arguments (one card, GGUF):

```text
strata.exe --serve --pack <data>\packs\qwen4-35b-a3b-ud-iq4_xs
  --native <models>\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
  --native-dense-gguf <models>\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf
  --ple-gguf <models>\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
  --expert-profile <models>\qwen4-35b-a3b\expert-profile-40x256.bin
  --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --vision --spec 2
  --max-context 32768
```

The two-card runs used the same argument lists with the engine's automatic layer split across both cards.

## Method

Run by `python tools/strata_bench.py --url http://127.0.0.1:8080` against a server started fresh for the run;
model loading is not timed. The suite is the tool's own: a short chat (three questions, up to 100 new tokens,
3 runs), fresh 4K and 16K word-list prompts (24-token cap, 3 runs each), and an agent session (system prompt,
four tools, five turns that each add about 1,500 words of a project file, 3 sessions). One warm-up chat and a
1K prompt are discarded first. Every prompt carries a unique tag, so the conversation cache cannot help the
fresh-prompt tests; the agent turns use the model's own earlier answers, so the cache numbers come from the
answer's usage. Ranges are the lowest and highest run.

## Results

One card (RTX 5070 Ti), 32,768-token context, 3 runs per test:

| Build | chat decode tok/s | chat TTFT s | 4K prompt tok/s | 16K prompt tok/s | agent decode tok/s | agent cache hit |
| --- | --- | --- | --- | --- | --- | --- |
| Compact (`.strata`) | **15.3** (14.1–19.8) | **0.38** (0.37–0.40) | 496.6 (495.9–496.6) | 492.9 (492.3–493.5) | **16.5** (2.8–19.0) | see data |
| UD-IQ4_XS | 11.3 (11.2–11.8) | 0.80 (0.78–0.83) | 680.8 (678.7–687.2) | 720.0 (717.8–724.8) | 11.2 (10.9–12.3) | 71.3 % |
| UD-IQ3_XXS | 11.2 (11.1–11.7) | 1.34 (1.29–1.53) | **692.3** (691.7–694.8) | **749.7** (748.7–750.5) | 12.6 (12.1–16.2) | see data |

Both cards (5070 Ti + 4070, the engine's automatic split), same context and suite:

| Build | chat decode tok/s | chat TTFT s | 4K prompt tok/s | 16K prompt tok/s | agent decode tok/s |
| --- | --- | --- | --- | --- | --- |
| UD-IQ4_XS | 8.1 (8.0–8.3) | 2.69 (2.60–3.03) | 429.4 (428.0–431.2) | 704.4 (704.1–708.5) | 8.0 (7.7–10.2) |
| UD-IQ3_XXS | 10.0 (10.0–10.5) | 2.02 (1.97–2.24) | 570.6 (566.8–571.2) | 713.5 (697.7–724.0) | 9.8 (8.7–11.1) |

What the numbers say, with the caution above in mind:

- **One card beat two cards on every metric in both comparisons** on this machine. Under WDDM the engine pins
  at most 8 GiB of the expert arena on a multi-GPU run ([MULTI_GPU.md](../../MULTI_GPU.md)), and the split
  divides the expert cache between the two cards, so more experts are read from RAM. The second card is not
  worth its electricity here.
- **Compact decodes fastest** (short chat 15.3 tok/s, ~+36 % over the best GGUF number) and answers in 0.38 s,
  but reads prompts more slowly (about 497 tok/s against 681–750).
- **UD-IQ3_XXS reads the longest prompts fastest** (749.7 tok/s at 16K) at a lower quality than IQ4_XS (3-bit
  against 4-bit); decode is close to IQ4_XS.
- The Compact agent-session figures have a wide range (decode 2.8–19.0 tok/s, first token 3.35–40.86 s): its
  expert cache was still filling. Treat the agent row for Compact as a warm-cache upper figure, not a floor.

Per-run data: `data/compact-32k-solo.json`, `data/ud-iq4-xs-solo.json`, `data/ud-iq4-xs-2gpu.json`,
`data/ud-iq3-xxs-solo.json`, `data/ud-iq3-xxs-2gpu.json`.

## Correctness and limitations

- Not measured: answer quality, recall, tool-call behaviour, concurrency, memory peaks. This is a speed suite.
- One machine, one quantization family, one context size (32,768 tokens). 4K and 16K fresh prompts were run;
  the tool's `--long` 32K prompt was skipped because it does not fit this context.
- The same configuration repeated later in the session measured up to about 30 % faster. Comparisons between
  configurations were made within one session; the ranges show the spread.
- Background load is not recorded; the card was idle apart from the measured server. Storage was not a
  measured factor (the models were already on disk; the PLE table sits in RAM).
- The 4070's power limit (200 W) and the idle PCIe link state were read from `nvidia-smi`; they are context,
  not controlled variables.
