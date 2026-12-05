# Community benchmark: AMD Radeon RX 570 (gfx803), Inkling-2-Mini against llama.cpp

**Strata decodes at 7.10 tok/s**, llama.cpp (CPU) at 1.90 tok/s (3.7x slower), llama.cpp (Vulkan) at 1.89 tok/s (3.8x slower).

The same model file, the same settings and the same prompt on every engine: Strata's own HIP engine, llama.cpp's CPU backend and llama.cpp's Vulkan backend.

## Hardware and software

- GPU: AMD Radeon RX 570; 4096 MiB VRAM.
- CPU: AMD Ryzen 5 3600 6-Core Processor; 12 threads.
- RAM: 47.0 GiB.
- OS: Linux; kernel 6.18.55.
- Driver: the amdgpu kernel driver (the card's own); the Vulkan backend of llama.cpp used Mesa's RADV.
- Strata: the source tree this report was made from (commit 5f5399bd5f00); engine 0.1.70, compiled from source for gfx803 (ROCm 5.7).
- llama.cpp: version: 1.1.0-dev (build 12939, commit unknown) (the pinned upstream build), the CPU backend and the Vulkan backend.
- The Strata arm ran from the Nix package: the engine, the model file and the tokenizer came from the store, so the same inputs give the same bytes on every machine.
- The model file: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 11425259648 bytes, sha256 `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.

## Model and configuration

- Context 32768 tokens, one request at a time, 12 threads, greedy (temperature 0), thinking off.
- The same prompt text for every engine: the Strata server's own renderer wrote it, and the two llama.cpp arms read that text as a raw completion (llama.cpp's Inkling chat parser drops the answer when the prompt already opened the text turn).
- The Strata arm's placement: 0.00 GiB of the experts in the card, 12.69 GiB of the experts in the RAM (the Terminal's own plan for this card and this machine's RAM).
- The llama.cpp arms: the same file, `-ngl 0` on the CPU and no `-ngl` on Vulkan, so llama.cpp's own `--fit` decided what fits on the card.

## Method

- Every round starts every engine fresh (the model is too big to keep two loaded), the arm order rotates, and the next arm waits until the card's memory is back to what it was.
- The rates are the engines' own timings (prompt and decode tok/s); the latencies are the client's clock.
- The cells: the short questions (38 tokens of prompt), a 4016-token prompt and a 15786-token prompt.
- The long prompts are the benchmark's own word list, repeated to the length asked for: they measure the prompt path, not the model's reading.
- The answer cap: 256 tokens for the long cells, 100 for the short ones.

## Results

| arm | cell | n | failed | prompt tok/s | decode tok/s (median) | TTFT s | first answer s | total s | output tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp (CPU) | short | 9 | 0 | 2.24 | 1.90 | 14.71 | 14.71 | 66.81 | 100.00 |
| llama.cpp (CPU) | 4k | 1 | 0 | 2.09 | 1.70 | 1918.04 | 1918.04 | 2018.86 | 172.00 |
| llama.cpp (CPU) | 16k | 1 | 0 | 1.94 | 1.26 | 8120.61 | 8120.61 | 8257.10 | 173.00 |
| llama.cpp (Vulkan) | short | 9 | 0 | 2.03 | 1.89 | 15.41 | 15.41 | 73.89 | 100.00 |
| llama.cpp (Vulkan) | 4k | 1 | 0 | 9.90 | 1.68 | 405.77 | 405.77 | 502.61 | 164.00 |
| llama.cpp (Vulkan) | 16k | 1 | 0 | 9.44 | 1.26 | 1672.66 | 1672.66 | 1822.87 | 190.00 |
| Strata | short | 9 | 0 | 4.00 | 7.10 | 8.35 | 8.35 | 22.60 | 100.00 |
| Strata | 4k | 1 | 0 | 32.00 | 7.00 | 125.70 | 125.70 | 148.97 | 162.00 |
| Strata | 16k | 1 | 0 | 32.50 | 6.60 | 486.30 | 486.30 | 515.70 | 193.00 |

### The card and the host, per arm

| arm | requests | model load s | peak VRAM MiB | peak RSS GiB | system used GiB |
|---|---:|---:|---:|---:|---:|
| llama.cpp (CPU) | 11 | 6.0 | 143 | 12.56 | 11.89 |
| llama.cpp (Vulkan) | 11 | 30.0 | 3943 | 12.4 | 14.29 |
| Strata | 11 | 24.0 | 3507 | 14.27 | 23.28 |

The system had 9.02 GiB in use before the first engine started.

## Correctness and limitations

- llama.cpp's own placement: On this card it fit none: a separate load with llama.cpp's verbose output says 0 of 49 layers offloaded, the model mapped into system memory (10,884.55 MiB), the KV caches on the CPU (1,024.00 MiB for the 32,768 cells and 240.00 MiB for the 1,536 short-window cells), and the card holding the compute buffers (5,780.50 MiB reserved). The load's own lines are in [fit.log](fit.log).
- One card, one model file and one machine: the numbers are this card's, not a class of cards.
- The machine was not isolated: other programs on it may have added small noise.
- Speed is not answer quality: the same two questions were asked on every engine (the answers are in [answers](answers/), one file per engine).
- The Strata arm ran with Strata's own HIP engine; the two llama.cpp arms ran with the pinned upstream build.
- Every row is in [runs.json](runs.json); the exact prompts are in [prompts](prompts/).