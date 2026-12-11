# [Benchmark] Qwen4-35B-A3B GSQ-RCO IQ3_XXS on RTX 3050 Laptop / 16 GB RAM — custom Strata fork

> Community field report from 2026-12-08. This is a real conversational inference on a custom Strata fork, not a run of upstream `Niko1221/Strata:main` and not a standard benchmark-protocol result.

## Summary

Qwen4-35B-A3B GSQ-RCO IQ3_XXS loaded and completed a 320-token conversational generation on an MSI laptop with a 4 GiB RTX 3050 and 16 GB system RAM. The run used a hybrid CPU/GPU expert path, a 40×256 expert profile, and an external PLE GGUF.

Measured engine rates were **15.47 tok/s prefill** for a 49-token prompt and **6.34 tok/s decode** over 320 generated tokens. The answer's main content was coherent and answered both requested limitations, but the engine continued generating text after the turn-end marker. Speculative decoding accepted no drafts. These caveats are part of the result.

## Hardware and software

- Laptop: MSI Thin 15 B12UC.
- CPU: Intel Core i7-12650H.
- RAM: 16 GB system RAM; 32 GB swap.
- GPU: NVIDIA RTX 3050 Laptop, 4 GiB, compute capability 8.6 (sm_86).
- OS: Ubuntu 26.04.1 LTS.
- NVIDIA driver: 580.196.07; CUDA toolkit 13.4.92 (CUDA driver API 13.0).
- Engine source: `alesha-pro/Strata`, commit `6328e2f1e9a0a959a34080ea510818c6107efbd3`, local Release CUDA build for sm_86.
- Model: Qwen4-35B-A3B GSQ-RCO IQ3_XXS.
- Source GGUF shard SHA-256: `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d`.
- Split trunk40 SHA-256: `9d64929a3823271cf857eeae5e2e237c706dbbdb3fa5d976af8540be27d0a23b`.
- Expert profile: 40 layers × 256 experts; SHA-256 `b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36`.
- External PLE GGUF SHA-256: `419b93856e79a6f23381698d3b6b75042c57786af92c3010405b7b808dc4b4`.
- Native pack: IQ3_XXS pack with 231 native tensors, 321 converted tensors (80 exact, 241 rounded; maximum absolute conversion error 0.0156), and a 1.74 GiB expert arena.

## Configuration

The conversational run used:

- `--pool-workers 4`
- `--prefill 128`
- `--spec 2`
- `--max-context 512`
- `--max-new 320`
- Prompt token file generated with the pack's Qwen4 tokenizer; 49 prompt tokens reported by the engine.
- Native trunk40 GGUF, IQ3_XXS pack, 40×256 expert profile, and external PLE GGUF.

The engine reported 528 resident GPU expert slots and a page-locked host-memory expert tier. Experts not resident in GPU/host tiers were read from files. The PLE was active in the inference path.

## Results

| Measurement | Result |
|---|---:|
| Prompt tokens | 49 |
| Prefill | **15.47 tok/s** (3,166.7 ms) |
| Time to first token | 7,966.0 ms |
| Generated tokens | 320 |
| Decode | **6.34 tok/s** (50,475.8 ms) |
| Speculative rounds | 320 |
| Drafts accepted | 0 of 8 |
| Process exit | 0 |

## Answer-quality and runtime observations

The visible answer correctly defined a language model and explained hallucinations and temporal staleness as practical limitations. The requested substantive answer was complete.

Two limitations were observed:

1. Text continued after the assistant turn-end marker, including an unrelated postamble. Clean turn termination is therefore **not validated**.
2. Speculative decoding accepted **0 of 8** drafts. No speculative speedup is demonstrated.

The initial eight-token smoke also exited successfully. The 96-token and 192-token conversational runs were progressively capped and incomplete; the 320-token run is the complete-answer measurement reported above. These are different output caps, not repeated benchmark samples.

## Validation status

**Passed**
- Local Release CUDA build targeting sm_86.
- GGUF split and native pack creation.
- Expert profile structural checks.
- End-to-end model load and inference with the PLE active.
- Conversational answer's main semantic content.

**Failed / incomplete**
- Clean end-of-turn behavior: unexpected postamble after the turn-end marker.
- Speculative acceptance: zero accepted drafts.

**Not run**
- Upstream `Niko1221/Strata:main` build or execution.
- Standard `strata bench run` protocol.
- Repeated samples, confidence intervals, or a controlled baseline.
- A complete independent PLE parity check: the available helper did not resolve the PLE's split metadata as a complete single-file input. This did not prevent the reported inference.

## Interpretation and limits

This is evidence that this **custom fork and its hybrid runtime** can serve a coherent Qwen4-35B-A3B conversation on a 4 GiB GPU / 16 GB RAM machine. It must not be used as a direct upstream-engine performance comparison: the fork, engine path, model preparation, and short 49-token prompt differ from the upstream standard suite.

The result is a single run, not a statistically repeated benchmark. The prefill figure is for the 49-token prompt only; it is not comparable to 4K/16K prompt-throughput figures.

## Full report and raw evidence

The experiment report, raw logs archive, and SHA-256 manifest are preserved in LEONES:

- [LEONES technical report](https://github.com/robertosantosx2/LEONES/blob/main/docs/subprojects/Strata/QWEN4-35B-A3B-GSQ-RCO-IQ3-XXS-MSI-2026-12-08.md)
- [Raw logs archive and checksum](https://github.com/robertosantosx2/LEONES/tree/main/evidence/strata/qwen4-35b-a3b-msi-2026-12-08)

No model weights, GGUF files, native pack, PLE weights, or executable are included in this repository change.
