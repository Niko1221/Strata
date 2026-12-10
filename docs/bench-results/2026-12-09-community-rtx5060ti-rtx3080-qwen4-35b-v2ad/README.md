# Community benchmark: RTX 5060 Ti 16 GB + RTX 3080 10 GB, Qwen4-35B-A3B v2-AD Q4_K_M at 131K and 262K

2026-12-09, contributor zapabob. Engine 0.1.77 (the fork's 0.2.29-intake integration,
Hakua 0.11.10, q4_lite shape component), Qwen4-35B-A3B-Uncensored-v2-AD Q4_K_M
trunk40 split (21.96 GB) with the n-gram PLE shard. Everything below was measured
on 2026-12-09 on this machine; the numbers the maintainer's own builds would give
were not measured and are not claimed.

## Hardware and software

- GPU: NVIDIA GeForce RTX 5060 Ti 16 GB (sm_120) + NVIDIA GeForce RTX 3080 10 GB (sm_86), mixed arch
- CPU: AMD Ryzen 5 4500 (AVX2, no AVX-512); RAM 47.9 GB + a 56 GB page file (see the commit-limit note)
- OS: Windows; CUDA 13.5; the engine as the installed q4_lite shape component (0.11.10)
- Serve: `--layer-split auto (K=18)`, KV q4_0 streamed with `--kv-resident 32768`,
  `--native-dense-gguf` and the n-gram `--ple-gguf` shard passed explicitly
- Model: Qwen4-35B-A3B-Uncensored-v2-AD-Q4_K_M-trunk40.gguf (21.96 GB)

## The Windows commit limit is a real deployment gotcha

The first five start attempts died while loading: the Windows commit limit
(RAM + page file = 71.9 GiB as configured) was exhausted by the model load plus
the prefill ring, with the engine reporting `0.6 GiB of it is left` while planning
2.0 GiB of headroom. Expanding the page file (H: 8 -> 40-48 GB, commit limit to
~104 GiB) fixed every start on the first try. Long-context starts on Windows need
the commit headroom checked before the VRAM math.

## Standard suite at 131,072 tokens (`standard-131k/`)

The draft protocol `strata-qwen38-thinking-v1-draft.1`, 22 samples, real model
(the 2026-12-08 mock run it replaces is withdrawn). Status: nonconforming, for
two honest reasons stated in the report:

- `unexpected reuse of the user payload in performance-prompt-4k-r1 / -16k-r1`:
  the serve's prompt cache reuses the repeated suite payloads, which the protocol
  counts as not-reuse. Fresh-prompt prefill numbers live in the needle table below.
- sanity checks 7 of 12: the instruction checks expect one strict JSON value and
  the thinking model answers with a reasoning envelope; retrieval 2 of 4;
  tool calls 4 of 4.

Headline numbers from the suite (the full per-request data is in
`standard-131k/results.json` and `standard-131k/outputs.jsonl`):

- 4K prompt: prefill 997.5 tok/s, decode 72.4 tok/s, first token 4.10 s
- 16K prompt: prefill 1,933.6 tok/s, decode 78.4 tok/s, first token 8.50 s
- short chat: decode 61.6-62.9 tok/s, first token 0.33 s

## Needle in a haystack: 5/5 at 131K and 5/5 at 262K (`needle-*.json`)

Five rotating needles (five codes, five positions at 25/40/50/60/75%) inside a
record-line haystack sized to ~92% of the context:

- 131K: 5 of 5 retrieved; prefill 2,383-2,735 tok/s (fresh prompts, no cache reuse);
  first token 28-44 s for a ~120K-token prompt
- 262K: 5 of 5 retrieved; prefill 2,678-2,739 tok/s sustained (the needle at
  position 150% of the 131K range still retrieved); first token 82-112 s

## 131K vs 262K (`results-ctx*.json`)

Five rounds each, a fixed ~2K-token prompt, 512 generated tokens, the server's own
timings:

- 131K: decode 70.7-75.1 tok/s (warm), first token 59 ms
- 262K: decode 16.8-31.9 tok/s (warm) - 2.8x slower, consistent with the doubled
  streamed-KV footprint; first token 101-125 ms; cold start 14.3 s
- 262K is a first on this hardware: the model serves at 262,144 tokens within
  25.9 GiB of mixed-arch VRAM with the KV streamed

## What was not tested, and the honest limits

- The maintainer's official 0.2.29 engine binary was not benchmarked side by side;
  this report's numbers are from this fork's 0.1.77 build of the same intake.
- The light-cone/sidecar research stack is not wired into the serving path
  (zero callers), so no photon-effect claim is made; its soundness proofs
  (Lean v16/v26) and its micro-benchmark verdicts are tracked in the fork.
- STRATA_KV_ROT (the FWHT256 K/V rotation, off by default) was not benchmarked.
- The suite's sampling is temperature 1.0 top_p 0.95 per the model card; the
  decode variance across five rounds is small (sd 0.4-0.9 tok/s at 131K).
