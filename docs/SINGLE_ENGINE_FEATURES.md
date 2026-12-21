# One Muse Glimmer engine: what is in the branch, in order

This is the feature ledger for the consolidated Muse Glimmer work (PR #10562). It lists the PR stack
in the order it landed, every capability that is in the branch, the community work combined into it,
and what is still open. Numbers are measured on the reference pack unless stated otherwise:
Muse-Glimmer-1.5-30B-Uncensored IQ4_XS, one RTX 4080 SUPER (16 GiB), Q8 KV.

## The stack, in order

| # | branch area | what it delivered | state |
|---|---|---|---|
| 1 | engine (`feat/muse-glimmer-engine-pr`) | the native CUDA/HIP engine: loader + type gate, 52-layer forward, batched prefill, single-token decode, reference checker, parity scripts | merged in #10562 |
| 2 | serve (`feat/muse-glimmer-serve-pr`) | Muse chat channels, ATEM tool dialect parser, forced tool_choice, thinking switch, SSE, ten parser defects from the audit | merged in #10562 |
| 3 | performance (`feat/muse-glimmer-q8-perf-pr`) | Q8 attention, activation reuse, fused projections, TC prefill wiring, split-KV decode, the two full benchmark matrices | merged in #10562 |
| 4 | combined engine (`feat/muse-glimmer-combined`) | cobra91's engine subtree as the opt-in `strata-glimmer` target with two reviewed fixes (SWA ring clamp, BF16 selector conversion - both answering @dlaszlo's SWA wraparound and Q4_0 selector-codebook reproductions on #10460, reported before our fix commits) | merged in #10562 |
| 5 | single binary | `strata` dispatches `muse-glimmer` in-process and links the glimmer subtree behind `--glimmer` (default stays muse-glimmer); `strata-glimmer` is a thin main over the same library, `strata-muse` the standalone entry point, `strata-muse-ref` the exactness checker | in #10562 |

The three original PRs (#10413 engine, #10414 serving, #10415 performance) are superseded and closed
with a pointer to #10562.

## Capabilities

Engine:
- Dense 52-layer forward with the pack's windowed/full attention pattern (windowed layers RoPE,
  full layers NoPE), QK-norm and logit scale/softcap.
- KV formats `fp32`, `fp16`, `q8`, `q4`; elastic VMM growth; safe prefix reuse that rebuilds when the
  sliding window was evicted.
- `--tier-hot N` host-resident FFNs with pinned staging; IQ4_XS/Q6_K packed projection paths and an
  optional load-time IQ4_XS row repack.
- Split-KV GQA-16 decode attention (ported into this engine): token-identical, decode
  21.20 -> 28.46 t/s at 8k and 14.51 -> 26.88 at 32k.
- Tensor-core prefill through the shared `dense_i8_tc` kernel: 32,768-token prompt 253.5 -> 194.3 s
  (-22%), identical output.
- DFlash-2 speculative decoding: selector lattice, 16-row verify, span rewind, `--draft-tokens`
  1..15 or `auto` (sweeps 2..7 and keeps the best); Q2_K/Q3_K layers and codebooks are accepted and
  their block readers are bit-exact against the shared dequantizer.
- KV snapshot/resume prototype with model fingerprint (MUSE_KV_SNAPSHOT/MUSE_KV_RESUME).
- Vision input: the mmproj encoder from the combined subtree compiles into the engine; `--mmproj
  --image` on the CLI and `img=<path>` on the serve protocol feed projected image rows into the
  batched forward, with the model's boundary tokens 200080 / 200081 around them (`MUSE_IMAGE_START` /
  `MUSE_IMAGE_END` override). Without the pair an OCR prompt answers "I can't see images"; with it the
  same prompts read the picture back (@dlaszlo, #10562). HTTP `image_url` parts are wired server-side
  to that protocol key.
- GPU projector: a CUDA build uploads the projector's attention/FFN matrices as BF16 and runs the
  products on the card. cuBLAS and cuBLASLt returned `CUBLAS_STATUS_NOT_SUPPORTED` inside the serving
  process while standalone probes passed, so the path is the encoder's own tiled BF16 GEMM in
  `glimmer_vision.cpp`. Parity against the CPU reference passed token-identical (`MUSE_VISION_CPU=0` vs `=1`): the GPU rows match the reference rows and the greedy stream is identical; end-to-end ~6 min vs the CPU reference's ~18 min.
- Single binary: `strata` links the glimmer subtree as `strata_glimmer` and dispatches it with
  `--glimmer`; the muse-glimmer engine remains the default and `strata-glimmer` is a thin main over
  the same objects. On the IQ2_XS pack `--glimmer` and the default dispatch produced the same eight
  greedy tokens.

Serve and tools:
- Muse chat channels (` to=user` / ` to=assistant`, reasoning channel), ATEM tools incl. forced
  `tool_choice`, quoted recipients, headerless calls, close-tag-inside-value, nested openers,
  alias-aware declared parameter types.
- OpenAI-compatible `/v1/chat/completions`, Anthropic `/v1/messages`, SSE, logprobs refusal, cancel.
- Tokenizer export, profile support (`strata-muse --serve`), env-driven options documented per flag.

Operations:
- `docs/MUSE_GLIMMER.md` engine notes, `docs/DEVGATE.md` gate suite, this ledger.
- 21-gate DevGate suite in `.guardrails/` with reasoned skips (OpenSpec, size split, version-truth,
  secret-scan/failure-registry NOT_RUN), runner `scripts/run-openspec-gates.sh`, fleet runner on ucs03.

## Community PRs combined

| PR | from | how it is in the branch | credit |
|---|---|---|---|
| #10460 | @cobra91 | engine subtree merged as opt-in `strata-glimmer`; Split-KV GQA-16 and the CPU vision encoder compiled into `strata-muse`; selector/DFlash-2 reference for our drafter | commit and PR body |
| #10497 | @javanoo6 | packed-INT4 weights ported as GGUF type Q4_M (id 44) with bit-exact reader + tests; the third engine itself stays out (single product) | commit `fc6dd829c` |
| #55 | @aiordanescu | HIP/RDNA2 enablement merged: MUSE_HOST_EMBED, MUSE_INTERLEAVE tiered FFN, wave32 Q4_K HIP kernels, MUSE_CPU_FFN, MUSE_HIP_GRAPH, MUSE_PREFILL_DUTY, QUIT deadlock fix, muse_sampling.hpp extraction | commit `279eeac91` |
| #57, #58 | @aiordanescu | reader-fallback and tool-image findings feeding the vision/error paths | port planned with the image marker |
| #59 | @aiordanescu | planted-word SWA idea adapted as an absolute oracle in tests | PR body |
| #60 | @aiordanescu | unified glimmer build + HIP path merged (CUDA-or-HIP CMake gating, glimmer_config/protocol splits, hip/ kernel stack, HIP GlimmerEngine, protocol/greedy tests); gfx1030 execution is the open follow-up | commit `64b9219f5` |
| #63 | @aiordanescu | declared-string type resolution ported (alias-aware), nested opener bug fixed here | commit `e08c031f1` |
| #70 | @zacharyblasczyk | CUDA unit suite; the assertions are ported as `engine/src/museglimmer/tests/muse_unit_tests.cu` | commit `8092975d7` |
| #84, #85, #86 | @zacharyblasczyk | TC Split-KV verify + fused S2/gate and Q4_K FFN, VRAM diet (tiled prefill, host-mapped selectors), continuous batching with per-slot sampling | commits `0e9cd0435`, `c124d06bb`, `4c86ec8ae` |
| #87, #88, #89 | @zacharyblasczyk | serve/dialect/vision/CMake fixes, IQ-table dedup against strata-quant-common.h, P0/P1 kernel+engine+vision+serve fixes | commits `fba36f116`, `7847fc1eb`, `a91f3c72e` |
| #90, online-softmax, sm_61 DP4A, #95 | @ibbobud | pinned-host bounce for dual-GPU DFlash-2 taps, FP32 tiled online-softmax prefill for quantized KV, opt-in sm_61 DP4A Q4_K kernels, unit-test brace fix | commits `286117aab`, `f99bbfeb6`, `eabd1bd9a`, `38714eb6f`, `0c42be9eb` |
| #96, #97 | @zacharyblasczyk | unified RDNA2 HIP backend hardening (kernel-stack consolidation), DP4A Q4_K sum/attention/staging hardening | commits `5f2480817`, `189729f43` |
| upstream main v0.2.37 | @Niko1221 | the release line (cross-OS build fixes, dual-AMD HIP ordering, sm_60 `__dp4a` guard, BF16 blk.40 MTP quantization) merged through `90b83feed` | commit `90b83feed` |
| #10460, #10562 | @dlaszlo | SWA wraparound and Q4_0 selector-codebook reproductions (the SWA ring clamp and BF16 selector conversion answer them) and the boundary-token OCR result behind the vision boundary pair | named in the fix commits and PR body |
| sm_120 reports | @sunboaooo-blip | sm_120 findings behind the loader type gate and `MUSE_KV` | PR body |
| #10054 (upstream) | @yidinghan | EXIF fast orientation selected for the serve vision port | planned |
| #9818 (upstream) | @MarrasFederico | CPU reader fallback selected for the serve vision port | planned |

Every merged piece keeps its commit message and this table names the author; review comments on
#10562 are welcome from all of the above.

## Measured, and how to reproduce

| measurement | result | recipe |
|---|---|---|
| decode, split-KV off -> on, 8k | 21.20 -> 28.46 t/s | `MUSE_KV_SPLIT=0\|1`, 32 tokens |
| decode, split-KV off -> on, 32k | 14.51 -> 26.88 t/s | same |
| TC prefill, 32,768 prompt | 253.5 -> 194.3 s (-23%) | `STRATA_PREFILL_DENSE_I8_TC=0|1` with `MUSE_IQ4_SPLIT=0` |
| DFlash correctness | plain == draft token stream | 2,050-token reproduction, 639-token tool prompt |
| drafter fit at 131k | Q8/Q4 do not fit; Q2 accepts 3/106 | `docs/MUSE_GLIMMER.md` drafter section |
| Q4_0 reader gate | 2,771,812,352/2,771,812,352 elements bit-exact vs dequant_row | `engine/src/museglimmer/tests/q4_0_block_reader_bitexact_test.cpp` over dflash-official-Q4_0.gguf |
| drafter A/B (32-tok probe) | AtomicChat Q4_0 6%, Unsloth Q4_K_M 8.8%, Q8_0 14% (both files, same checkpoint) | same target/prompt/flags, `MUSE_DFLASH_TRACE=1` |
| combined image + drafter | answer token-correct, wall 215.6 -> 143.1 s, accepted 0% -> 30% (118/396) | HTTP `img=` request, 10k budget, Q4_K_M drafter |
| drafter VRAM triangle | Q8_0 (2.78 GiB) OOMs the GPU projector mid-request; Q4_K_M keeps 5.2 GiB free | IQ2_XS target + mmproj + `--dflash`, `docs/MUSE_GLIMMER.md` drafter/VRAM-triangle note |
| long-context matrix | decode 10.2 t/s at 65k, prefill 112 t/s at 65k | PR #10562 matrix tables |

## Still open

- HTTP vision on the deployed :8090 service: the `img=` path is validated end-to-end on the test setup (combined image + drafter runs above); what remains is a confirmation run against the live service and its cold-encode latency.
- Commit the GPU-projector parity record (row diff + timings) under docs/bench-results/ so the pass is auditable from the tree.
- Image placement at an in-prompt image marker instead of the sequence head.
- EXIF fast-orientation and CPU-reader ports from #10054/#9818.
- Retire the second implementation: the glimmer subtree already links into `strata` behind `--glimmer`
  and the muse-glimmer engine stays the default; the remaining work is porting its kernels and
  dropping the duplicate once parity holds.
- A strata-native weight requantizer (`docs/MUSE_GLIMMER.md`, GGUF section): Q4_0 encoder and GGUF
  writer exist in-tree; a smaller target pack is what makes the GPU projector fit at 131k.
- Fleet runner on ucs03 must fetch the current head before its gate verdicts count.
