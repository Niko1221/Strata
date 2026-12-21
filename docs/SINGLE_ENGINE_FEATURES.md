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
| 4 | combined engine (`feat/muse-glimmer-combined`) | cobra91's engine subtree as the opt-in `strata-glimmer` target with two reviewed fixes | merged in #10562 |
| 5 | single binary | `strata` dispatches `muse-glimmer` in-process; `strata-muse` is the same entry point standalone, `strata-muse-ref` the exactness checker | merged in #10562 |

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
- Vision input: the CPU/RAM mmproj encoder from the combined subtree compiles into the engine;
  `--mmproj --image` on the CLI and `img=<path>` on the serve protocol feed projected image rows into
  the batched forward. HTTP `image_url` parts are wired server-side to that protocol key.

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
| #10497 | @javanoo6 | reviewed, not merged (third engine, packed INT4 only) | PR body |
| #55 | @aiordanescu | HIP work reviewed; our engine keeps its CUDA/HIP entry point | PR body |
| #57, #58 | @aiordanescu | reader-fallback and tool-image findings feeding the vision/error paths | port planned with the image marker |
| #59 | @aiordanescu | planted-word SWA idea adapted as an absolute oracle in tests | PR body |
| #60 | @aiordanescu | unified-glimmer/HIP observations; pieces cherry-picked | PR body |
| #63 | @aiordanescu | declared-string type resolution ported (alias-aware), nested opener bug fixed here | commit `e08c031f1` |
| #10054, #9818 (upstream) | @Niko1221 | EXIF fast orientation and CPU reader fallback selected for the serve vision port | planned |

Every merged piece keeps its commit message and this table names the author; review comments on
#10562 are welcome from all of the above.

## Measured, and how to reproduce

| measurement | result | recipe |
|---|---|---|
| decode, split-KV off -> on, 8k | 21.20 -> 28.46 t/s | `MUSE_KV_SPLIT=0|1`, 32 tokens |
| decode, split-KV off -> on, 32k | 14.51 -> 26.88 t/s | same |
| prefill+decode, 32,768 prompt | 253.5 -> 194.3 s | `STRATA_PREFILL_DENSE_I8_TC=0|1` with `MUSE_IQ4_SPLIT=0` |
| DFlash correctness | plain == draft token stream | 2,050-token reproduction, 639-token tool prompt |
| drafter fit at 131k | Q8/Q4 do not fit; Q2 accepts 3/106 | `docs/MUSE_GLIMMER.md` drafter section |
| long-context matrix | decode 10.2 t/s at 65k, prefill 112 t/s at 65k | PR #10562 matrix tables |

## Still open

- HTTP vision end-to-end confirmation on :8090: server-side data-URL -> `img=` path is wired and the
  engine caches projected rows per image hash; the cold CPU encode is the remaining latency.
- Image placement at an in-prompt image marker instead of the sequence head.
- EXIF fast-orientation and CPU-reader ports from #10054/#9818.
- Single-binary namespace pass for the glimmer subtree (the one-binary blocker in
  `docs/SINGLE_ENGINE.md`).
- A strata-native weight requantizer (`docs/MUSE_GLIMMER.md`, GGUF section): Q4_0 encoder and GGUF
  writer exist in-tree; a smaller target pack is what makes the CUDA vision encoder fit.
- Fleet runner on ucs03 must fetch the current head before its gate verdicts count.
