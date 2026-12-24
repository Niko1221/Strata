# Release notes — v0.14.0

GLM-5.4 (`glm-loop`) joins the native engine set, with the speculative and memory layers
that the model family ships with, and a set of real fixes found by running the 744 B build
on 2-GPU Windows hardware.

## GLM-5.4 (`glm-loop`) — native CUDA 13.5

- Absorbed MLA with a K-only cache (latent 512 + rope 64 per row, fp16), q via
  `q_a` → RMSNorm → `q_b`, per-head absorbed `k_b`, value via `v_b` on the softmax-weighted
  latent sum (the algebra that keeps V out of the KV cache).
- DSA lightning indexer: 32 heads × 128, per-token LayerNorm+rope key rows, per-head
  weighted scores, top-k 2048 (all positions when fewer), `shared` layers reusing the
  previous full layer's selection; loop-region second passes reuse their first-pass
  selection and attend selection ∪ 128-token window in one softmax.
- Loop region (blocks 26..53, `loop.count=2`): per-cycle scalar gates
  `beta = sigmoid(gate · rms_norm(x, FLT_EPSILON) + b)` with weightless normalization,
  applied as `x = cycle_input + (x − cycle_input)·beta` at the cycle ends.
- MoE: sigmoid router (`noaux_tc`), top-8, weights normalized ×2.5, 256 experts
  (SiLU MLPs, 2048 wide) + shared expert, `exp_probs_b` router bias.
- Quants on the decode path: IQ1_M, IQ2_XXS, Q8_0, Q6_K, Q5_K, TQ1_0 (gates), F32/F16/BF16.
- Multi-GPU layer split by free VRAM; peers carry the residual stream; 4-D GGUF shapes
  (trailing 1s) handled.
- Verified: tiny-model fixture == NumPy reference token-for-token (with and without the
  n-gram sidecar, guards ON); the 185 GB IQ1_M set parses and runs on 2 GPUs.

## DFlash2 drafting (GLM-5.4)

- `tools/dflash2_pack_glm54.py` packs `Inferact/GLM-5.4-DFlash2` (2B BF16, speculators
  format) into the DF2P runtime container (81 tensors, Q8_0 matrices + BF16 selector
  codebooks, validated index).
- Engine side: DF2P loader (`universal_dflash2.hpp`), `--draft-info` validation, and
  `--drafting dflash2 --draft-model <pack>` wired through the runner. The block-verify
  loop rides the batched-prefill work queued in docs/glm54-engine.md.

## n-gram (PLE / Engram) layer

- `--ngram-table FILE` (or auto-detected sibling `*engram*.gguf`): any GGUF with
  `per_layer_token_embd.weight`. Published hash semantics (XOR mixing, `% vocab_size`,
  per-head offsets, EOS forward cut, `TOKEN_NULL`), parity-tested with a generated table.
- `--draft-info`-style validation, head-count inference from the file's own arrays, and a
  clear width-mismatch refusal when the table does not fit the model's residual width.

## Research guards (default ON)

- Hakua mHC residual soft-clamp + non-finite sanitizer after every block
  (`STRATA_HP_RESIDUAL=0` disables) and the Light-Cone v2.3 DSA score guard
  (`STRATA_HP_LIGHTCONE=0`) — bit-identical for |x| ≤ 32768; fixture parity held.

## App

- Camera capture in the chat composer (WebRTC → JPEG → the photo/vision path), flip-camera
  and permission states included; joins `attachChatPhoto` → `/api/chat/upload` → vision.
- Fix: `parser_for_template` referenced an undefined variable and blocked every `serve`
  start.
- Fix: cp932 mojibake in `commands.ts`/`ComposerControls.tsx`/`ui.tsx` restored the ⌘
  shortcuts and typographic punctuation.

## Tokenizer

- `glm4` pre-tokenizer added (the llama3 rule + `ignore_merges`, transcribed from the
  oracle's `CHATGLM4` arm), round-trip verified on the real 154,880-token vocabulary;
  shipped through the serve tokenizer hook (GGUF → vocab.json/merges/chat_template).

## Notes

- The published `SHA256SUMS` of `AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF` does not match
  the currently served files (verified byte-identical to the Hub head+tail); treat the
  served bytes as canonical until upstream refreshes the sums.
- Engine measurement details and the remaining optimization table:
  [docs/glm54-engine.md](../docs/glm54-engine.md).
