# Sparse MTP Draft Vocabulary in `strata-q4-lite` (`--draft-vocab`, opt-in)

This guide explains how to restrict the `strata-q4-lite` MTP drafter's `lm_head` projection to an arbitrary subset of token IDs via `--draft-vocab`, and documents the `--mtp-vocab` file-form `S8_K` fix. It is intended for developers and advanced users tuning speculative decoding on non-English or domain-specific workloads.

## Quick start

Use one of the shipped presets under `terminal/data/draft_vocab*.bin` (or build a custom list of unique little-endian `uint32_t` token IDs `< V` with `terminal/tools/draft_vocab.py`) and pass it to `strata-q4-lite` with an execution mode flag such as `--serve` (or `--ids ... --gen 128` for offline greedy generation):

```sh
strata-q4-lite \
  --model Qwen4-35B-A3B-Compact.strata \
  --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf \
  --mtp Qwen4-35B-A3B-MTP.strata \
  --draft-vocab terminal/data/draft_vocab.bin \
  --spec 2 --max-ctx 131072 --vram-reserve 1800 \
  --serve
```

Without `--draft-vocab` or an explicit `--mtp-vocab`, default MTP behavior is unchanged from `0.1.77`: packed `S8_K` runs use the 65,536-row prefix, while unpacked file-form `S8_K` runs (when experts spill to host RAM with `experts_host > 0`, tight VRAM skips packing, or `STRATA_Q4_NO_PACK` / `STRATA_Q4_NO_PACKED=1` is set) stay on the full 248K vocabulary so multilingual/CJK acceptance does not regress. Passing `--mtp-vocab N` explicitly (`0` = full vocabulary) now activates the zero-repack file-form `S8_K` prefix instead of falling back to 248K.

## Options and file format

| Option | Default | Effect |
| --- | --- | --- |
| `--draft-vocab PATH` (`--mtp-draft-vocab PATH`) | off | Loads a raw little-endian `uint32_t` array of unique token IDs (`id < V`) and projects only those rows of the `S8_K` target `lm_head` during MTP drafting. Cannot be combined with `--mtp-screen`. |
| `--mtp-vocab N` | `65536` | Projects the first `N` rows of `lm_head` (`0` = full vocabulary). Applies by default on packed `S8_K`; when passed explicitly, also applies on zero-repack file-form `S8_K` whenever packed copies are absent (`experts_host > 0`, tight VRAM, or `STRATA_Q4_NO_PACK` / `STRATA_Q4_NO_PACKED=1`). |

- **Binary format:** contiguous `uint32_t` little-endian token IDs (compatible with the shipped `terminal/data/draft_vocab*.bin` files and `terminal/tools/draft_vocab.py`). File size must be a positive multiple of 4 bytes and at most `4 * V` bytes; all IDs are validated to be unique and `< V` before H2D upload.
- **Zero-repack VRAM footprint:** indexed kernels (`gemv_s8_split_indexed` for packed `S8_K`, `gemv_s8f_indexed` for file-form `S8_K`) read directly from the target model's existing `lm_head` weights, using only `4 * n_ids` bytes of device index memory (`~0.17 MiB` for 44,259 tokens) instead of gathering and repacking a `~92 MiB` draft head copy.
- **Exactness:** the target model always verifies every drafted token against its full vocabulary, so greedy speculative decoding remains bit-identical (`IDENTICAL` token stream) to plain decode.

## Measurements

> **Measured on:** NVIDIA RTX 5060 Ti 16 GiB (`sm_120a`), Linux x86_64, CUDA 13.5, `Qwen4-35B-A3B-Compact.strata` + `Qwen4-35B-A3B-MTP.strata`, Strata `0.2.28`, `--spec 2 --temp 0 --seed 42 --gen 256 --vram-reserve 1800 --max-tokens 256`.

| Workload | Baseline (`--mtp-vocab 65536` / `248K`) | With `--draft-vocab` (44,259 IDs) | Result |
| --- | --- | --- | --- |
| English code prompt (`K=2`) | `119.90 tok/s` (`65K`) | `125.04 tok/s` (`+4.3%`) | `1 / 1 IDENTICAL` |
| PT-BR + Rust prompt (`K=2`) | `103.23 tok/s` (`65K`) / `96.0 tok/s` (`248K`) | `107.53 tok/s` (`+4.2%` vs `65K`, `+12.0%` vs `248K`) | `1 / 1 IDENTICAL` |
| Pure PT-BR output (high `>= 65,536` token share) | `65K` / `248K` (relative only; raw `tok/s` not logged) | `+11.1%` vs `65K` / `+14.3%..+20.8%` vs `248K` | `1 / 1 IDENTICAL` |

## Limits

- Choosing an overly narrow draft list can reduce draft acceptance on out-of-domain prompts (for example, omitting low-frequency English reasoning tokens reduces English chain-of-thought step-1 acceptance); `--draft-vocab` is therefore strictly opt-in.
- On GPUs with `< 20 GiB` VRAM, `--embed-host` defaults to host RAM (`embed_on_host`), so the MTP drafter caches only the first `65,536` embedding rows on GPU and clamps drafter input token IDs `>= 65,536` to token `0` unless `--embed-host off` is passed (greedy output stays bit-identical via target verification, though high-ID draft acceptance can drop when embeddings stay on host).
- Requires an `S8_K` target `lm_head` with `cols % 256 == 0`. When packed `S8_K` copies are absent, the file-form `S8_K` path requires `STRATA_Q4_D_S8F` to remain enabled (setting `STRATA_Q4_D_S8F=0` disables it).
