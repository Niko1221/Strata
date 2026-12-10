# MTP pack provenance — Qwen4-35B-A3B Q4_K_M sidecar → IQ4_NL runtime

Reproducible preparation (no BF16 download; uses the published GGUF sidecar already on disk).

## Source
- Sidecar: `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (Unsloth `Qwen4-35B-A3B-GGUF`, MTP folder).
  1288913120 B, GGUF v3, 32 tensors, 61 KV. `general.architecture=qwen4exp`,
  `qwen4exp.block_count=41`, `nextn_predict_layers=1`, `embedding_length=2048`,
  `expert_count=256`, `expert_feed_forward_length=512`. MTP tail = `blk.40.*`.
  sha256 `f77f351497d0f9143b8164a20170468715b77265370f75b5bc06e08c78e54330`.
- The local PR #7774 tool `mtp_qwen4_rt.py` REFUSES this file: it asserts Q8_0 routed experts
  (line 173) and copies dense tensor raw bytes labelled q8_0 — wrong for a Q4_K_M source.

## Tool
- PR #7786 head `0eed9de89`, `terminal/tools/qwen4_mtp_rt.py` (phosphorhouse). Handles non-Q8_0
  GGUF by dequantize→requantize, reads dims from metadata, splits merged `nextn.eh_proj` and
  `hc_*_down_inject`, writes RMSNorm F32 WITHOUT re-adding the Gemma +1.0 offset.
- Unit tests: `python -m unittest tools.test_qwen4_mtp_rt` → Ran 2 tests, OK (numpy 2.5.4).

## Build
```sh
python terminal/tools/qwen4_mtp_rt.py \
  --gguf mtp-Qwen4-35B-A3B-Q4_K_M.gguf \
  --out  mtp-rt-iq4nl \
  --experts iq4_nl
```
Output: `experts.bin` 452984832 B [native IQ4_NL/IQ4_NL], `dense.bin` 67713024 B (26 tensors).
- experts.bin sha256 `e0bc5eae8911221384ca61eee60efdea6b600b643f2b7a3deb492311b7da252e`
- dense.bin   sha256 `ee45848a2d398c890fee2af5aa9a66376e7257869b80f11222e9b827ffc744ea`
- experts.txt: `format native / gu_type 20 / d_type 20 / n_expert 256 / n_embd 2048 / n_ff 512 / blob_bytes 1769472`

A Q8_0 pack was also built (`--experts q8_0`): experts.bin 855638016 B [native Q8_0/Q8_0],
gu_type 8, blob_bytes 3342336, same dense.bin. Not benched in this report.

## Engine load (proof)
`strata mtp: draft layer loaded (native IQ4_NL/IQ4_NL), 657 MiB of VRAM (experts 432, dense 61),
files read in 0.27 s (1847 MiB/s)` — engine 0.1.73 built from PR #7774 `ac85058ca`, sm_120 CUDA 13.
Run flags: `--mtp mtp-rt-iq4nl --spec 4 --spec-min-p 0.5 --mtp-hnorm stream`.
`--mtp-hnorm stream` is required by #7786 to match qwen4exp per-stream hidden normalization.

## Note on the double-offset bug
A community comment (zhujiammy on #7786) reports that re-applying the Gemma +1.0 RMSNorm offset
(as the Flash-Next `mtp_rt.py` does) dropped acceptance 37.5 % → 29.7 %. `qwen4_mtp_rt.py` writes
the GGUF norms directly as F32 (offset already baked in by llama.cpp conversion), avoiding this.