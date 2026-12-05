# Qwen4-35B-A3B hybrid NVFP4 expert packs

This is an experimental conversion route for the `q4_lite` engine from #7774. It combines:

- dense weights and the IQ4_NL PLE table from Unsloth's `UD-Q4_K_M` GGUF;
- NVFP4 routed experts from `RadixArk/Qwen4-35B-A3B-NVFP4`.

Only the routed experts change. The dense trunk and PLE table are shared with the Q4_K_M comparison pack, which makes this useful as a controlled A/B configuration. The result is a new mixed quantization, not byte-for-byte the published RadixArk model; its quality needs to be measured independently.

This is complementary to #7798, which brings up full Qwen4 ModelOpt conversion. MTP packing is covered by #7786 and the shape-aware profile generator by #7831; neither is duplicated here.

## What the adapter writes

`terminal/tools/qwen4_nvfp4_pack.py` reads the ModelOpt safetensors checkpoint directly, without creating another full GGUF. Each Qwen4 expert blob is:

```text
gate | up | down | {s_gate, s_up, s_down, 0}
```

A blob is 1,769,488 bytes including the scale tail. The 40 × 256 expert arena is 16.88 GiB. RadixArk uses plain ModelOpt FP8 scale matrices, not NVIDIA's CSF encoding.

The adapter validates the expected tensor shapes, requires complete weight scales, rejects invalid FP8 scales and checks that the dense GGUF is expert-free. Its `verify` command compares sampled gate, up and down projections against an independent ModelOpt decode, including the scale tails.

## CPU-only pack and verification

Download these first:

- `RadixArk/Qwen4-35B-A3B-NVFP4`
- `unsloth/Qwen4-35B-A3B-GGUF`, the `UD-Q4_K_M` directory

Then run:

```powershell
python terminal/tools/qwen4_split_gguf.py `
  --gguf <UD-Q4_K_M-00001-of-00002.gguf> `
  --out <work/qwen4-trunk40.gguf>

python terminal/tools/nvfp4_local_pack.py slim `
  --gguf <work/qwen4-trunk40.gguf> `
  --out <work/qwen4-dense.gguf>

python terminal/tools/qwen4_nvfp4_pack.py pack `
  --model <RadixArk checkpoint directory> `
  --dense-gguf <work/qwen4-dense.gguf> `
  --out <pack-qwen4-nvfp4>

python terminal/tools/qwen4_nvfp4_pack.py verify `
  --model <RadixArk checkpoint directory> `
  --pack <pack-qwen4-nvfp4> `
  --samples 12
```

For the matched Q4_K_M arm, run `iq_pack.py` on the unslimmed trunk:

```powershell
python terminal/tools/iq_pack.py `
  --gguf <work/qwen4-trunk40.gguf> `
  --out <pack-qwen4-q4km> `
  --compat-bf16
```

Use a 40 × 256 expert profile at runtime. #7831 adds shape-aware profile generation.

## RTX 5080 measurements

Measured 2026-12-04 on one RTX 5080 16 GB with 64 GB RAM, a `q4_lite` build at #7774 base `a785bd9`, CUDA 12.8 and identical lookup drafting. These are one-request bring-up results, not repeated benchmarks.

### Short smoke

Both returned the requested marker exactly and ended with `finish_reason="stop"`.

| Arm | Engine decode | GPU expert cache |
|---|---:|---:|
| Q4_K_M | 103.2 tok/s | 5032 slots, 9.22 GiB |
| NVFP4 hybrid | 144.5 tok/s | 5600 slots, 9.23 GiB |

### 1M cache allocation, 32K prompt and 2K output

Both allocated 1,048,576 context cells, read the same fresh 32,802-token prompt with no cache reuse, and produced 2,048 tokens with `finish_reason="length"`.

| Arm | Prompt speed | TTFT | Decode | Wall time |
|---|---:|---:|---:|---:|
| Q4_K_M | 1,424.7 tok/s | 23.31 s | 68.6 tok/s | 52.89 s |
| NVFP4 hybrid | 2,860.1 tok/s | 11.56 s | 124.1 tok/s | 28.02 s |

This pair gives 2.01× prompt throughput and 1.81× decode throughput. The measured PCIe link was 57.9 GB/s. It is one matched pair, not evidence of a stable performance ratio across workloads.

## Limits and remaining validation

- No full quality evaluation of the hybrid has been run.
- No content beyond the 32K prompt was exercised. This is a 1M cache-allocation test, not an actual 1M-token prompt.
- No independent 2 × 1M or 4 × 1M test has been run.
- The tested #7774 base emitted a stale 262K trained-context warning for this native-1M model; check that metadata before actual 1M-content validation.
- Windows commit headroom needs to be checked before multi-slot long-context runs.
- MTP is intentionally outside this conversion PR.

## Related references

- [Strata PR #7774](https://github.com/Niko1221/Strata/pull/7774)
- [RadixArk Qwen4 NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
- [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [SGLang Qwen4 cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
- [SGLang Paged Experts](https://docs.sglang.io/docs/advanced_features/paged_experts)
