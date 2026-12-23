# Hakua model-file tools

Streaming GGUF splitters separate large multi-shard downloads so dense trunk, routed experts, Engram/n-gram tables, MTP heads, and drafters can live on different drives or tiers. Each splitter resumes from `*.gguf.tmp` manifests and supports `--delete-consumed` once every tensor in a source shard has been written.

| Tool | Family | Output roles |
| --- | --- | --- |
| `tools/evolution/qwen4_split_fast.py` | Qwen4-35B-A3B fused GGUF | `trunk40` (+ PLE table dropped; see `docs/QWEN4_35B.md`) |
| `terminal/tools/qwen4_split_gguf.py` | Qwen4 (official recipe) | trunk / MTP / n-gram table |
| `tools/hakua/dsv41_split_gguf.py` | DeepSeek-V4.1-Flash-1214 | `trunk`, `engram`, `mtp` → `dsv41-{role}.gguf` |

**After a DSV41 split**, point Strata at the folder (`strata launch --gguf-dir <dir> --family deepseek41 --model IQ2_XXS-1214 --yes`). Setup calls `pack_gguf.py` with `--engram` (main or small shard), `--engram-meta` (shard 1 or trunk), optional `--engram-extra` for the companion engram GGUF, and `--split-count` for trunk+meta+external Engram (Strata **v0.13.6b+**).
| **`tools/hakua/nemochonk_splitter.py`** | **NemoChonk-Nano-95B-A7B (GGUF)** | **`dense`, `experts`, `shared`, `mtp`, `dflash2`** → `nemochonk-{role}.gguf` |

NemoChonkSplitter (`nemochonk_splitter.py` / `nemochonk_split_gguf.py`) classifies tensors using the engine layout in `engine/include/strata/core/family_layout.hpp`. Pass `--inspect-only` to print counts and sizes without writing files; add `--json` for one machine-readable summary line on stdout.

```powershell
python tools/hakua/nemochonk_splitter.py --input-dir D:\models\nemochonk-ud-q4_k_xl --out-dir D:\models\nemochonk-split --json
```

Related: `tools/hakua/muse_moe4_split.py` (Muse dense → MoE-4).

## Cross-model n-gram conversion (formal)

| Class | Rule |
| --- | --- |
| Same family | One unchanged PLE/Engram file for all quant or Abliterated derivatives of that base. |
| Different families | Do not attach another family’s table; hashes and hidden sizes will not match. |
| Muse → DSV4.1 DSE1 | Build `Q4D4` map (`tools/evolution/build_muse_to_ds4_q4d4.py`); optional mHC-Q8 corrector (`tools/evolution/muse_train_dsv41_mhc_q8.py`); runtime in `tools/ds4_to_qwen4_engram/d4q4_qwen4_ngram.h`. |

Full tables and env vars: [README.md](../../README.md) and [README.ja.md](../../README.ja.md) sections *Cross-model n-gram conversion* / *異種 n-gram 変換*.

Tests: `python -m pytest tools/tests/test_nemochonk_split_gguf.py`