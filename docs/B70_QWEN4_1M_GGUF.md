# Qwen4 35B A3B on an Intel Arc Pro B70 at 1M context

This is the working setup on VooDoo's B70 as of 2026-12-05. It covers the failed
`.strata` path, the GGUF path that replaced it, the exact build inputs, the
benchmarks, the client wiring, and the limits.

## Hardware and software

- Intel Arc Pro B70 32 GB, BMG G31, xe driver, PCI 8086:e223
- 62 GB system RAM
- Omarchy Linux, kernel 7.2.15-4-omarchy
- Strata 0.2.27, control 0.1.74.2
- q4_lite engine 0.1.74 Linux x86_64 SYCL
- Model: Unsloth Qwen4-35B-A3B UD-Q4_K_XL, PLE shard 2, MTP Q8_0
- Server: Strata `terminal/serve/server.py` on 127.0.0.1:8003

## Why the `.strata` tiers did not run

The Compact, Balanced and Ultra files are consumed by `strata-q4-lite`, not by
the GGUF engine `strata`.

The Linux SYCL q4_lite tarball contains only `strata`. It does not contain
`strata-q4-lite`. The launcher therefore reports:

```text
Qwen4-35B-A3B needs a newer engine than the one installed.
```

The version is not the problem. The executable is absent.

Source inspection:

- `engine/src/q4lite/q4_main.cpp` identifies `strata-q4-lite` as the `.strata` engine.
- `engine/src/q4lite/CMakeLists.txt` enables CUDA or HIP only.
- `tools/packaging/build_sycl_linux.sh` builds `strata`, not `strata-q4-lite`.
- `tools/packaging/build_cuda_linux.sh` and `build_hip_linux.sh` build both.
- `terminal/strata_control/qwen4_family.py` maps SYCL `.strata` launches to
  `strata-q4-lite`, a program the SYCL build does not produce.

Copying `strata` to `strata-q4-lite` passes the launcher file check, then fails
with `unknown argument: --model`. It is the wrong binary.

This is filed as https://github.com/Niko1221/Strata/issues/7968.

## The GGUF route

The same q4_lite package can read the Unsloth GGUF through its `strata` binary.
This is the path that works on the B70.

### 1. Trunk view

The Unsloth GGUF uses merged tensors. Strata needs the trunk view:

```sh
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf ~/Models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --out ~/.strata-q4-bench/trunk40-UD-Q4_K_XL.gguf
```

For IQ4_XS, use its shard 1 and write `trunk40-UD-IQ4_XS.gguf`.

### 2. Native pack

```sh
python3 terminal/tools/iq_pack.py \
  --gguf ~/.strata-q4-bench/trunk40-UD-Q4_K_XL.gguf \
  --out ~/.strata-q4-bench/pack-UD-Q4_K_XL \
  --compat-bf16
```

### 3. MTP runtime

```sh
python3 terminal/tools/qwen4_mtp_rt.py \
  --gguf ~/Models/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out ~/.strata-q4-bench/mtp-rt \
  --experts q4_0

cp terminal/data/draft_vocab_en.bin ~/.strata-q4-bench/mtp-rt/draft_vocab.bin
```

### 4. Expert profile

```sh
python3 - <<'PY'
import sys
sys.path.insert(0, "/home/voodoomedic/src/Strata-q4/terminal")
from strata_control.qwen4_family import write_uniform_profile
write_uniform_profile("/home/voodoomedic/.strata-q4-bench/expert-profile-40x256.bin", 40, 256)
PY
```

### 5. Tokenizer

The prepared pack needs a tokenizer. Strata's tokenizer tool writes one:

```sh
python3 terminal/tools/strata_tokenizer.py \
  --gguf ~/Models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --out ~/.strata-q4-bench/tokenizer
```

The tool can nest one extra `tokenizer/` level. Flatten it if needed.

### 6. Launch flags

The engine reads a line protocol. `terminal/serve/server.py` is the HTTP wrapper.
The launch configuration is:

```text
--pack ~/.strata-q4-bench/pack-UD-Q4_K_XL
--native ~/.strata-q4-bench/trunk40-UD-Q4_K_XL.gguf
--native-dense-gguf ~/.strata-q4-bench/trunk40-UD-Q4_K_XL.gguf
--ple-gguf ~/Models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
--expert-profile ~/.strata-q4-bench/expert-profile-40x256.bin
--expert-cache auto
--prefill 4096
--vram-reserve-mib 512
--stream-experts
--kv q4_0
--kv-resident 20480
--max-context 1048576
--mtp ~/.strata-q4-bench/mtp-rt
--spec 4
--spec-min-p 0.5
--serve
```

The pack is a native IQ pack. It needs `--spec` at least 2 even when no MTP
layer is loaded. Without `--spec`, the engine exits before starting.

## 262K results

Q4_K_XL, fp16 KV, MTP spec 4:

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 987 | 1,958 | 211 |
| 15,980 | 2,992 | 216 |
| 65,518 | 2,979 | 221 |
| 131,036 | 2,807 | 216 |
| 245,716 | 2,380 | 192 |

No-MTP control at 131K:

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 987 | 1,944 | 188 |
| 15,980 | 3,002 | 204 |

MTP adds about 5 to 12 percent decode on this workload. It is not the 35 to 45
percent in the other report.

## 1M results

Q4_K_XL, q4_0 KV, 20K resident window, MTP spec 4:

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 987 | 1,101 | 199 |
| 245,716 | 1,992 | 130 |
| 998,985 | 1,294 | 100 |

The 998,985-token request reused 245,752 tokens and read 753,233 new tokens in
582 seconds. It generated 32 tokens.

The 32K resident configuration measured 1,325 prefill and 202 decode at 987
tokens. The 20K window is the better memory setting for deep prompts.

Without KV streaming, 1M Q4_K_XL dropped to **28 decode tok/s**. The expert cache
held 9,360 of 10,240 slots and hit 93.7 percent, with the rest served over PCIe.
That is the wrong configuration.

IQ4_XS at 1M with 20K resident measured 775 prefill and 162 decode at 987
tokens. It fits more easily but is slower and lower quality than Q4_K_XL.

## Needle tests

Harness: `~/.strata-q4-bench/needle.py`, through `/v1/chat/completions`, 256
output tokens, `reasoning_effort: none`.

- 1K, 4K, 16K, 64K, 131K, 262K: three depths each, **18/18 exact**
- 524K: depth 0.1, **exact**
- 988K: depth 0.5, **exact**
- Total: **20/20, zero misses**

Selected pass timings:

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 987 | 1,640 | 98 |
| 4,010 | 2,095 | 108 |
| 15,854 | 2,242 | 107 |
| 64,828 | 2,226 | 98 |
| 129,688 | 2,138 | 99 |
| 259,408 | 1,964 | 91 |
| 518,754 | 1,726 | 79 |
| 988,472 | 1,410 | 64 |

The 988,472-token probe returned its passphrase exactly.

Earlier 1K and 4K misses were a harness fault: a 32-token output cap and thinking
tokens. The fixed harness uses 256 tokens and disables thinking.

## Service and clients

The server is a user service:

```sh
systemctl --user status qwen4.service
curl http://127.0.0.1:8003/health
```

`/health` reports:

```json
{"status":"ok","max_context":1048576,"model":"qwen4-35b-a3b","loaded":true,"service":"strata"}
```

The old llama.cpp unit is kept as `qwen4-llamacpp.service`, inactive.

All clients answered with an exact marker through the 1M endpoint:

- Hermes: `HERMES_1M_OK`
- OMP: `OMP_1M_OK`
- Pi: `PI_1M_OK`
- OpenCode: `OPENCODE_1M_OK`
- Claude Code: `CLAUDE_1M_OK`
- Codex: `CODEX_1M_OK`

OMH is plugin-ready and inherits the Hermes provider configuration.

Client settings:

- Hermes: provider and model context_length 1048576; compression threshold 0.85
- OMP: both contextWindow values 1048576; default `qwen4/qwen4-35b-a3b:high`
- Pi: qwen4 contextWindow 1048576; default `qwen4/qwen4-35b-a3b`
- OpenCode: provider `qwen4-1m`, default `qwen4-1m/qwen4-35b-a3b`
- Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8003`, model and small-fast
  model `qwen4-35b-a3b`, local auth token
- Codex: provider `qwen4`, base URL 8003, `wire_api=responses`,
  `QWEN4_API_KEY=local`

## Memory while loaded

Idle with the 1M service up:

- VRAM: 31.89 GiB total, 27.59 GiB used, **4.30 GiB free**
- RAM: 62.63 GiB total, 25.22 GiB used, **37.39 GiB available**
- Swap: 117.6 GiB free

A 988K request consumes more pinned host memory while it runs.

## Operating limits

- The `.strata` Compact, Balanced and Ultra tiers remain blocked by the missing
  SYCL `strata-q4-lite` host.
- 262K is the consistency point: 2,380 to 2,992 prefill, 192 to 221 decode.
- 1M is usable but slower: 1,294 prefill and 100 decode at 999K depth.
- Q4_K_XL is the best tested quant at 1M. IQ4_XS is smaller but slower.
- The B70 cannot hold a second large model while this service is up. ComfyUI must
  be stopped or unloaded first.

## Reproduce

```sh
cd ~/.strata-q4-bench
unset PYTHONPATH PYTHONHOME
PY=~/.local/share/strata/components/control/0.1.74.2/python/bin/python3.12

$PY sweep.py --ctx 262144 --kv fp16 \
  --sizes 1000,16000,131072,245760 --n 128

$PY sweep.py --ctx 1048576 --kv q4_0 --kv-resident 20480 \
  --sizes 1000,245760,999000 --n 32

$PY needle.py --sizes 1000,4000,16000,65536,131072,262144,524288 \
  --depths 0.1,0.5,0.9
$PY needle.py --sizes 999000 --depths 0.5 --out needle-999k.jsonl
```

Raw rows and engine logs are in `~/.strata-q4-bench/`.
