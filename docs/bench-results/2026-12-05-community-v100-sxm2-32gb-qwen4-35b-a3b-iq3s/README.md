# Qwen4-35B-A3B on one Tesla V100-SXM2 32 GB, 4 slots, 48K context (Windows, UD-IQ3_S)

Measured on 2026-12-05. One card, Windows, four batch slots (`--batch-mtp`), int8 KV kept entirely in VRAM. The question was how far
a single 32 GB Volta card goes as a 4-client chat backend, so this report is about concurrency and not the single-stream suite.

## Hardware and software

- GPU: Tesla V100-SXM2-32GB (sm_70), driver 582.53, WDDM
- CPU: i5-14600K (14C/20T); RAM 32 GB; model files on NVMe
- OS: Windows 10 (19045)
- Engine: qwen4 bring-up from #7774 (head `ac85058ca`, 0.1.73), `q4_lite`, `-DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_NATIVE_EXPERTS=ON`, CUDA 12.6.85, MSVC 14.40
- Model: Unsloth `UD-IQ3_S` (trunk view from `qwen4_split_gguf.py`, packed with `iq_pack.py`), PLE shard via `--ple-gguf` / `--ple-io direct`, MTP sidecar converted with `mtp_qwen4_rt.py` (q8), `strata-vision` on the GPU (1,362 MiB)

## Settings (arm B, the one in use)

```
--pack <pack> --native <trunk40.gguf> --native-dense-gguf <trunk40.gguf> --ple-gguf <shard2.gguf> --ple-io direct
--mtp <mtp-rt-q8> --spec 4 --spec-min-p 0.5 --batch-mtp
--max-context 49152 --kv int8 --expert-profile <profile> --expert-cache auto --ssd-experts
--vram-reserve-mib 1536 --prefill auto:4096 --memory-limit-mib 29696 --pcie-frac 1 --no-prefill-borrow
--conversation-cache-slots 8 --conversation-cache-min-tokens 256     (server: "parallel": 4)
```

Environment: `STRATA_PLE_AUTO_RAM=0 STRATA_MTP_STAGE0=1 STRATA_PIPED_CONCURRENT=1 STRATA_PREFILL_CPU_SHARE=0` and the nine switches of
`parallel_stack_table()` (`STRATA_CKPT_POOL=1 STRATA_CKPT_POOL_READY=4 STRATA_SLOT_CKPT_MOVE=1 STRATA_SLOT_COPY_DIRECT=1
STRATA_SLOT_COPY_BATCHSYNC=1 STRATA_BATCH_GDN_GROUPS=1 STRATA_BATCH_ATTN_ROWS=1 STRATA_BATCH_SELF_COMMIT=1 STRATA_QSA_SLOTS=1`).

10,240 / 10,240 expert pairs are resident. int8 KV for 4 x 49,152 cells fits, so `--kv-resident` is not needed.

## Results

temperature 0, MTP on, 256 new tokens (36K row: 128). "20K" is a 20,566-token prompt, "36K" is 36,218 tokens. `warm` repeats the 20K prompt
(20,488 tokens served from the conversation cache). The 4-way column is four clients sending the warm 20K prompt with different
questions at the same time; reply time is the mean wall time of the four, decode is the mean per-client rate and aggregate is the sum.
VRAM is `nvidia-smi` used memory after the run.

| Arm | 20K cold prompt tok/s | 20K cold decode tok/s | 20K warm decode tok/s | 36K prompt tok/s | 4-way reply s | 4-way TTFT s | 4-way aggregate tok/s | VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: `--kv-resident 20480`, no parallel switches | 2072 | 117.5 | 114.0 | 1978 | 8.59 | 1.44 | 125.3 | 24463 |
| B: A without `--kv-resident`, nine parallel switches | 2057 | 114.3 | 111.5 | 1944 | 6.84 | 0.83 | 149.8 | 25938 |
| C: B + `STRATA_PF_WMMA=1`, `--prefill auto:16384` | 2092 | 118.4 | 104.9 | 1971 | 6.95 | 0.80 | 147.8 | 25938 |
| D: C + `STRATA_Q8_INPLACE=1` | 2079 | 121.5 | 109.2 | 1959 | 7.18 | 1.20 | 151.1 | 25940 |
| E: B with `--kv k8v4` | 1839 | 112.7 | 106.5 | 1783 | 7.36 | 1.23 | 147.1 | 25396 |
| F: B with `--max-context 65536` | 2063 | 117.7 | 108.8 | 1948 | 6.95 | 0.82 | 148.6 | 27008 |

Single-stream numbers do not move beyond run-to-run noise (cold decode 109-122 tok/s, prompt about 2,060 tok/s at 20K, 1,950-1,980 at 36K). What
moves is the 4-client case: A to B takes the mean reply from 8.59 s to 6.84 s and the aggregate from 125.3 to 149.8 tok/s (+19.6%), for +1,475 MiB.
Arms C to F did not beat B, so B is what runs.

Other points:

- `k8v4` (E) saves about 540 MiB against B but prompt reading drops from 2,057 to 1,839 tok/s at 20K and MTP acceptance from 71.5% to 64.3%.
- `--max-context 65536` (F) costs 1,070 MiB more than B and measures the same.
- MTP acceptance at `--spec 4`: 64-80% on this prompt set (arm E lowest) (a templated Traditional Chinese customer-service workload, so it drafts well; random text will accept less).
- Parallel 1..5 earlier the same day, 20K prompt, int8 with `--kv-resident 20480`: five slots start and fit (about 8 GiB free) but long
  multi-turn chats with five clients went past the KV window and the mean turn time was 108.6 s against 87.8 s with four, so the sweet spot on this
  card is 4 slots. These runs used a different harness and are not in `results.json`.

## Windows note

`arch_defaults.cpp` applies `parallel_default_env_cuda()` only on Linux CUDA (`linux_cuda`), so on Windows the nine switches above are not on
by default even with `--batch 4`; they have to be in the config's `env`. That is what arm A against B measures. I did not change the
engine here.

## Limits

- Speed only. No needle, quality or KL checks, and the greedy text of A and B was not diffed.
- One machine, one run per arm (the harness is not `tools/strata_bench.py`; the prompts are a private customer-service set, so only the
  token counts and timings are published).
- Built from the #7774 head, not from a release tag.
