# [Benchmark] RTX 5080 16 GB + RTX 4060 Ti 16 GB (Peer Direct, Windows 11): Mistral 5 NemoChonk-Nano-95B-A7B native `.strata` (`Compact` & `Ultra` + `DMTP5`)

> Measured by `@cobra91` on `RubenTorney/Strata` branch `feat/nemochonk-nano-95b` (`bdf2a7007`, and mono-GPU on `1e1415c54` / PR #74).

## Hardware and software

- **GPU 0 (Primary)**: NVIDIA GeForce RTX 5080, 16,303 MiB VRAM (`sm_120`, PCIe Gen4 x16 max), headless (display driven by iGPU)
- **GPU 1 (Peer)**: NVIDIA GeForce RTX 4060 Ti, 16,380 MiB VRAM (`sm_89`, PCIe Gen4 x8 max), `--peer-device 1 --peer-direct 1` (`P2P=0`)
- **CPU / RAM**: AMD Ryzen 7 9800X3D (8C/8T), 94.9 GiB system RAM (`CPU=6 thr`, `mxfp4=avx2-fma`, `sk=avx2`)
- **OS / Driver / CUDA**: Windows 11 Professionnel (10.0.26300), NVIDIA driver `621.24`, CUDA `13.5.79` (`CMAKE_CUDA_ARCHITECTURES="89;120a"`)
- **Unit tests (`nc_unit_test.exe`)**: `ALL UNIT TESTS: PASS` on `bdf2a7007`

## Model files

- `NemoChonk-Nano-95B-A7B-Compact.strata` (35.53 GiB)
- `NemoChonk-Nano-95B-A7B-Ultra.strata` (47.22 GiB)
- `NemoChonk-Nano-95B-A7B-DMTP5.strata` (1.00 GiB, `Draft32K MXFP4` shortlist + 4-slot rank-64 LoRA)
- Reference GGUF: `unsloth/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`

## Dual-GPU Peer Direct results (`--peer-device 1 --peer-direct 1 --vram-reserve-gb 0.05 --tg 64`, commit `bdf2a7007`)

| Model / Mode | Prompt | `pp` (tok/s) | `tg` (tok/s) | VRAM Experts | VRAM Hit% | MTP Accept |
|---|---:|---:|---:|---|---:|---|
| **Compact Base** | 512 | **722.58** | **85.64** | 70.2% (`10,061 / 14,336`) | 97.1% | - |
| **Compact Base + `--cuda-graph 1`** | 512 | **722.50** | **101.58** | 70.2% (`10,061 / 14,336`) | 97.1% | - |
| **Compact `DMTP5 d=3` + `--cuda-graph 1`** | 512 | **521.11** | **139.44** | 66.6% (`9,889 / 14,848`) | 96.0% | 53.8% (`2.17 tok/step`) |
| **Compact `DMTP5 d=3` + `--cuda-graph 1`** | 4096 | **701.17** | **141.28** | 66.6% (`9,889 / 14,848`) | 96.0% | 56.5% (`2.21 tok/step`) |
| **Ultra `DMTP5 d=3` + `--cuda-graph 1`** | 512 | **348.27** | **119.08** | 49.7% (`7,381 / 14,848`) | 90.8% | 59.4% (`2.36 tok/step`) |
| **Ultra `DMTP5 d=3` + `--cuda-graph 1`** | 4096 | **429.51** | **99.40** | 49.7% (`7,381 / 14,848`) | 87.4% | 63.9% (`2.50 tok/step`) |
| *Baseline `UD-Q4_K_XL` Base* (`8014537d4`) | 512 | 506.90 | 63.56 | 52.1% (`7,476 / 14,336`) | 89.6% | - |
| *Baseline `UD-Q4_K_XL` MTP Q8_0* (`8014537d4`) | 512 | 439.90 | 84.63 | 49.8% (`7,395 / 14,848`) | 86.0% | 67.7% (`2.83 tok/step`) |

## Mono-GPU results (`1x RTX 5080`, `--gpus 1 --cuda-graph 1 --vram-reserve-gb 0.05 --pp 512 --tg 64`, commit `1e1415c54`)

| Model / Mode | `pp512` (tok/s) | `tg` (tok/s) | VRAM Experts | VRAM Hit% | MTP Accept |
|---|---:|---:|---|---:|---|
| **Compact Base** | **353.89** | **72.77** | 26.0% (`3,729 / 14,336`) | 76.5% | - |
| **Compact `DMTP5 d=3`** | **308.59** | **83.52** | 24.0% (`3,565 / 14,848`) | 74.0% | 63.9% (`2.56 tok/step`) |
| **Ultra Base** | **206.94** | **62.95** | 21.2% (`3,039 / 14,336`) | 71.0% | - |
| **Ultra `DMTP5 d=3`** | **200.56** | **66.69** | 19.7% (`2,926 / 14,848`) | 68.9% | 62.5% (`2.54 tok/step`) |

## Mono-GPU results (`1x RTX 4060 Ti`, `--gpus 1 --gpu-ids 1 --cuda-graph 1 --vram-reserve-gb 0.05 --pp 512 --tg 64`, commit `bdf2a7007`, H2D probe `3.2 GB/s`)

| Model / Mode | `pp512` (tok/s) | `tg` (tok/s) | VRAM Experts | VRAM Hit% | MTP Accept |
|---|---:|---:|---|---:|---|
| **Compact Base** | **199.43** | **42.25** | 27.1% (`3,884 / 14,336`) | 77.2% | - |
| **Compact `DMTP5 d=3`** | **183.34** | **63.49** | 25.1% (`3,721 / 14,848`) | 76.3% | 58.5% (`2.41 tok/step`) |

## Notes

- All runs used `strata-nemochonk --bench` (single-request synthetic benchmark, `kv=bf16`, `promote=3`, `eprof=1`, `overlap=1`).
- Correctness verified at `--temp 0` on both `Compact.strata` and `Ultra.strata` (100% byte-exact `Base` vs `DMTP5` parity).
