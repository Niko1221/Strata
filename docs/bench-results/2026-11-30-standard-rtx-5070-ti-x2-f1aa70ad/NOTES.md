# Notes: 2x RTX 5070 Ti, Ryzen 9 9950X, Windows 11 (coding use)

Owner's notes to the standard run in [README.md](README.md) (status **complete**, 12/12 sanity, Strata 0.2.23 at
`4560d037`, engine 0.1.70 from the release). Everything below is measured on this machine; the real-use numbers are
from Strata's own monitor and are **not** standard results.

## Machine

- 2x NVIDIA GeForce RTX 5070 Ti 16 GB, PCIe Gen 5 **x8/x8** (ASUS ROG Crosshair X870E Hero), driver 621.40, no NVLink.
- AMD Ryzen 9 9950X (16 cores, AVX-512), 64 GB DDR5 (4x 16 GB), model files on a Samsung 9100 PRO NVMe.
- Windows 11 Pro build 26300. **The screens run on the CPU's iGPU**, so the two NVIDIA cards carry no desktop.
  Even so, Windows/WDDM keeps about 700 MiB per card away from CUDA (nvidia-smi free minus CUDA free).
- GPU power limits are left out of `results.json` on purpose (stock cards, no power or clock changes).

## Model and exact settings

ISTA-DASLab `Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, IQ3_S, revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09`, Strata's
own pack (`tools/iq_pack.py`), the shipped expert profile, MTP runtime from `Strata-data/mtp/rt`. Engine arguments:

```text
strata --pack Strata-data/packs/iq3_s
  --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
  --expert-profile data/expert-profile.bin --expert-cache auto --resident-budget-gib 34
  --prefill auto --spec 4 --spec-min-p 0.5 --pipeline-windows 2 --mtp Strata-data/mtp/rt
  --max-context 262144 --kv int8 --kv-resident 32768
  --vram-reserve-mib 200 --vram-reserve-later-mib 200
```

Run config: `"gpu": [1, 0]`, `"gpu_order": "as_given"`, `"layer_split": "auto"`, `"drafting": "mtp"`,
`"parallel": 1`, vision on the CPU. Environment: `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_SPLIT_LEND_RESERVE=0`.

Why these values (each measured here, Strata's own bench plus real runs):

| Setting | Why |
| --- | --- |
| MTP + `--pipeline-windows 2` | Pipeline windows run only with the MTP drafter. With them, decode above 32K context was 156 tok/s against 116-117 with DFlash2 (20 Nov, an older engine). |
| `--vram-reserve-mib 200` / `--vram-reserve-later-mib 200` | 0/0 won the bench (decode 114.9 -> 124.7 tok/s) but hung the engine 5 times in real runs (403-437 MiB free, WDDM paging) when desktop apps landed on the NVIDIA cards. 200/200 has been stable since 24 Nov. |
| `STRATA_SPLIT_LEND_RESERVE=0` | Engine 0.1.69 level 1, 2 runs each: decode 4K 113.8 -> 125.6, 16K 118.3 -> 126.1 tok/s, 16K prompt unchanged. |
| `STRATA_ROUTE_TAIL_SKIP=0` | Owner's choice (exact routing); the newer release makes off the default anyway. |
| CPU prefill share left on | A no-CPU-share variant was slower in a real coding task: 135 vs 147.5 tok/s write, 614 vs 915 tok/s read. |
| Left off | `STRATA_DENSE_I8_TC_MIN_T=4` (no gain), `STRATA_VHEAD_BITPLANE=1` (garbled output). |

## Real coding use (Cline agent, same engine and settings, 30 Nov 2026)

From Strata's monitor, one engine session of about 6 hours:

- 2,102 requests; 219 million prompt tokens, **99 % read from the conversation cache** (497 of the last 500 requests reused it).
- 1.60 million output tokens at **122 tok/s overall**; the last 12 requests at about 70K context averaged **128.6 tok/s**.
  Decode slows as the context grows (the session went to 215K tokens, 82 % of the window, before one compaction).
- MTP drafts accepted: 67 % of 1.46 million.
- Experts found in video memory: 88-89 % on average (11,171 cache slots, 21.7 GiB); 32.3 GiB pinned RAM; 379 MiB VRAM free at start.
- Of 4 h 22 min active time, 3 h 38 min was writing and 43 min reading: decode speed decides this workload.
- First token after a cached turn: 0.5-0.7 s.

## Limits

One machine, one standard run (a first run the same day gave the same speeds but was nonconforming: the release
install had no COMMIT file and the run was taken with `--url`, which listed only one card). The real-use numbers are
not a controlled test. No other setting was changed for this run.

Edited after the run: in `results.json` the two `hardware.gpus[].power_limit_w` values were set to null (the owner
does not publish power figures); nothing else in the runner's files was changed. Added: this file and
`engine-log-excerpt.txt` (the engine's start-up lines for this run, from its own log; home folder replaced by
`<HOME>`, power lines left out). The run used `--profile <run config> --no-start` against a server restarted just before.
