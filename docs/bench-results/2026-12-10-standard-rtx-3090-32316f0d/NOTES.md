# Notes on this run

Added by hand after the run; the files `strata bench run` wrote are listed in `results.json` under `artifacts`.

## What the engine ran

The run config named no drafter, so the server made its own choice. From the engine command in `engine.log`:

- Drafter: DFlash2 (`--draft dflash2 --draft-fallback none`) with `--spec 6`, windows up to 8 tokens, no MTP layer
  loaded. The config's own `--spec 4` and `--mtp` were replaced by the server.
- Drafter file: `qwen3.8-flash-next-dflash2.q4_0-selq4.pack`, SHA-256
  `4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd` (hashed separately, 339,694,592 bytes). The model
  file list in `results.json` and `README.md` names `qwen3.8-flash-next-dflash2.q4_0.pack` instead, which is the other
  file in the same folder; the engine did not load it.
- The server's SSD conversation tier was on (its default), up to 32,768 MiB. Whether it served any request was not
  checked.

Other engine options are in `config.json`: IQ3_S at 262,144 context, `--kv int8 --kv-resident 65536`,
`--prefill auto:32768`, `--expert-cache auto`, `--pool-workers 15`, `--ple-io direct`, `STRATA_NO_LARGEPAGES=1`
(large pages off), `CUDA_VISIBLE_DEVICES=0`.

## Build

Source build of `7db50583baa0cb355bcb156cd51651260c771546` (engine 0.1.78): CUDA 13.4, Visual Studio 2026 Build Tools,
`cmake -S engine -B build -G "Visual Studio 18 2026" -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, then
`cmake --build build --config Release --target strata`. No local changes.

## Model files

Both GGUF shards' SHA-256 match the values `terminal/setup.py` pins for ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF at
`ed59f92082b1e93c0e96d60a8b11aab089b52f09`. The pack (`dense.bin`, `native_experts.txt`, tokenizer) and the expert
profile were made by Strata 0.1.44.1's setup from the same shards.

## Redaction

The runner replaced the home folder with `<home>`. I also replaced two local folders in `engine.log`, which the runner
does not know about: the data folder (models, packs, drafter) with `<data>`, and the install folder with `<install>`
(12 occurrences in 7 lines). The `engine_log` SHA-256 in `results.json` was updated to the redacted file;
`strata bench report` re-validates the folder, and every artifact hash matches its file (`SHA256SUMS`).
