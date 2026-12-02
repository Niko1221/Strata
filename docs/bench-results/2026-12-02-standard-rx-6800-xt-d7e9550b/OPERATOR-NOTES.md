# Operator notes for run `20261202T123412Z-d7e9550b`

The generated `README.md`, `results.json`, `outputs.jsonl` and `config.json` are unedited. Note that `results.json`
lists no `engine_log` artifact: the run used `--no-start`, so the runner did not start or harvest an engine log. The
`engine.log` published here is the serving log of that same engine instance, taken from the app's own log file
(`strata-iq3_s.log` in the install folder) and redacted by hand (see *Redaction* below). It covers engine startup at
12:16Z through the end of the run that follows this one, so both folders in this PR carry the identical file, sha256
`459b011aaecdcb80f08c45ded125f140c7a1da6db274a1d3ee30028481244426`, which is why the two runs can be compared request by request. `.gitignore` has a global `*.log` rule,
so this file needed `git add -f`; the protocol's *Submit and review* section asks for the engine log in the report
folder, which is why it is included anyway.

## How this run was made

- Command, verbatim from `results.json`:

  ```text
strata bench run --profile app-1 --no-start --suite standard-v1 --track custom --quantization IQ3_S
  --track-notes Engine 0.1.70-windows-x86_64-hip-rdna2 (release package, not a source build); RX 6800 XT 16GB gfx1030; Ryzen 5 5600X; 128GB RAM; Qwen3.8-Flash-Next GSQ-RCO IQ3_S split GGUF + PLE gguf; prepared pack D:/models/packs/iq3_s; custom expert-profile.bin 24576 ranked pairs; deviating from setup defaults: --max-context 131072 --kv int8 --kv-resident 32768 --vram-reserve-mib 1536 --prompt-cache-spread --ple-gguf (PLE 26.8GiB pinned in RAM) --draft dflash2 (dflash2.q4_0-selq4.pack, --spec 6 --draft-conf 0.35, --draft-fallback none, no MTP layer served); expert cache auto -> 3968 slots 7.57GiB, prompt path borrows 1444 slots; pcie_frac auto 0.55 -> 0.40; one serving slot
  --custom-pack prepared pack D:\models\packs\iq3_s (tokenizer + 1466MiB weights, 302 canonical tensors served natively); expert-profile.bin built for 24576 slots; dflash2 draft pack q4_0-selq4 with draft_vocab.bin
  --background Strata desktop app and its agent conversation were live on the same engine during the run
  --json
  ```

  `--no-start` was used on purpose: the profile `app-1` (`9b8cb4ab69e4e489`) was already running as the app's own
  instance, so this run measures the engine the desktop app actually uses, not a freshly launched one. The engine had
  started at 12:16Z (`engine_ready_s` 1021) and had answered 30 requests before the first benchmark request, and the
  warmed expert cache was already populated. This is therefore a warm-engine run, not a cold-model run.
- During the run this server had another client: it is the server serving the reporter's own Strata agent
  conversation, and it has **one** serving slot. Seven agent requests of 43,031 / 43,884 / 45,119 / 45,902 / 46,472 /
  47,554 and 48,239 prompt tokens were served between this run's 4K and 16K requests; those are the
  `strata serve: prompt 4xxxx tokens` lines inside the run's window in `engine.log`. The effect is on queueing, not
  on the engine's own rates: `performance-short-r1` took 1.69 s to the first token, while r2 and r3 queued behind an
  agent request at 15.45 s and 19.27 s. Prompt and decode rates stay within 1-2 % across repetitions
  (prompt-16k 797.6 / 802.4 / 802.0 tok/s, decode 37.9-41.6 tok/s), because those come from the engine's own timings.
- No other load on the machine: desktop session idle apart from the Strata app, no other GPU user.

## Why the corpus prompts were read fresh here

The same agent traffic that inflates TTFT also evicted the parked conversation KV, so all three repetitions of the
4K and 16K prompts read `0 reused` prompt tokens and this run passed the reuse check. A second run of the same
configuration with the agent idle is in `../2026-12-02-standard-rx-6800-xt-b53fabf0`, and there the corpus prompts
were served from cache and the runner excluded the performance phase. Read that folder's notes before treating the
difference between the two runs as a hardware effect.

## Facts the runner could not read

- `software/runtime`: this install has no system ROCm. The HIP runtime is the one shipped inside the engine package,
  `amdhip64_7.dll`, file and product version `10.0.3686.0`, described as
  `AMD Accelerated Parallel Processing amdhip64 7.17 Runtime`.
- AMD community tuning is on, but the startup log says the gfx1030 rocBLAS tables load only when the running rocBLAS
  is exactly `5.4.0.ad84daa81c` or `5.2.0.dabb6df2b98-dirty` and `STRATA_ROCBLAS_TUNING` points at them. Neither holds
  here, so those tables were not used; the `simt2` QSA selector is the default. Prompt GEMMs ran the gfx103x default
  (`the prompt's 16-bit GEMMs run FP16 in and out by default here`, `STRATA_HIP_PROMPT_F16` unset).
- Model repository revision, quantization source revision and tokenizer revision are genuinely `not measured`: the
  `.done` sidecars carry only a `sha256` line (`4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3`)
  and the prepared pack has no repository metadata. Model files are 54,817,524,224 and 28,800,138,432 bytes.
- Memory layout the engine chose, all from `engine.log`: expert cache 3968 slots / 7.57 GiB (auto, shrunk from 4154
  slots), prompt path borrows 1444 slots (2.73 GiB), `--ple-io ram` chosen for the 26.8 GiB PLE table (119.2 GiB RAM
  free), pin-by-need 1929 ranges / 28.96 GiB pinned / 74.5 % of non-resident experts, KV streaming 32768 of 131072
  cells per QSA layer in VRAM with K/V in 1.55 GiB pinned RAM, DFlash2 drafter windows up to 8 tokens and no MTP layer.
- `pcie_frac` adapted itself during the session: probe 28.1 GB/s gave 0.55, then 0.50 (95 us per missed expert),
  0.45 (87-89 us) and finally 0.40 (82 us / 25.1 GB/s).

## Numerical health

Over the whole serve session covering this run and the one after it (590 served requests), the log contains no
`non-finite`, NaN-logits or numerical-health warning for IQ3_S on gfx1030. KV streaming block reads hit VRAM
96.3-99.8 % of the time.

## Redaction

The runner left paths such as the profile directory and the engine's own paths in the log, so `engine.log` was
redacted by hand before publishing: the home folder became `<HOME>`, the model folder `<MODELS>`, the Windows user
name `<user>`, the host name `<host>`, and every API key string became `<redacted-key>`. `results.json`,
`config.json`, `README.md` and `outputs.jsonl` were not edited; they contain no user name, host name, absolute home
path or key (checked with a pattern scan after redaction). `SHA256SUMS` was computed after that scan. Check out with
`core.autocrlf=false` if you want to verify the hashes against a working tree, because the LF files otherwise arrive
with CRLF on Windows.
