# NCX conversation spill: comparison runs against PR #10580

Raw data and reproduction steps for the switching-latency comparison between PR
#11616 (this candidate, `230bfb177`) and PR #10580, measured on one machine.
These are short switching-latency runs, not a sustained decode-throughput or
cold-storage benchmark.

## Hardware and settings

- RTX 5070 Ti 16 GiB, 64 GiB RAM, ~2 TB NVMe, RHEL 8.10, CUDA 12.9.
- NemoChonk-Nano-95B-A7B Ultra + DMTP-5, BF16 KV, 262,272 context limit.
- 4 GiB RAM conversation cache, one slot, min 1,024 tokens; 16 GiB spill
  budget (`--conversation-spill-mib 16384`), persistence on.
- OS page cache left enabled; no manual drop between runs.

## Builds

- `ncx`: this candidate at `230bfb177` (engine 0.1.96).
- `ncx-464a7bde8`: base build without spill (engine 0.1.96).
- `ncx-10580-port`: PR #10580's 3-file patch applied to `464a7bde8` (four
  context conflicts resolved; the cache logic kept as in the PR).
- `ncx-10580`: PR #10580 at its original `2f8ca5346` (engine 0.1.88), run
  separately afterward; not directly comparable.

Binaries are not committed. SHA-256 of the local builds: see `versus.sha256`.

## Reproduce

1. Build the three `ncx` binaries as above (CUDA 12.9, `sm_120a`).
2. Put them next to these scripts together with a copy of
   `engine/tests/cuda/ncx_spill_smoke.py`, and adjust `models=` to the local
   pack directory.
3. Run `./compare.sh` (old base vs candidate), `./long.sh` (the 32K-256K
   pinned-spill and eviction sequence), and `./versus.sh` (candidate vs
   #10580 same-base port). Each stops the co-hosted Qwen service first and
   restarts it afterward; they need `sudo` for systemctl.
4. `compare.py`, `versus.py`, `compare_report.py`, `vs_report.py` and
   `vs_doc.py` turn the logs into the CSVs and tables here.

## Results

Same 32,768-token restore after a chat switch and 32,769 after restart on both
matched-base builds; all 15 matched-base requests produced identical token IDs.
Full averages, caveats and per-request tables are in `comparison-summary.md`,
`versus.md` and `compare.md`; `versus.csv` and `compare.csv` carry the parsed
per-request rows.

`long.sh` runs the GPU end-to-end check at 32K, 64K, 128K and 256K
(`--long-switches`): pinned spill under a protected restore and RAM eviction
both passed at every size.

## Notes

- Raw run logs (`versus.log`, `compare.log`, `long.log`, `test.log`) stay
  local by repository convention (`*.log` is ignored); the scripts regenerate
  them with `tee` on every run, and `compare.sh` logs its exact command lines
  on the first line.
- The original #10580 build matched 10/15 token IDs, but three differing
  requests had zero reuse; that comparison cannot attribute the difference to
  the cache.
- No ABBA across many repetitions here; run-to-run variance is visible in the
  paired per-run numbers inside `versus.md`.
