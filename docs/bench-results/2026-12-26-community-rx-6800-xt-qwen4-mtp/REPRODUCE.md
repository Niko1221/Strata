# Reproduction notes (sanitized)

This package records a completed measurement; reproducing it requires the same hardware class
(RX 6800 XT / gfx1030 or comparable), the same container image lineage, and the same model files.
Steps as executed (2026-12-26, UTC):

## Environment

- Host: Dell Precision 5820 workstation — Xeon W-2133, 62 GiB RAM, Fedora 45, RX 6800 XT gfx1030
  16 GiB, ROCm Core SDK 10.2 (custom TheRock toolchain), HIP 7.17.26434.
- Image: `strata:0242cand-q4lite-0.1.94-rocm102-gfx1030` =
  `sha256:5a26d2c001f1c1dbcd15bce3b240fc26207ba8608e7ee7c83f35569d234d6853`
  (Strata v0.2.42 base, commit `64056e7d`; engine Q4 Lite 0.1.94 custom hip-rx6000).
- Model: Qwen4-35B-A3B UD-IQ4_XS @ `unsloth/Qwen4-35B-A3B-GGUF` rev
  `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` (SHA256SUMS 3/3 verified; re-verified in-window).
- MTP runtime: M019-generated pack (`dense.bin` `5c081e3d…`, `experts.bin` `26b132ed…`; manifest 6/6).

## Configurations (single-variable delta: the MTP sidecar key)

- Baseline: run config `ac23eacd3c5a3b81cf867ec64ccb083f83b9246a2020b5ad59d379db9ed584b5`
  (no `qwen4_mtp` key) → engine suffix drafting (`--spec 2`), no `--mtp`.
- Tuned: run config `eabe079809ffca28cef5158951c5a21cd506bc38e9226202a14af943dac0bac5`
  (baseline + `"qwen4_mtp": "<mtp-rt-dir>"`) → engine `--mtp <rt> --spec 3 --spec-min-p 0.5`.

## Procedure

1. Snapshot production state + checksums (config / key fingerprint / MTP pack / model).
2. Stop the production service; confirm VRAM release (16,351 MiB free observed).
3. Per configuration: create a disposable container (spec in `README.md`; production directories bound
   read-only; benchmark-local generated API key; restart policy `no`), wait healthy (~60–130 s to
   warm the page cache), verify MTP state (baseline: no `--mtp`, zero draft-load lines; tuned:
   `--mtp --spec 3 --spec-min-p 0.5` + "draft layer loaded (native Q8_0/Q8_0), 926 MiB").
4. Warm-up: 6 requests (1 per workload family), excluded from measurement (`r1-warmup/`).
5. R1 measured matrix (nonce cache-bust; identical `m020_bench.py` invocation both configs):
   w1_short×10, w2_p4k×3, w3_p16k×3, w4_p32k_needle×2, w5_longgen×2, w6_greedy×3 (`r1-paired/`).
6. R2 standard-v1 suite (frozen corpus; fresh benchmark data dir → cold cache): in-container
   `strata bench run --url http://127.0.0.1:8080 --suite standard-v1` (`r2-standard-*/`).
7. Teardown containers; restart production; run the full verification battery (image hash, config
   checksum, key fingerprint, health, smoke generation, VRAM).

## Tools

- `m020_bench.py` (MISSION-020 evidence script; `--only <full-workload-name> --reps N --out DIR`;
  nonce cache-bust; records usage/cached_tokens per request). NOTE: `--only` requires FULL workload
  names (w1_short, w2_p4k, w3_p16k, w4_p32k_needle, w5_longgen, w6_greedy).
- `m020-monitor.sh OUT 5 N` (5 s VRAM/RAM/GPU sampler).
- Standard suite: in-container `strata bench run` (image-bundled standard-v1 corpus, SHA-256
  `e75eff8b9feea04f745520b392c4c17d97aefc1ba185e222aa6740efa8f68407`).

The measurement scripts themselves live in the MISSION-020/022 evidence workspaces (not bundled here;
they are machine-local tooling). The per-request records in this package fully document the executed
measurements.