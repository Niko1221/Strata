[TUI] Delta updates for re-pinned model files: fetch the changed parts, opt-in

Closes #9490. Scope issue: #9831. Related: #7214 (Gyro catalog v2 pin bump, the case that motivated this), #7362 (stale-pin failure, closed).

## The problem

When Strata's pins move — a re-quantization, a rebuilt chat template, a GGUF metadata fix — the file on disk is
correct for the old release and wrong for the new one. The only response today is a full re-read (repair, which
pulls every piece from the server) or a full re-download: for the Gyro-M re-quant that is 92 GB to move 2.7 GB
of expert bytes (#9490 is a user's report of exactly this path on Windows). The finish mark has a worse variant
of the same problem: a `.done` mark naming the old SHA-256 makes `download()` declare a stale file done and
return — the user keeps serving old bytes under a version that pins new ones, with no signal.

## The result

A piece-hash delta path in `setup.py`, strictly opt-in (`STRATA_DELTA_UPDATE=1`):

- The default path is unchanged byte for byte — no extra request, no new state, nothing fetched that was not
  fetched before. With the flag off, the new tests prove the old whole-file behaviour runs untouched.
- A manifest (`terminal/tools/delta_manifest.py` builds it) names an exact `from_sha256 -> to_sha256` pair, the
  SHA-256 of every 32 MiB piece of both files, and 1 MiB sub-block hashes only inside differing pieces. For the
  real Gyro-M v1->v2 bump (2,759 of 87,706 1 MiB blocks changed — measured, files on disk) the manifest is
  ~200 KB against a 91.97 GB file.
- The client proves locally before touching the network: every piece hash of the on-disk file against the
  manifest's FROM side, so a wrong file is rejected after the first piece. It copies with `os.reflink` (APFS,
  btrfs, XFS — only written bytes land on disk; a filesystem without reflinks gets no delta, because a full copy
  is more expensive than the download), fetches only the differing ranges from the same pinned URL, verifies
  every sub-block as it arrives, and the completion proof is the whole-file SHA-256 against the new pin. Any
  failure anywhere: discard the copy, fall back to the repair path exactly as it exists today.
- The stale-mark fix: a mark naming a SHA-256 that is not the current pin falls through to the size/hash checks
  instead of declaring the file done. Marks that name no hash stay the offline skip (#444 offline installs
  unaffected). This part applies whether or not a delta exists, and it closes the #7362 dead end.

## Approach notes

Why piece-hash manifest over bsdiff/xdelta3: generating a binary diff over 92 GB is impractical at release time,
and for high-entropy quant payloads a compressed patch is barely smaller than the changed bytes themselves (the
Gyro patch: raw 2.89 GB, zstd 2.90 GB — compression adds nothing). The manifest is smaller than any patch file
and needs no new dependency or patcher binary on the user's machine; the ranges are fetched with the same
pinned URLs and Range support the parallel downloader already uses. Hugging Face's Xet storage does chunk-level
dedup natively, but Strata's download path is plain HTTP Range today — Xet-aware fetching would be a much larger
change than this opt-in path.

## Validation

All three Python steps were run under CI's pinned env (Python 3.12, pytest 9.1.1) and parallelized with
`pytest-xdist -n 8`, which is worth recommending for local runs: py-tests 12 m 41 s, py-tools 4 m 41 s, py-serve
4 m 18 s against a serial run that takes many times longer. Note: plain whole-directory globs also collect the
`*_test.py` engine harness scripts, which parse argv at import and crash an xdist worker — mirror what
`tools/check` targets (`test_*.py`), not `*.py`.

Passed:
- 11 new tests (`terminal/tools/test_setup_delta.py`) against the local Range server from `test_setup_download.py`:
  the byte count actually asked of the server is the changed bytes only; corrupt/fetched-wrong bytes abort before
  the replace; the fallback reads the whole file (the pair of tests measures the bandwidth claim); stale-mark
  fall-through; opt-in off = old behaviour.
- Adjacent suites green after the `download()` mark change: `test_setup_download`, `_download_tail`,
  `_download_length`, `test_setup_model_pins`, `test_setup_pins`, `test_setup_gyro` — 123 tests total.
- End-to-end on the real files (outside Strata, on this box): v1 -> v2 patch applied to a btrfs reflink clone in
  1 m 55 s, whole-file sha256 of the result equals the new pin exactly. The patch itself (2.9 GB, so linked rather
  than attached) is published as a worked example of what this bump actually changes:
  [`shikaku2/gyro-gyro-m-v1-to-v2-patch`](https://huggingface.co/shikaku2/gyro-gyro-m-v1-to-v2-patch), whose
  `PATCH-META.json` carries the from/to SHA-256 pair and the patch's own hash. This PR ships no manifests filled
  in — see Limits.
- py-tests (`terminal/tests`, snapshot excluded): 6,285 passed, 81 skipped, 2,564 subtests passed.
- py-tools (`terminal/tools/test_*.py`, `tools/test_*.py`): 2,759 passed, 31 skipped, 1,135 subtests passed.
- py-serve (`serve`): 2,810 passed, 29 skipped, 34,904 subtests passed.

Failed: four, all reproduced identically on plain `origin/main` in the same parallel command, none attributed to
this change:
- `test_launch_tui.py::PicturesParallelTuning::test_pictures_are_offered_and_on_for_a_qwen4_tier_on_a_fresh_intel_pc`
  — expects Intel pictures to be offered, but main's own string says "not available on Intel Arc cards yet"; a
  test/string mismatch on main, pre-existing.
- 3 × `tools/test_setup_amd.py` (`RocmSplitLayout` × 2, `GpuLists::test_wheels_hold_one_family`) — environmental:
  this box has `/opt/rocm` installed, which those tests expect not to be present.
- One parallel-only flake seen and not reproducible: 2 × `tools/test_setup_qwen36.py::InstallOwnPath` failed in
  the first `xdist -n 8` run and passed in a rerun of the same command, standalone runs, and the parallel run of
  `origin/main`. Both tests assert exactly one `get` call; nothing in this branch adds a transport call, and the
  file passes standalone and in the re-runs. Flagged here as an isolation observation, not a claim against CI.

Not run: engine builds (no C++ touched), host steps (no host code), Windows/macOS (not available here), config
snapshot (needs the Node harness).

## Limits

- The manifest must be published beside the new revision; Strata ships the URL table (`DELTA_MANIFESTS`), empty
  for every file without a delta — this PR ships no manifests filled in.
- A file whose size changed between pins gets the old path (full download): the delta only applies to same-size
  files at an exact from->to pin pair, which is what it claims.
- In-place writes go into the reflink copy only; the original is never opened for writing. If the user's
  filesystem has no reflinks (ext4 without, NTFS), the answer is "no delta", not a silent 92 GB copy.
- Disk needs free space for a few GB beside a 92 GB file during the update; on a full disk the clone fails and
  the old path runs.
