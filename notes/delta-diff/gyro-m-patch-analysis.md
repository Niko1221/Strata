# gyro-M v1 -> v2: what a published patch actually changes

Fixture: `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`, `Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf`.
Revisions `1ada0842…` (v1) -> `35db9f1d…` (v2), both **91,965,774,272 bytes**, whole-file
sha256 `7aa36d15…` / `4791f759…`. The publisher ships `shikaku2/gyro-gyro-m-v1-to-v2-patch`
(`gyro-v1-to-v2.patch`, 2,893,108,890 bytes, sha256 `8ef00793…` verified) plus `PATCH-META.json`
(blockpatch v2: per 1 MiB block of the target, marker `0x01` = identical, `0x00` = payload).

Everything below was measured on 2026-12-26 by `parse_patch.py` in
`/mnt/zfsserver/aaron/modeltesting/` (block map cached in `gyro-v1-changed-blocks.json`,
per-tensor table in `gyro-v1-changed-tensors.json`; the tensor table came from
`gguf-llamp --json --with-tensors` on the v1 file, 1,224 tensors, arch `qwen4exp`).

## The change is payload-only and sub-tensor

| fact | measured |
|---|---|
| changed 1 MiB blocks | 2,759 of 87,706 = **3.15%** |
| merged into contiguous runs | **48** runs, 45–68 MiB each, 2,893,021,184 bytes |
| bytes changed below `data_start` (header + tensor table, 11,042,752 B) | **0** |
| changed bytes landing inside tensor payloads | 2,893,021,184 = 100% |
| tensors touched | **447** of 1,224 (351 fully covered, 96 partially) |
| what changed | attention `attn_q`/`attn_qkv`/`attn_k`/`attn_v`/`attn_output`, `ssm_out`, `ssm_a`, a few `bias`, `token_embd.weight` — all 48 layers, no expert FFN weights beyond grazed tails |

Over the wire this pair costs 2.893 GB with the published patch = **3.15%** of the file.

## Whole-tensor granularity is the wrong granularity here

Fetching every *touched tensor* in full costs **14,330,716,352 B = 15.58%** of the file:
**4.96x** the block patch, and 11.4 GB of it is bytes that did not change. The worst offenders:

| wasted | tensor span | changed bytes in it | tensor |
|---|---|---|---|
| 674,776,128 | 675,430,400 | 654,272 | `token_embd.weight` |
| 222,777,408 | 222,822,400 | 44,992 | `blk.41.ffn_down_exps.weight` |
| 222,770,880 | 222,822,400 | 51,520 | `blk.13.ffn_down_exps.weight` |

A 68 MiB run sits across a tensor boundary, so it drags in the head or tail of a big neighbouring
tensor. The fix is not "diff tensors then fetch tensors": the manifest already supports
arbitrary `runs`, so the planner must emit **ranges**, and range boundaries should be snapped to
tensor payload edges where the run covers a tensor wholly (which 351 of them are).

## Same-size, identical-table pairs cannot be planned locally

The header and tensor table are byte-identical between v1 and v2 (0 changed bytes below
`data_start`), so a table diff finds nothing to fetch. Localizing payload edits then needs
content knowledge the client does not have:

- Hugging Face gives no download-side chunk hashes. The resolve `ETag` is the **Xet** file hash,
  not a sha256; `GET /api/models/{repo}/tree/{rev}` gives the whole-file `lfs.oid`;
  `/v2/file-chunk-hashes` is upload-side and returns opaque Merkle subtrees.
- Xet's dedup is storage-side: a download fetches up to 64 MB compressed *block* subranges from
  the CAS and there is no local chunk cache for downloads (`HF_XET_CHUNK_CACHE_SIZE_BYTES` was
  retired), so a one-line template edit still re-fetches the surrounding blocks.
- Therefore the only cheap oracle for a same-size weight update is one the **publisher** makes:
  blockpatch v2 (`blockpatch apply <copy-of-v1> <patch> <out> --in-place --sha256`), or our own
  format-2 manifest.

Consequence for the design: the no-manifest planner must detect "table identical, size identical"
and **refuse** rather than emit a plan that fetches the whole file or 15.6% of it. For that class
of update the choices are the publisher's patch (3.15% here) or a plain re-download. The other class —
a chat-template edit that moved the file's size — is measured in `gemma-chattemplate-delta.md`.

## Verification target

v2 is deliberately not downloaded: `blockpatch apply` on a copy of v1 must reproduce a file that
hashes to `4791f759c7fbbf4742e8c07249583233d038415d9964f70d4ff476990842e770`, which is also the
`to_sha256` pin a Strata delta would verify against.
