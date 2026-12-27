# Gyro-M v1 → v2: what actually changes, and the delta-update idea

Measured 2026-12-14 on this box (RX 9060 XT, btrfs `/mnt/nvme` with `compress-force=zstd:1`, `beesd` running during the download).

## The two files

| | local v1 (Strata's pinned download) | hub v2 (revision `35db9f1d`) |
|---|---|---|
| path | `/mnt/nvme/models/models/gyro-Gyro-M/Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf` | `agentionai/Qwen3.8-Flash-Next-Gyro-GGUF@35db9f1d…/Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf` |
| size | 91,965,774,272 B | same total (payload region 91,954,731,520 B) |
| sha256 | `7aa36d15131d2551…` | `4791f759c7fbbf47…` (hub-published LFS pointer) |

`gguf-sections --compare local <hub URL>` (HTTP byte-ranges only, no payload transfer):

- **tensor-info identical**: all 1224 tensor names + dims + dtypes + offsets byte-equal.
- **KV metadata identical** (10,965,032 B).
- size difference +0 B; whole-file sha differs → **only tensor payload bytes changed**.

That is the precondition for a delta update: a patch only ever has to carry payload bytes; header, KV and tensor-info can be reused as-is, and the final whole-file SHA-256 (which Strata already pins per file, `REPO_PINS`) is the completion proof.

## Space behaviour during the download (btrfs + bees)

Download in progress (`hf` → `/mnt/nvme/models/gyro-v2-staging`, partial 45.7 GiB at time of writing):

- `df` before: 838 GiB used / 115 GiB free. At 45.7 GiB downloaded: **840 GiB used / 113 GiB free** — ~1.8 GiB filesystem growth for 45.7 GiB written.
- `btrfs filesystem show`: 835.12 → 836.92 GiB used (+1.8 GiB) over the same window.
- `filefrag -v` on the partial file reports 638,411 extents with all physical offsets distinct from data offsets — a btrfs artifact (shared/compressed extents), so extent counting is NOT a good dedup measure here; the df/FS-used delta is the honest signal.

So the "90 GB needs 90 GB free" assumption is wrong on this box: bees dedup (identical extents reflinked) plus zstd:1 means the true-new bytes are a small fraction. Caveat: exact split between dedup and compression is not yet isolated; re-measure after the download completes and again after deleting v1.

## Delta-update design (PR idea)

Goal: update a pinned GGUF to a new revision of the **same repo/file** without re-downloading the whole payload.

Precondition (checkable without the payload): `gguf-sections --compare`-style read of both files' GGUF prefix — KV + tensor-info identical, payload region same size. (For Gyro v1/v2 this holds exactly.)

Mechanism options:

1. **rsync-style delta asset.** Publish a small patch (per differing tensor: offset, length, new bytes; zstd-compressed), host beside the release. Client: reflink/hardlink-copy the old file, overwrite the differing tensor payloads, verify whole-file SHA-256 equals the new pin. Download size = changed payload + patch overhead.
2. **Piece-hash delta.** Reuse Strata's existing 32 MiB piece machinery (`parallel_download` already keeps a 32 MiB piece list for resume/repair, setup.py ~2965): publish per-piece SHA-256 for the new file; client hashes local pieces, downloads only mismatched pieces. No bespoke patch format; worst case falls back to full download. 92 GB / 32 MiB ≈ 2800 piece hashes ≈ 90 KB of metadata.
3. **Server-side delta (rsync over HTTP)** needs hub support — unlikely; option 2 is self-hostable on GitHub release assets.

Per-tensor payload diff size: measured after download completes via `gguf-sections --same-tensors A B` (identical-tensor count + differing bytes). If identical tensors dominate (e.g. the whole PLE table and dense towers unchanged, only expert payloads re-encoded), option 1/2 downloads only the expert bytes.

## Strata code facts (for the PR)

- The pin that gave us v1: `GYRO_FILES["Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf"] = (91965774272, "7aa36d15…")` (setup.py:423-424), revision `1ada0842…` pinned in `HF_REVISIONS` (setup.py:129). v2 would be a pin bump: same size, sha `4791f759…`.
- **`repair_download` (setup.py:3810) already implements the delta**: "a finished file whose SHA-256 is wrong is not thrown away: read it again from the server piece by piece, compare each block with the disk and write only the blocks that differ", over the 32 MiB piece list (`_Pieces`, same machinery `parallel_download` uses for resume). It is invoked only from `download()` (setup.py:4032) when a *finished* file fails its **current** pin — i.e., repair exists for corruption, not for a version bump.
- The gap is small: when the on-disk file is whole + `.done`-marked but hashes to an **older pinned revision** (or a recorded previous pin), route it through `repair_download` against the new URL instead of re-downloading. The existing completion proof (whole-file SHA-256 after repair) stays. Hub LFS files serve byte ranges, which `_Source` already requires (`_NoRange` → fall back to full download).
- Pack staleness after a swap: pack stamp is `prepared_files.stamp(pack, "iq_pack", source=prepared_files.source_identity(trunk))` (setup.py:11949-11957) — the source identity is recorded, so a changed GGUF is detectable; the hub README's manual procedure is delete `packs/gyro-gyro-m` and let setup rebuild (`iq_pack.py --gguf <file> --out <pack> --compat-bf16`).
- CONTRIBUTING.md: new feature opt-in, default path byte-identical, agree scope in an issue before a feature PR; title needs an area tag (`[TUI]`/`[Other]` — setup.py is the Terminal/setup area).

## Repair run (started 2026-12-14, alongside the full hf download per user choice)

Standalone piece-repairer at `/tmp/opencode/gyro-repair.py` (mirrors `repair_download`/`_repair_piece`): reflink-clone v1 → `/mnt/nvme/models/gyro-Gyro-M/v2-repair/…`, 8 connections, 32 MiB pieces, 1 MiB block compare, rewrite-only-differing, then whole-file sha vs `4791f759…`; writes `.done` mark on success. HF serves the pinned revision through the Xet CDN with proper 206/Content-Range (`/resolve/<rev>/` verified). Killed once the pod patch was in hand; its evidence: first 41 GiB fetched with 0 bytes written — corroborates "unchanged except experts".

## Patch demo (the PR's worked example, done 2026-12-14)

Generated on a Runpod CPU pod (`lgkv19aphjwo2a`, cpu5g 32 vCPU, $1.47/hr): download v1 + v2 on the pod's link, python block-patch (`/work/mkpatch.py`): per 1 MiB block of v2 — changed block's bytes then marker byte `0`; identical block just marker `1`. Raw patch **2.7 GB**; zstd-12 ≈ 2.75 GB (zstd gained nothing: the payload is high-entropy quant weights — the extracted file is smaller than its own `.zst`); pushed to private hub repo `shikaku2/gyro-gyro-m-v1-to-v2-patch` (`gyro-v1-to-v2.patch.zst` + `PATCH-META.json` with both revisions/shas).

## Patch remade (Dec 14): extracted, marker-first, sha256-verified

- The pod format (payload-then-marker) was ambiguous to read; remade locally as **blockpatch v2**: per 1 MiB block of v2, marker `0x01` = identical (no payload), marker `0x00` + block bytes = replace; last block is the file's remaining length. Tool: the `blockpatch` llamp (`~/.local/bin/blockpatch` → lane `bin/blockpatch`, public in Llamp-Skill @ `9bfdcda`, tier measured).
- Build: v1.bak (sha `7aa36d15…`, = Strata pin) → v2 (sha `4791f759…`, = new pin); 2,759 changed blocks of 87,706; patch 2,893,108,890 B; **patch sha256 `8ef00793ceed0545e1a7a7431cf8db20facfbc9851ab737b488cfcd6764658c7`**.
- Proof: `cp --reflink=always` of v1.bak + `apply --in-place` → result sha256 == v2 pin exactly, 1m55s, ~2 GB of real disk (CoW clone; bees dedupe runs on this box).
- Hub repo is public (`shikaku2/gyro-gyro-m-v1-to-v2-patch`) and now carries `gyro-v1-to-v2.patch` (extracted) + updated `PATCH-META.json` (patch sha256, changed-blocks, v2 format). The `.zst` delete through `/api/.../commit/main` reported success twice but the file survived (Xet backend) — remove it from the web UI.
- Verification rule: `sha256sum` of the patch == `patch_sha256`; after apply, whole-file `sha256sum` == `to_sha256`. That's the whole trust chain; no other checksum needed.

Applied locally (`/tmp/opencode/gyro-apply.py`) into the reflink clone, so only changed blocks hit disk:

- **2,759 changed blocks of 87,706** — 3.1% of the file; ~2.89 GB written.
- Result sha256 = `4791f759c7fbbf47…` → byte-identical to hub v2 (`PATCH_OK`).
- Changed-block range map (v1.bak vs patched file): **every changed block lies between ~51 and ~85 GiB** — the MoE expert payload region. Header, KV, tensor-info, embeddings, dense/attention towers and the PLE table (first 51 GiB) are byte-identical.

Consequences:

- **Patch delivery of a same-layout revision bump is ~2.7 GB instead of 92 GB** — option 1 in the design section, demonstrated end to end.
- **The pack stayed valid without a rebuild**: `index.txt`/`native_experts.txt` map absolute GGUF offsets (tensor-info identical ⇒ offsets unchanged), and `dense.bin`/`compat-bf16.json`/tokenizer come from the unchanged prefix. The engine mmaps experts straight from the GGUF, so the patched file serves v2 weights as-is. A pack stamp check is still the right guard, but the hub README's "delete and rebuild the pack" is only needed when tensor layout changes.

## Status

- [x] remote compare proves header/tensor-info identical
- [x] v2 in place, sha verified = `4791f759…` (via patch; local v1 kept as `…gguf.v1.bak`)
- [x] per-block diff: 2,759 changed blocks (2.89 GB), all in the expert region
- [x] file swap + `.done` mark updated to v2 sha; pack kept (layout unchanged ⇒ still valid)
- [x] serving smoke test: gyro profile cold-loaded, answered 27×13=351 at 51.2 tok/s (spec decoding accepted), chat model recovered after (2026-12-14)
- [x] pod terminated by user; `/mnt/nvme/models/gyro-v2-staging` empty (8 K), patch kept in `/mnt/nvme/models/gyro-patch`
- [ ] draft issue for Strata (scope agreement per CONTRIBUTING.md before a PR)
