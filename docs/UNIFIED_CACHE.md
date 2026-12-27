# Unified session cache pilot (#11744)

This branch starts from the #11421 merge at a8a26af7a. It excludes the
NCX/Qwen UCE work. Glimmer capture, restore, prefix selection and synthetic
test cases are adapted from [PR #11421](https://github.com/Niko1221/Strata/pull/11421).
The RAM tier is the unified cache (`unified_cache.hpp` /
`unified_session_cache.hpp`, built on `spill_common.hpp`). The SSD tier is
`SnapshotStore` (`snapshot_store.hpp` / `snapshot_index.hpp`), driven by a
Glimmer provider that frames ring payloads with identity and a checksum.
Qwen keeps its existing session format and policies.

## API

Include `strata/core/unified_cache.hpp`. Use one store per engine instance.
For example, a backend with a fixed-size index can store 32 opaque bytes as follows.

```cpp
struct Index { int tokens; };
strata::core::UnifiedCache<Index> cache(4096);
bool saved = cache.put(17, sizeof(Index), 32, [](Index& i, uint8_t* dst) {
    i.tokens = 12;
    std::fill_n(dst, 32, uint8_t{42});
    return true;
});
auto snapshot = cache.get(17);
cache.erase(17);
// snapshot remains valid on a hit. Its bytes stay charged until release.
```

| Member | Contract |
| --- | --- |
| UnifiedCache(ram_bytes, admit) | Optional host-memory probe checks the requested allocation after each eviction. |
| enable_disk(root, bytes, error) | Open a private session directory once. Failure leaves RAM available. |
| put(key, metadata_bytes, payload_bytes, capture) | Reserve space, then let the engine fill one buffer. Include heap allocations in the index estimate. A false callback rejects the candidate. Other keys may already have been evicted. Replacement needs room for both versions. |
| visit(visitor) | Inspect keys and immutable metadata from newest to oldest. Return false to stop. No disk read. |
| get(key) | Return a read-only handle or an empty handle. A disk hit needs sufficient RAM. |
| erase(key) | Remove lookup visibility after draining the writer. Existing handles retain their data. |
| flush() | Wait for the pending backup. Failed backups leave RAM intact. |
| resident(), disk_bytes(), size(), evictions() | Report charged snapshot bytes, disk bytes including reservations, indexed objects and evictions. |

## Measured on RTX 5070 Ti (candidate fa1619a5e)

Same synthetic sequence as the old PR: warmup (step 19, 64), A (7, 2048),
B (11, 2048), side (17, 16), then A plus its eight output IDs and
[1222, 1234]. Off: `--conversation-cache-mib 0`; RAM: `4096`;
Disk: RAM `152` + `--conversation-cache-dir` + disk `4096`. Final turn,
three fresh processes per mode; TTFT from submission to first `T`,
prompt/decode from `DONE`.

| Mode | Reused tokens | TTFT | Prompt | Decode |
| --- | ---: | --- | ---: | ---: |
| Off | 1 | 614.33 / 615.66 / 616.01 | 613.7 / 615.1 / 615.4 | 74.5 / 74.7 / 74.7 |
| RAM | 2055 | 39.84 / 39.58 / 39.88 | 25.1 / 25.0 / 25.1 | 72.4 / 72.5 / 72.3 |
| Disk | 2055 | 228.45 / 228.52 / 253.29 | 24.8 / 24.7 / 24.8 | 71.9 / 72.0 / 72.0 |

Final output IDs were `[1499, 1506, 1513, 1520, 1527, 1534, 222, 1548]`
in all nine runs (greedy, DFlash on). Disk restore reads go through
`SnapshotStore`; the OS page cache may serve them. Functional smoke
observations with synthetic IDs, no cold-device or throughput claim.

Serialize operations on the serve thread. Callbacks must not reenter. Handles
can outlive the store. RAM accounting covers declared metadata and payloads,
excluding allocator overhead, list nodes and operating system buffers.

The pilot uses a contiguous backend-defined payload. It writes a backup on
admission when SSD is enabled. The writer holds the same bytes as the RAM
entry. At most one write runs at once. The next mutation can wait for it.
Disk reads are synchronous. RAM pressure releases the oldest available
payload first. Its index stays searchable if backed by disk. A size or checksum
mismatch invalidates the entry. Checksums live in memory. Restart discards
session files. Use a dedicated, private directory because snapshots contain
conversation data. There is no cross-process sharing or persistent codec yet.

## Shared session policy

`strata/core/unified_session_cache.hpp` provides an optional
`UnifiedSessionCache<Descriptor, Request>` over the opaque store. Register
five callbacks once at construction. The descriptor holds fixed-size backend
metadata and the request is borrowed only during a synchronous lookup.

| Callback | Backend responsibility |
| --- | --- |
| live() | Return a borrowed token sequence and its descriptor, or null IDs for invalid state. |
| match(view, request) | Return the number of safe reusable tokens, zero for incompatible entries. |
| measure(view) | Return the exact number of payload bytes required. |
| capture(view, dst) | Fill the reserved bytes and return true on success. |
| restore(view, src) | Restore the selected state before returning. |

The engine calls `park()` before overwriting the current state or
`resume(request)` before matching a new prompt. The session layer owns the
index, duplicate checks, ranking, branch retention and the incoming handle
throughout a swap. Callbacks must outlive their registration and are only
invoked on the calling thread. The background writer never touches live
state. The Glimmer registration is in `glimmer_session_cache.cuh`.

The backend determines which tokens are safe to reuse. Neither shared
header imports a device runtime or knows a model's KV layout.

## Glimmer

For single-GPU CUDA serve with one slot and elastic mode off, append
`--conversation-cache-mib 4096` for RAM. Add
`--conversation-cache-dir /path/to/private/cache --conversation-cache-disk-mib 16384`
for SSD. The host free-memory floor defaults to 2560 MiB and can be set with
`--conversation-cache-min-free-mib`. Both tiers default off. The pilot skips
conversations under 1024 tokens and requires a gain of at least 1024 tokens
over the live prefix. Glimmer checks image boundaries, window validity and
draft state. Only Glimmer touches device memory.

## Qwen migration

1. Keep `ConversationCache` as the public facade. Replay recorded request
   sequences through both matchers without restoring from the new path.
   Compare selected serial, matched length, image identity, steering mode
   and checkpoint. Keep GDSF and cost decisions in the facade initially.
2. Before moving RAM ownership, extend the common contract to support
   immutable segments with shared allocation charges. Qwen checkpoint
   copy-on-write buffers must be counted once. Flattening them on every
   park would duplicate memory. Preserve transactional publication under
   allocation failure and test the restore pin during eviction.
3. Supply a streaming codec using the existing conversation file reader
   and writer. Gate cutover on parity for model fingerprints, read limits,
   persistent and peer namespaces, disk free-space floors and cancellation.
   Keep the existing path selectable until these pass.
4. Compare greedy output, resumed tokens, peak host RAM, disk bytes written
   and p50/p95 turn latency on identical alternating conversations. Agree on
   performance thresholds before changing defaults. Roll back by selecting
   the existing facade implementation.

## NemoChonk integration

Keep the current RAM path in `ncx_serve.inc` until the common store is ready.
Do not introduce an NCX disk manager, writer, quota or file namespace.

1. Use an engine-owned index for token IDs, image signatures, prompt length
   and available checkpoint positions. Preserve longest-prefix selection and
   supersession of earlier thinking turns in NCX.
2. Adapt `ncx_park_need_bytes` to charge index allocations and the complete
   payload before `ncx_park_save`. Write DSA KV rows, recurrent checkpoints,
   previous hidden state and MTP ring data directly into reserved storage.
   Record offsets and ring coordinates. Avoid an intermediate second copy.
3. Validate model identity, KV layout, checkpoint bounds and MTP dimensions
   before `ncx_park_restore`. Keep the handle pinned through the final copy.
   Fall back to prefill on a miss or incompatible layout.
4. Test text, images, partial checkpoint hits, MTP wraparound, low memory
   and corrupt files. Compare outputs with the existing NCX RAM path.
   Switch one backend at a time and keep the old path for rollback.

## Validation

Configure the engine with `-DSTRATA_BUILD_CONVERSATION_TESTS=ON`.
Build and run `unified_cache_test`, `conversation_cache_test`,
`conversation_cache_publication_test` and `conversation_spill_test`.
On a CUDA host run the Glimmer unit suite including `test_conversation_cache`.
It compares greedy output for RAM and forced SSD reloads against uninterrupted
generation and exercises image prompts, wrapped rings and constrained RAM.
