# Unified session cache pilot (#11744)

Glimmer uses the native `HostSlotCache` from main for `--slot-cache-mib`
alone. USCE plugs into the same text and multimodal request paths. It owns
the session budget when enabled. The read-only prefix query leaves device
state unchanged. The multimodal prepare step can restore a parked session.

The swap accounting and picture regression tests build on work by
erkineren and TobbyTravel in [#11421](https://github.com/Niko1221/Strata/pull/11421).
The incoming handle remains charged while parking the outgoing conversation.
The Glimmer adapter in #11787 builds on the shared cache introduced by #11616.

The SSD tier uses beforetheflood's `SnapshotStore` and `BackgroundWriter`
from [#12190](https://github.com/Niko1221/Strata/pull/12190). The session
layer checks that a serial is still indexed using `find(serial)`.
Only SnapshotStore owns files, reservations and disk eviction.
UCE encodes opaque payloads and descriptor words in `session_snapshots.hpp`. Qwen keeps its existing cache implementation.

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
| on_capture(publish) | Optionally share a charged handle with an external store. It returns callbacks to check, consume and release the copy. |
| put(key, metadata_bytes, payload_bytes, capture) | Reserve space, then let the engine fill one buffer. Include heap allocations in the index estimate. A false callback rejects the candidate. Other keys may already have been evicted. Replacement needs room for both versions. |
| visit(visitor) | Inspect keys and immutable metadata from newest to oldest. Return false to stop. No disk read. |
| get(key) | Return a read-only handle or an empty handle. A disk hit needs sufficient RAM. |
| erase(key) | Release the external copy and remove lookup visibility. Existing handles retain their data. |
| refresh() | After publication, discard stale references. Keep resident data even if publication failed. |
| resident(), size(), evictions() | Report charged RAM bytes, indexed objects and evictions. |

## Historical measurements on RTX 5070 Ti (fa1619a5e)

These runs predate the switch to the shared writer.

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

The temporary pilot path submits one immutable RAM payload to BackgroundWriter at a time.
Before the next park or resume it drains the writer and refreshes the index.
Shutdown drains the writer before closing the private namespace. A failed
write leaves the RAM entry usable. A demoted entry stays searchable while
SnapshotStore holds its serial. A transient read into RAM consumes that serial.

If the payload does not fit in RAM but the descriptor does,
UCE can park it directly on SSD. This requires both cache tiers and a file
system that supports preallocation. The serving thread reserves the file,
captures into a shared mapping and flushes it before publication. Look for
`parked directly on SSD` in the engine log. This can delay a session switch.
If the payload still does not fit on restore, a read-only mapping keeps the
file pinned through the copy. The OS may use RAM for file pages. If even the
descriptor cannot fit, UCE skips parking.

For both read paths, UCE checks the identity,
token count, ring coordinates and payload size against the selected entry,
then verifies the payload checksum stored in the file. SnapshotStore checks
the token IDs before restore. Invalid snapshots fall back to prefill.
Use a private directory. Snapshots contain conversation data.

## Keeping conversations across restarts

Use these engine arguments with NCX (C++20) or single-GPU CUDA Glimmer
in line-protocol serve mode. Choose a directory reserved for this model.

```sh
--conversation-cache-mib 8192 --conversation-spill-dir /private/cache \
--conversation-spill-mib 8192 --conversation-spill-persist
```

As in Qwen, `--conversation-spill-persist` takes no value. Omit it for
temporary storage. A second process that cannot take the same directory
lock gets temporary storage. The two processes do not share a live index.
With spill options set, the directory can be inferred for a pack under `<data>/packs/<tag>`.
An explicit `--conversation-spill-mib 0` turns the SSD tier off. The default
cap is the smaller of 32 GiB and a quarter of free space. The tier respects
`--session-min-free-mib` (4096 by default) and needs at least 64 MiB.

With persistence enabled, `--conversation-spill-idle-s N` defaults to 20.
After each idle interval the engine tries to save the live conversation
first, then missing parked conversations, one write per interval. Zero
disables idle writes. QUIT or EOF still starts a final flush. The engine
stops starting writes after 12 seconds. An in-flight write can run longer.
The spill cost check can skip a conversation that is cheaper to prefill.
Both temporary and persistent storage support direct SSD capture when
the KV payload exceeds the RAM budget. The older `--conversation-cache-dir` and
`--conversation-cache-disk-mib` pair still selects the temporary pilot
path when used alone.

USCE snapshots use `format-22/fp-<fingerprint>`. The checksum changed, so
sessions saved in format 21 need a fresh prefill. SnapshotStore can clean
unused folders for other models. Model identity samples the size and first
and last MiB of each input in role order. The configuration includes the
engine version reported by `--version`. Changing that version prevents
reuse of old sessions. Snapshots written before version checking also
require a fresh prefill. Replace the cache directory if
you modify weights in place without changing those samples. At startup
the engine validates descriptors and rebuilds the searchable index within
the RAM budget. It checks KV bytes before use. Reads retain persistent
entries. The monitor reads the same SSD startup, write and read messages
as Qwen.

Image matching belongs to each engine. NCX checks image hashes and sizes
at checkpoint boundaries. Glimmer matches expanded image IDs and clamps
the prefix at image boundaries. Both save a conversation containing images
as a whole. An unrelated prompt containing the same picture can still
need vision encoding. Glimmer's separate image cache is unchanged.

## Shared session policy

`strata/core/unified_session_cache.hpp` provides an optional
`UnifiedSessionCache<Descriptor, Request>` over the opaque store. The constructor
registers the default `session` callbacks. For managed storage it takes
`SessionCacheOptions`, the model identity and the callbacks. The default
host RAM probe can be overridden in tests.

Use `register_type(name, callbacks)` for another matching policy with the
same descriptor and request types. Each name has its own keys and slot
limit. All names share the RAM and SSD budgets. Register a persistent type
under the same name on restart to load its index.

| Callback | Backend responsibility |
| --- | --- |
| key(view) | Supply extra identity words and a stable disk tag. The cache already compares the full ID sequence for duplicates. |
| match(view, request) | Return the safe prefix length, or zero for a miss. For exact matches require full equality. |
| size(view) | Report payload bytes, extra metadata bytes and the storage layout. |
| capture(view, dst) | Fill the reserved bytes and return true on success. |
| restore(view, src) | Restore the selected state using the matched length. |
| supersedes(newer, older) | Optionally identify older entries that can be retired. |
| archive(stream, ids, state) | Encode or validate the descriptor. Required only for persistence so startup can rebuild the index without restoring device state. |

Call `put(live)` before overwriting live state or `get(request, live)` to
look up a session and handle the swap. A live view borrows the IDs and
descriptor for the call. Null IDs indicate invalid state. Engines that
need to inspect a candidate first can split lookup into `select` and
`commit`. Named entries use `put(name, view)` and `get(name, request)`.
Named reads retain their entries and do not park a live session.

The cache owns duplicate checks, ranking and the incoming handle during a
swap. Backend callbacks run on the calling thread. The background writer
never touches live state. See `glimmer_cache_adapter.cuh` and
`ncx_cache_adapter.cuh` for the two session registrations.

## Glimmer

For an existing `--slot-cache-mib N` configuration, adding
`--conversation-spill-dir DIR` in serve mode gives USCE the same RAM budget.
An explicit `--conversation-cache-mib` takes precedence for USCE.
When USCE is inactive the native slot cache keeps its configured budget.
The INFO line reports the active values. A model path alone never enables spill.

For single-GPU CUDA serve with one slot and elastic mode off, append
`--conversation-cache-mib 4096` for RAM. Add
`--conversation-cache-dir /path/to/private/cache --conversation-cache-disk-mib 16384`
for SSD. The host free-memory floor defaults to 2560 MiB and can be set with
`--conversation-cache-min-free-mib`. The temporary pilot skips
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

On C++20 builds keep prefix caching on and set a positive RAM budget,
for example `--conversation-cache-mib 4096`. The slot count and minimum
token count apply to RAM parking. A checkpoint wins when it matches
more tokens than the live checkpoint and its pictures match.

NCX stores DSA KV rows followed by the GDP data for each checkpoint in
one buffer. When NCX parks a session on SSD, that data can leave RAM.
The index keeps token IDs, image signatures, previous hidden states and
the MTP ring in RAM. On restore, NCX loads GDP data for checkpoints up to
and including the selected one. For mapped files, NCX lets the OS reclaim
each DSA layer after its GPU transfers finish.

Before changing defaults, compare text and image outputs, partial checkpoint
hits and MTP wraparound against the original RAM path on hardware.

## Validation

Configure the engine with `-DSTRATA_BUILD_CONVERSATION_TESTS=ON`.
Build and run `unified_cache_test`, `snapshot_provider_test`, `conversation_cache_test`,
`conversation_cache_publication_test` and `conversation_spill_test`.
To check direct SSD capture and mapped restore alone, run
`ctest --test-dir <build> -R '^direct_sessions$' --output-on-failure`.
This runs the same CPU cases as `unified_cache_test`, including a simulated
217,000-token session with a 5 MiB payload and a 4 MiB RAM cache.
On a CUDA host run the Glimmer unit suite including `test_conversation_cache`.
It compares greedy output for RAM and forced SSD reloads against uninterrupted
generation and exercises image prompts, wrapped rings and constrained RAM.

### Historical Glimmer text restore on December 29, 2026

The test checkout was `9dc357b0e034a2263dbde20a58ba747746a72340` on RHEL 8.10
with a GeForce RTX 5070 Ti (16 GB). Its Glimmer and shared cache sources
match `f9dd13e28411de6d1ec50e723a5af227b698e450`. All 23 Glimmer CUDA unit
tests passed, including `test_conversation_cache`.

Run each configuration in a fresh process. Set RAM to 4096 MiB for the
first run. For the second, set RAM to 152 MiB and append
`--conversation-cache-dir DIR --conversation-cache-disk-mib 4096` with an
empty private directory.

```sh
strata-glimmer --serve --model Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --ctx 8192 --parallel 1 \
  --kv auto --conversation-cache-mib "$RAM"
```

After `READY`, send `GEN 2 cache_prompt=1 temperature=0 IDS` four times.
Use comma-separated IDs given by `base + (i % 1024)` starting at zero.
Use (base, length) pairs (3000, 2048), (6000, 2048), (9000, 16) and
(3000, 2048). Append `42,43` to the final request. Wait for `DONE` and
800 ms between requests. Send `QUIT` at the end.

Both runs reported `RESUME 2048` and returned tokens `2946,40` on the
last request. The second run created a 151,076,940-byte session file.
This checks text restore with a warm filesystem cache. Physical disk reads,
real images and ABBA performance were not measured in this run.

### NCX text restore on the same checkout and GPU

Use the same ID formula, wait times and SSD arguments as above. Start a
fresh process for each row. Only the 4096 MiB runs omit the SSD arguments.

```sh
ncx serve --model NemoChonk-Nano-95B-A7B-Ultra.strata --ctx 4096 \
  --kv bf16 --no-mtp --max-ckpts 1 --conversation-cache-slots 4 \
  --conversation-cache-min-tokens 1024 --conversation-cache-mib "$RAM"
```

Each base supplies 2048 IDs. Append the suffix only to the final request.
Use `GEN 1 temperature=0 IDS` for the first row and
`GEN 2 cache_prompt=1 temperature=0 IDS` for the other rows.

| RAM (MiB) | Bases in order | Suffix | Final resume | Output IDs |
| --- | --- | --- | --- | --- |
| 4096 and 64 | 3000, 6000, 9000, 3000 | 42,43 | 2048 | 1058 |
| 4096 and 128 | 3000, 6000, 9000, 3000 | 42,43 | 0 | 1058,1032 |
| 40 | 3000, 6000, 3000 | 3000,3001,42 | 2049 | 1010,4321 |

In the second row the saved checkpoint included the first generated token,
3000. The new suffix began with 42, so NCX ran prefill on the full prompt again.
In the last row the suffix included both generated IDs. The log showed
direct SSD capture and restore of 2049 tokens. All five processes exited
with code zero. These cases did not cover MTP or cross-process restore.
