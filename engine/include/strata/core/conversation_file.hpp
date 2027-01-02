// On-disk persistence of a conversation's state (SavedConversation): one file holding the running state, the
// checkpoints the caller passes (the engine passes only the deepest one), every QSA layer's authoritative K/V and
// the draft layer's K/V.  Pure host code: no CUDA.  Formats v1 (no stage section) and v3 (a layer split) and the
// fail-closed read order are in docs/DETAILS.md (Session files).
//
// Both are little-endian, with fixed-width integers and IEEE-754 floats; a big-endian build is refused at
// compile time.  The hashes detect accidental corruption; they do not authenticate a file: restore trusted files only.
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// What the file is bound to: the model files it was computed with, and the engine settings that change what the
// saved bytes mean.  A read with any other identity is refused before the payload is parsed.
struct SessionFileIdentity {
    uint64_t model = 0, config = 0;
};

// The complete serializable state of a SessionHasher: 4 lanes, the pending tail (bytes past
// npending are zero in a stored state), and the total of bytes hashed.
struct SessionHasherState {
    uint64_t lanes[4];
    uint8_t pending[32];
    uint8_t npending;  // 0..31
    uint64_t total;
};

// Non-cryptographic 64-bit hash with xxHash64-style rounds (NOT the standard XXH64 stream): corruption and identity
// checks, not adversarial input.  Streaming and one-shot agree.
class SessionHasher {
public:
    explicit SessionHasher(uint64_t seed = 0);
    void update(const void* data, size_t n);
    uint64_t digest() const;
    // The full streaming state, serializable for the v3 trailer's digest resume (a save
    // continues hashing from the previous trailer's stored state without re-hashing the
    // prefix).  `state()` zeroes `pending` past `npending`: two hashers that saw the same
    // bytes compare byte-exactly over the whole 32 B pending area; `restore()` replaces all
    // state (the seed carries in the lanes), so a restored hasher continues to the digest
    // an uninterrupted hasher over the same bytes would give.
    SessionHasherState state() const;
    void restore(const SessionHasherState& s);
private:
    void block(const uint8_t* p);
    uint64_t lane_[4];
    uint8_t pending_[32];
    size_t npending_ = 0;
    uint64_t total_ = 0;
};
uint64_t session_hash64(const void* data, size_t n, uint64_t seed);

// The session file v3 trailer record (fixed 128 B, closing one generation group; the layout
// in docs/DETAILS.md and the plan): a group's `committed_bytes` is the file offset of its
// trailer record, so the trailer occupies [committed_bytes, committed_bytes + 128) and the
// next group starts at committed_bytes + 128.  `digest` hashes the payload zones of all
// generations so far in physical append order (padding and trailer records skipped), seed 0;
// `chain` is the previous trailer's `self_hash` (genesis: trailer_genesis_chain).  `self_hash`
// covers every byte in use: session_hash64(record bytes [0, 120), seed 0).  The lanes/pending/
// npending/hashed_bytes fields are the SessionHasherState that continues this generation's
// digest into the next append.
struct SessionTrailer {
    uint8_t version = 3;
    uint8_t npending = 0;     // 0..31
    uint16_t reserved = 0;    // must be zero on disk
    uint64_t gen = 0;         // 1-based generation number
    uint64_t committed_bytes = 0;
    uint64_t saved_tokens = 0;
    uint64_t digest = 0;
    uint64_t chain = 0;
    uint64_t lanes[4] = {};
    uint8_t pending[32] = {};
    uint64_t hashed_bytes = 0;  // hasher total over the hashed zones (not the skipped ones)
    uint64_t self_hash = 0;
};
static_assert(sizeof(SessionTrailer) == 128, "SessionTrailer mirrors the fixed 128 B record");

// Parse one 128 B record: magic ∧ version 3 ∧ npending <= 31 ∧ reserved == 0 ∧ self_hash.
bool trailer_parse(const uint8_t* bytes, SessionTrailer& out);
// Write one record, filling the magic/reserved constants and recomputing self_hash.
void trailer_bytes(const SessionTrailer& t, uint8_t (&bytes)[128]);
// The chain start for generation 1: session_hash64 over the 16 bytes model-LE then config-LE.
uint64_t trailer_genesis_chain(const SessionFileIdentity& id);

// Session file v3 header (64 B, version 4 — the 0248 renumber of this chain's append format): bytes 0..31 are immutable - magic, version,
// header size, model, config - and the root hash at [32,40) covers ONLY that region
// (session_hash64 of bytes 0..32, seed 0).  `payload` (committed_bytes of the newest
// generation), `reserved0` (newest-trailer offset) and `reserved1` (next-group start =
// newest trailer offset + 128) are advisory: a torn in-place header update must not distrust
// the file - the trusted trailer's committed_bytes is authoritative, the header slots are a
// fast path.
struct SessionHeaderV3 {
    uint64_t payload = 0, reserved0 = 0, reserved1 = 0;
};
void header_bytes_v3(uint8_t (&h)[64], const SessionFileIdentity& id, const SessionHeaderV3& body);
bool header_parse_v3(const uint8_t* h, const SessionFileIdentity& expect, SessionHeaderV3& body, std::string& error);

// A chain-validated generation of a v3 file: its parsed trailer, the offset of the trailer
// record, and the file size it was found in.
struct SessionCheckpoint {
    SessionTrailer trailer;
    uint64_t trailer_offset = 0;
    uint64_t file_size = 0;
};

// The checkpoints of a v3 file, newest-first: header (identity-checked), then the header fast
// path (reserved0) and the append anchor (reserved1 - 128), then a byte-wise scan-back
// through the last torn window (a torn EOF puts the previous valid trailer off the 128 B grid
// at almost every cut - an aligned-only scan loses it).  A candidate must parse, and its
// committed_bytes must equal its own position (the structural rule: an inflated claim is
// rejected even when its chain arithmetic passes).  Trust: gen 1 with chain == genesis; a
// higher gen with a trusted gen-1 candidate before it whose self_hash matches its chain; or
// the newest record corroborated by a fresh header pair (reserved0 == reserved1 - 128 == its
// offset - both slots were written by the engine in its own commit).  A torn tail lands on
// the previous complete checkpoint, never a half state.  False = no trusted checkpoint (the
// caller's full-rewrite / self-heal verdict); the restore-side digest recompute stays the
// authoritative verifier.
bool session_file_checkpoints(const std::string& path, const SessionFileIdentity& id,
                              std::vector<SessionCheckpoint>& newest_first, std::string& error);

// Typed, length-delimited fields for an identity hash: each field is (tag, type, length, bytes), so two different
// field lists never give the same byte stream, and a double is hashed by its exact bits (no decimal rounding).
class SessionIdentityBuilder {
public:
    explicit SessionIdentityBuilder(uint64_t seed) : hash_(seed) {}
    void str(const std::string& tag, const std::string& value);
    void i64(const std::string& tag, int64_t value);
    void u64(const std::string& tag, uint64_t value);
    void f64(const std::string& tag, double value);
    void bytes(const std::string& tag, const void* data, size_t n);
    uint64_t digest() const { return hash_.digest(); }
private:
    void field(const std::string& tag, uint8_t type, const void* data, uint64_t n);
    SessionHasher hash_;
};

// The RESOLVED rope configuration (rope_scaling.hpp, after the CLI flags and the model file's keys met).  The cached
// K is post-RoPE, so a different rotation makes the saved K mean something else.
struct SessionRope {
    int64_t type = 0;
    double freq_base = 0, factor = 0, freq_scale = 0, orig_ctx = 0, ext_factor = 0, attn_factor = 0, beta_fast = 0,
           beta_slow = 0;
};

// Every engine setting that changes what the saved state means.  Sampling, seeds, draft tuning, the expert tier and
// the prompt-reading chunk are not here: they change what is computed next, not what the saved cells hold.
struct SessionConfig {
    std::string engine_version;     // a file is bound to one engine version
    std::string backend;            // "cuda" or "hip": no cross-backend restore
    std::string kv;                 // --kv
    int64_t max_context = 0, kv_resident = 0, mtp_window = 0;
    bool kv_rot = false;            // STRATA_KV_ROT
    SessionRope rope;
    // the control vectors as loaded: a digest of the tables the engine uploaded (every file's content x its exact
    // scale, summed), the mode, the layer range and the direction; 0 when none is loaded
    uint64_t cvec = 0;
    // the arithmetic switches that change the computed state (name, value), in a fixed order
    std::vector<std::pair<std::string, int64_t>> switches;
};
uint64_t session_config_fingerprint(const SessionConfig& config);

// One model input the engine loaded and the role it plays ("native shard 1", "expert blk.3.ffn_up", ...).  The role,
// not the path, enters the fingerprint, so a moved model folder still matches.  Every (role, file) pair counts: one
// file in two roles is two entries (its bytes are read once).  `optional`: a missing file is recorded as absent
// instead of failing (a pack without experts.bin).
struct SessionModelFile {
    std::string role, path;
    bool optional = false;
};
// Sampled fingerprint of the model inputs: role, size, first and last MiB of each entry, in the given order (a file
// listed under several roles is read once).  Paths are UTF-8 (wide APIs on Windows; invalid UTF-8 is refused).  An
// edit in the middle of a file that keeps its size is NOT detected: model files must not change while sessions saved
// with them are kept.  `beat` (optional) is called after each distinct file is read.
bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat = {});

// What the engine loaded, as its loaders resolved it (generate.cpp fills it).  `experts`: (role, file) of the expert
// source - the pack's experts.bin, or every expert tensor read from a GGUF in place, per layer and role, as
// native_experts.txt resolved it (ExpertSource::model_inputs).
struct SessionInputs {
    std::vector<std::string> native_shards, native_dense, native_head;
    std::string embedding, ple, pack, mtp;
    std::vector<std::pair<std::string, std::string>> experts;
};
// The fingerprint's list: every role with its file, none merged (a path in two roles is two entries).
std::vector<SessionModelFile> session_model_inputs(const SessionInputs& inputs);
// The drafter's files, exactly as their loaders resolved them (mtp.cpp, metal window.cpp) - never a pack layout the
// folder does not have.  `mtp` names a GGUF file: that GGUF.  It names a directory holding dense.bin or experts.bin:
// those with dense.txt.  A directory without either is an rt directory (tools/mtp_rt.py): the Metal engine reads the
// draft layer from the GGUF beside it - `mtp_gguf` if set (STRATA_METAL_MTP_GGUF), else <parent of mtp>/mtp-q2_0.gguf,
// the same path window.cpp opens.  A pack folder without any weights contributes no entry: nothing is opened for it,
// and a missing required file must not kill the fingerprint.  `draft_vocab` (--mtp-draft-vocab) when given; else
// <mtp>/draft_vocab.bin only when it exists (the draft head's token subset).  `mtp` empty (a cleared drafter, e.g.
// --draft dflash2 --draft-fallback none): no entry at all.
std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab = {},
                                                     const std::string& mtp_gguf = {});

// Why a session file operation failed, for the caller's answer (the server maps it to an HTTP status):
//   invalid   refused: not a session file, corrupt, another model or configuration, over this engine's limits, a
//             link, nothing to save (400; nothing changed)
//   storage   no room on the disk: the free-space preflight, or ENOSPC / EDQUOT / EFBIG (507)
//   memory    the RAM preflight refused it, or an allocation failed (503)
//   io        any other failure: permissions, read/write/flush/rename errors, a missing folder (500)
enum class SessionError { none, invalid, storage, memory, io };
const char* session_error_name(SessionError e);
struct SessionStatus {
    SessionError error = SessionError::none;
    // write: the new file has replaced `path` (the rename happened).  Together with a failure: the file's bytes are
    // complete and flushed, but the folder flush after the rename failed, so the new name may not survive a power loss
    bool published = false;
    // write (POSIX): this filesystem cannot flush a folder (fsync EINVAL); the save succeeded without that flush
    bool dir_flush_unsupported = false;
};

// Progress of a file transfer: (bytes done, bytes in the file).  A write reports once when its temporary file is
// created (0) and after every block it hands to the OS (16 MiB, or less for the last one: a small file reports too);
// a read reports after every block it reads (16 MiB, or what is left; the first one, which holds the header, too).
// Each report follows a completed transfer of at most 16 MiB: no step between two reports moves more.
using SessionProgress = std::function<void(uint64_t done, uint64_t total)>;
// A step that does not stream - one call that blocks until it is done, over far more than 16 MiB or on the OS's
// schedule (flushing the file, the rename and folder flush) - is announced before it starts, with the bytes it
// concerns.  The engine turns this into an explicit, bounded allowance (session_phase_limit_s) for its watchdog and
// for the server; when the allowance runs out the step is stuck.
using SessionPhase = std::function<void(const char* phase, uint64_t bytes)>;
// The longest a non-streaming step over `bytes` may take before both sides call it stuck: 60 s plus one second per
// 4 MiB (a slow disk or network folder at 4 MiB/s), at most an hour.  1.2 GB: 345 s.
int64_t session_phase_limit_s(uint64_t bytes);

// Optional knobs of a write.
struct SessionWriteOptions {
    // the free-space PREFLIGHT: refused when the disk has less than the new file plus this many bytes free before the
    // write starts.  Not a reservation: other writers can take the space afterwards.
    uint64_t min_free_bytes = 0;
    bool durable = true;            // flush the file before the rename and (POSIX) the folder after it
    SessionProgress progress;      // called on the caller's thread; during a pipelined write a report follows real
                                   // movement and may lag the bytes already handed off by at most the blocks in flight
    // "flush" (the file's flush, `bytes` = the file) and "publish" (rename and folder flush), before each starts
    SessionPhase phase;
    // tests: return an errno value to make a step fail ("write", "file_flush", "writer_thread", "rename",
    // "dir_flush"), 0 to go on; "writer_thread" forces the synchronous draining fallback
    std::function<int(const char* step)> fault;
#if defined(STRATA_Q4_LITE)
    // tests: replaces the free-space query of the preflight (false: the query failed)
    std::function<bool(const std::string& path, uint64_t& available)> free_space;
#endif
    // write format v3 (the append-log layout: header + generation group + 128 B trailer) instead of v2.
    // Reading auto-detects by header version; this only chooses what a full write emits.
    bool use_v3 = false;
    // tests only: one call per FULL block written to the OS by the write path; `byte_end` is the file bytes
    // written so far and (begin_ns, end_ns) are steady_clock nanoseconds bracketing the block's write_all.
    // Called on the writer thread - or the caller's thread when the writer could not start.
    std::function<void(uint64_t byte_end, uint64_t begin_ns, uint64_t end_ns)> block_span;
};

#if defined(STRATA_Q4_LITE)
// The preflight of `options.min_free_bytes` (0: no check, true): the disk holding `path` has `need` bytes plus the
// reserve free.  False (with `error`, and the reason in `*kind`) when it has not or cannot be read.  `*available`: what was read.
// `freed`: bytes the caller deletes before it writes, counted as free.
bool session_space_ok(const std::string& path, uint64_t need, const SessionWriteOptions& options, std::string& error,
                      SessionError* kind = nullptr, uint64_t* available = nullptr, uint64_t freed = 0);
#endif

// Writes a temporary file beside `path` (a unique hidden name, created exclusively: never an existing file or link;
// mode 0600 on POSIX), flushes it, renames it over `path` and, on POSIX, flushes the folder (Windows has no folder
// flush: the rename is MoveFileExW with MOVEFILE_WRITE_THROUGH).  A failure BEFORE the rename keeps an existing file
// at `path` and removes only this call's own temporary file.  A failure of the folder flush AFTER the rename returns
// false with `status->published`: the new file is at `path` (the old one is gone), its directory entry may not
// survive a power loss.  A filesystem that cannot flush a folder (EINVAL) is not a failure; `status` says so.
bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options = {},
                        SessionStatus* status = nullptr);

// One K/V layer read straight from where it lives (device or pinned host pool) into the file's staging buffer,
// without a full host copy first.  `read(part, offset, dst, n)` copies bytes [offset, offset+n) of part
// 0..4 = k, v, k_scale, v_scale, pooled; after a failed read `error()` (optional) says why.  The file bytes are
// identical to writing a captured ConversationKv.
struct SessionKvSource {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    // v3 framing: the engine's pooled-row block size (idx_block).  0 = unknown (e.g. a captured
    // image): the file then records 0 and append is refused for that layer (the committed pooled
    // prefix is not append-trusted without it).
    int64_t idx_block = 0;
    std::array<size_t, 5> sizes{};
    std::function<bool(size_t part, size_t offset, void* dst, size_t n)> read;
    std::function<std::string()> error;
};
// `meta` carries everything but the K/V (meta.kv must be empty); `kv` supplies the layers in order.
bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

// A multi-GPU (format-v3) save: `meta.stage_images` holds the later stages, and `kv_stages` supplies the K/V for
// each stage in order - kv_stages[0] for stage 0, kv_stages[k+1] for meta.stage_images[k].  Its length must equal
// meta.stage_images.size() + 1; a mismatch is refused rather than silently truncating a stage.  Each meta.kv and
// meta.stage_images[k].kv must be empty (the K/V comes only from kv_stages).
bool session_file_write(const std::string& path, const SavedConversation& meta,
                        const std::vector<std::vector<SessionKvSource>>& kv_stages,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);
// The save-side gate of the append path (spec §Commit discipline): the validator's newest
// chain-valid checkpoint, its trailer's stored hasher state restored and SELF-VERIFIED (it must
// reproduce the stored digest), and the newest generation's framing read through the chain walk
// (mutable blocks only - the segment bytes are seeked over, never read): the record counts of
// ids/imgs/stage parts and, per K/V layer part, the committed byte boundary the next group must
// append at or above (whole cells rounded to the page size, whole completed pooled rows, the
// draft layer's -1).  A boundary that cannot be recomputed (pooled rows written without a known
// idx_block, a non-cell-proportional part) refuses the append: the caller full-rewrites.  So does
// any file with bytes past its newest trailer (the EOF rule: a torn tail is rewritten in full
// before appending again).  False = append declined for any reason (the caller's full-rewrite
// verdict); the file is never touched.
struct SessionReadLimits;  // declared with the read path below; the append plan takes the runtime's bounds too

// One later stage: everything a chain-framing preamble records about it and everything an append must keep
// identical.  This is the surviving shape of the split-era stage table (adjudicate-split-overlap-0248): the
// engine-side split capture now rides #11316's staged format (SavedConversation::stage_images over
// SessionReadLimits::stage_limits), but a chain file a split-era writer produced still carries its stage table
// in the preamble, and session_file_append_plan hands that table to an append unchanged.
struct SessionStageGeom {
    int64_t layer_lo = 0, layer_hi = 0;   // the stage's own layer range
    int64_t qsa_alloc = 0, gdn_alloc = 0; // its session carve sizes
    bool draft = false;                   // its K/V group ends with the draft layer's source
    bool operator==(const SessionStageGeom&) const = default;
};

struct SessionAppendPlan {
    SessionCheckpoint checkpoint;                      // the newest candidate the framing walk verified
    SessionHasher hasher;                              // resumed from the checkpoint trailer's state
    uint64_t group_start = 0;                          // checkpoint.trailer_offset + 128: where the new group starts
    uint64_t prev_ids = 0, prev_imgs = 0;              // the newest generation's live record counts
    std::vector<std::array<uint64_t, 2>> prev_parts;  // per stage part (stage order): its ids/imgs counts
    std::vector<SessionStageGeom> stage_table;         // the file's stage table: an append never changes it
    std::array<int64_t, 18> geometry{};                // the file's model geometry and layer carve
    int64_t layer_lo = 0, layer_hi = 0;
    struct LayerGeom {  // per layer: the append may grow the carve, never change or shrink it
        int64_t format = 0, cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0,
                idx_block = 0;
    };
    std::vector<LayerGeom> prev_geom;
    std::vector<std::array<uint64_t, 5>> prev_bounds;  // per layer, per part: bytes already committed (the window's `from`)
};
bool session_file_append_plan(const std::string& path, const SessionFileIdentity& id, SessionAppendPlan& plan,
                              std::string& error, const SessionReadLimits& limits);

// Appends one generation group to an existing v3 session file - no temp file, no rename, ever.
// The gate re-anchors `plan` against the file (review finding M2: the validator scan runs
// unconditionally - trust, max-gen, stale-header self-heal - and the 128 B record AT the plan's
// offset must parse, be the newest validated checkpoint, and self-verify its resume state; the
// trailer's self_hash pins every byte of the checkpoint the plan was derived from, so a stale or
// foreign plan is refused before any write - `append_verify` seam, refusal leaves the file
// byte-identical), anchors the header fast pair at the new group's start (`append_anchor`,
// degrading, never fatal), streams the group (mutable block fresh, ids/imgs and K/V parts
// suffix-only from the plan's boundaries: `append_write` seam), pads it, and writes the 128 B
// trailer continuing the digest chain (`trailer_write`, then the commit fsync `trailer_flush`).
// Only after that commit is durable does the header advance to the new generation (`header_update`
// seam - non-fatal: a stale fast pair self-heals at the next save's anchor).  `bytes` reports the
// appended delta.
// A failure at any fatal seam leaves the file torn or whole; the previous checkpoint always
// stands (the reader cascades to it, the next `session_file_append_plan` declines until a full
// rewrite heals it).
bool session_file_append(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                         const SessionFileIdentity& id, const SessionAppendPlan& plan, size_t& bytes, std::string& error,
                         const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

// The engine's append-vs-full-rewrite decision, as a pure function (unit-testable apart from any device).
// `plan` non-null = session_file_append_plan succeeded on this file (a null plan already covers v2 files,
// torn tails, damaged chains and foreign files - every case the plan refused).  `live` = the K/V sources
// about to be written: same per-layer format/heads/head_dim/page_size/idx_dim/idx_block as the file's,
// `cells`/`pooled_rows` free to grow.  `kv_first_dirty` = the session's immutability watermark
// (SessionState::kv_first_dirty; INT64_MAX = nothing has rewritten a pool row since): eligible iff its
// whole-page prefix reaches the checkpoint's whole-page committed prefix (saved_tokens rounded down - the
// format re-emits the shared partial page every generation) - the same comparison SessionState::kv_append_ok
// makes, kept here so this decision needs no session-state header.  Metal stance (spike S2 R6): Metal's
// window_checkpoint_* paths bypass QsaState pool writes entirely, so a Metal build disables the append
// path in the engine; a session nothing ever bumped stays eligible exactly because nothing rewrote its
// pool rows - the watermark stays INT64_MAX on its own.
enum class SessionSaveChoice : uint8_t { full_rewrite, append };
SessionSaveChoice session_save_gate(const SessionAppendPlan* plan, const std::vector<SessionKvSource>& live,
                                    int64_t kv_first_dirty, int64_t page, std::string& why);

// The checkpoints worth a disk write: the deepest one (the next turn's resume point when the live tail was
// rewritten).  Earlier checkpoints only serve edits further back and cost ~118 MB each at this geometry.
std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain);
// The same choice without a copy (nullptr for an empty chain).
const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain);

// What a SAVE copies into RAM besides what the engine already holds, for its RAM preflight.
struct SessionSaveLive {
    uint64_t state_bytes = 0;   // the live running state (gdn + ple + every owned QSA layer's tail, dead, block_pos)
    uint64_t tokens = 0, images = 0;
    uint64_t kv_layers = 0;     // K/V sources (owned QSA layers + the draft)
};
// The peak, with saturating arithmetic: two copies of the deepest checkpoint (the list handed to the capture and the
// one inside the captured image), the copied live state with its token and image lists, the K/V source directory,
// the 16 MiB write buffer and 1 MiB for the small vectors.
uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live);
// The need's components (spec 2026-12-18 §3b's measurement): the four groups session_save_peak_bytes
// sums — buffers (the pipelined write pair + the small vectors), checkpoints (the deepest checkpoint's
// two copies), state (the live running state with its token and image lists), directory (the K/V source
// directory).  The total IS session_save_peak_bytes; the save's success path logs the groups, so the
// scaling (16k vs 100k+) is measured, not assumed.
struct SessionSavePeak {
    uint64_t buffers = 0, checkpoints = 0, state = 0, directory = 0, total = 0;
};
SessionSavePeak session_save_peak_components(const ConversationCheckpoint* deepest, const SessionSaveLive& live);
// The SAVE's RAM PREFLIGHT, BEFORE anything is copied: `admit` is asked for session_save_peak_bytes; only when it
// agrees is the deepest checkpoint copied into `out`.  On a refusal nothing was allocated, `out` is empty, `chain`
// and the live state are untouched and no file was opened.  Not a reservation.
bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why);

// What a read checks before it allocates.  Every count is checked against the bytes left in the payload and against
// these limits BEFORE its array is allocated; the defaults accept whatever the payload can hold.  The engine sets all
// of them from its runtime (conversation_session_read_limits), and then the file size is bounded too.
struct SessionReadLimits {
    // Per-stage bounds for a format-v3 file's later stages (stage_images).  Stage 0 is bounded by the top-level
    // fields above; each later stage k (0-based into stage_limits) is bounded by its own block here.  A stage past
    // the end of the list is bounded by the payload only.
    struct SessionStageLimits {
        std::pair<int64_t, int64_t> layer_range{};   // this stage's [lo, hi): a file with another range is refused
        std::array<uint64_t, 5> max_state_bytes{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
        std::vector<std::array<uint64_t, 5>> max_kv_bytes;   // per K/V layer this stage owns (no draft for a later stage)
    };
    uint64_t max_file_bytes = UINT64_MAX;
    uint64_t max_tokens = UINT64_MAX;       // token and image counts of the live state and of each checkpoint
    uint64_t max_checkpoints = UINT64_MAX;
    uint64_t max_kv_layers = UINT64_MAX;
    uint64_t max_stages = UINT64_MAX;       // the number of later stages (stage_images) a v3 file may hold
    // the runtime's geometry and layer range: a file with others is refused before its state arrays are read
    std::optional<std::array<int64_t, 18>> geometry;
    std::optional<std::pair<int64_t, int64_t>> layer_range;
    // the most bytes of each running-state array (gdn, ple, tails, dead, block_pos), live and per checkpoint
    std::array<uint64_t, 5> max_state_bytes{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    // per K/V layer (the QSA layers, then the draft): the most bytes of each part (k, v, k_scale, v_scale, pooled).
    // A layer past the end of the list is bounded by the payload only.
    std::vector<std::array<uint64_t, 5>> max_kv_bytes;
    // per later stage (0-based): its layer range, running-state bounds and per-K/V-layer bounds.  A stage past the
    // end of the list is bounded by the payload only.
    std::vector<SessionStageLimits> stage_limits;
    // the RAM PREFLIGHT: asked once the header and identity match and before any payload allocation, with what the
    // parse holds at its peak (session_read_peak_bytes); false refuses the file.  Not a reservation.
    std::function<bool(uint64_t need_bytes, std::string& why)> admit;
    SessionProgress progress;
};
// The 4-argument form: default (open) limits - the behavior before the gate learned the runtime's bounds.
// The engine always passes the session's own SessionReadLimits so the plan walk obeys them.
inline bool session_file_append_plan(const std::string& path, const SessionFileIdentity& id,
                                     SessionAppendPlan& plan, std::string& error) {
    return session_file_append_plan(path, id, plan, error, SessionReadLimits{});
}
// The largest file these limits admit (UINT64_MAX when one of them is open); session_file_read applies it.
uint64_t session_read_max_file_bytes(const SessionReadLimits& limits);
// What the RAM preflight is asked for a file of `file_bytes`: the parsed image (about the payload), the 16 MiB read
// buffer, and the per-allocation overhead of its arrays (a page per 16 MiB segment plus the small vectors).
uint64_t session_read_peak_bytes(uint64_t file_bytes);
// Full validation (a regular file with one link, size, header, identity, bounded parse, payload hash) before `image`
// is replaced.  The file is opened without following a symbolic link (or a reparse point) at its name, and the checks
// are made on the opened handle.  On failure `image` is unchanged and `status->error` says what kind of failure.
bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits = {},
                       SessionStatus* status = nullptr);

// The streaming entry (spec 2026-12-18-session-streaming-design.md §1): the same file, the same
// validation, the same hash — but the payload's K/V is delivered one layer at a time to `kv_layer`
// (file order, the draft row last) instead of materializing the whole image, and the one preflight
// asks the bounded peak (session_read_streaming_peak_bytes) instead of the whole file. `small`
// receives everything but the K/V (its kv stays empty), and the small parts are in place BEFORE
// the first callback fires — the callback may validate them against the runtime (the handler does,
// before the first pool write); the callback restores each layer as it lands and returning false
// aborts the stream — the image is then incomplete by contract and `small` must not be used. A
// null callback assembles the whole image instead (the parity-oracle mode). Format v3 (the append
// log — what the fleet writes with --session-save-append) streams through the same entry: the candidate cascade and the verification walk decide demotion BEFORE
// any callback fires, the bounded ask is per candidate attempt, and the verified K/V window bytes
// are re-read per layer for assembly. limits.admit is REQUIRED: a bounded path without a bounded
// gate is not bounded (a missing admit refuses rather than materializes).
// What the streaming preflight is asked for a file of `file_size`: the small parts' conservative
// bound + the largest single layer + the read buffer, CAPPED at the file's own size plus that
// buffer (the reader never holds more than the file's content + buffer; the file-independent
// worst-case bound would otherwise charge a small file more than the whole-image path).  Open
// bounds fail closed (UINT64_MAX) — the cap never rescues an open limit.
uint64_t session_read_streaming_peak_bytes(const SessionReadLimits& limits, uint64_t file_size);
bool session_file_read_streaming(const std::string& path, const SessionFileIdentity& id,
                                 SavedConversation& small,
                                 const std::function<bool(const ConversationKv&, uint64_t)>& kv_layer,
                                 size_t& bytes, std::string& error, const SessionReadLimits& limits,
                                 SessionStatus* status = nullptr);

// The folder the free-space preflight asks about for `path`, by the rules of Windows or of POSIX (exposed so both can
// be tested anywhere).  Windows: backslashes and a trailing backslash, as GetDiskFreeSpaceExW requires for a UNC
// folder (\\server\share\dir\) and gives a drive root (C:\); empty for a bare file name (the current folder).
std::string session_free_space_dir(const std::string& path, bool windows_rules);

} // namespace strata::core
