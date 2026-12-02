#pragma once
// include/strata/core/conversation_archive.hpp - a session archive as a DIRECTORY of content-addressed segments (#7648).
//
// The v1 file is one buffer: growing it rewrites all of it, and two archives that share a prefix share nothing on disk.
// A directory archive splits the same image into fixed-size segments named by their content, and its manifest lists
// which segments make the image.  Two consequences, both measured by the test:
//
//   - EXTENDING an archive writes only the segments past the old tail; the ones it shares with its base are hard links
//     (the same bytes, one copy on disk), so a 277K-token conversation whose next turn adds 400 tokens writes the
//     changed 1 MiB segments and links the rest instead of rewriting 5 GB;
//   - an archive whose base is deleted still reads: a segment is referenced by its own name, not through the base.
//
// The manifest is a text file (one line per field and per segment list) so a reviewer can read it.  Opt-in: nothing
// writes or reads one unless the caller asks (STRATA_SESSION_ARCHIVE=1 gates the reader, like the delta's).

#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/conversation_file.hpp"

namespace strata::core {

/// STRATA_SESSION_ARCHIVE=1 enables reading an archive directory (writing is the caller's explicit choice).
bool session_archive_enabled();

/// The segment size: 1 MiB.  Bigger segments amortize the per-segment cost and make an extension of one turn cheaper;
/// smaller ones share more bytes between versions.  A segment is a byte range of one part, so an extension shares every
/// segment its base held WHOLE: an archive whose depth sits on a segment boundary (the engine page-aligns its depths)
/// shares all of it up to its tail, and a depth that cuts a segment in half costs that one segment on both sides.
inline constexpr size_t session_archive_block_bytes = size_t(1) << 20;

struct ArchiveWriteStats {
    size_t written = 0;    ///< bytes this call wrote to disk
    size_t linked = 0;     ///< bytes that came from the base directory (hard link or copy)
    size_t segments = 0;   ///< segments the manifest references
};

/// Write `image` as a directory archive at `path`.  When `base_dir` names an existing archive, every segment whose
/// bytes already exist there is linked instead of written - that is the incremental part.  The directory is replaced:
/// a failed write leaves the previous one in place.
bool session_archive_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                           const std::string& base_dir, ArchiveWriteStats& stats, std::string& error);

/// Read the archive at `path` back into an image equal to the one written.
bool session_archive_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& out, size_t& bytes,
                          std::string& error, const SessionReadLimits& limits);

}   // namespace strata::core