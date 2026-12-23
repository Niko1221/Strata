#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::spec::linear {

inline constexpr int max_rows = 64;
enum class Mode { off, raw, idle, mtp, df2, invalid };
enum class Source { none, mtp, df2 };

inline Mode parse(const char* s) {
    if (!s || !*s || !std::strcmp(s, "0")) return Mode::off;
    if (!std::strcmp(s, "raw")) return Mode::raw;
    if (!std::strcmp(s, "mtp_idle")) return Mode::idle;
    if (!std::strcmp(s, "mtp")) return Mode::mtp;
    if (!std::strcmp(s, "dflash2")) return Mode::df2;
    return Mode::invalid;
}

// Observe residency after loading. A fallback or a second resident pack
// would change both the memory measurement and the meaning of the run.
struct Binding {
    bool batch, mtp, df2, slot_draft, slot_df2;

    bool supports(Mode mode) const {
        if (slot_df2 && !slot_draft) return false;
        if (!batch && slot_draft) return false;
        switch (mode) {
        case Mode::raw: return !mtp && !df2 && !slot_draft;
        case Mode::idle: return batch && mtp && !df2 && !slot_draft;
        case Mode::mtp: return mtp && !df2 && !slot_df2 && (!batch || slot_draft);
        case Mode::df2: return !mtp && df2 && (!batch || slot_df2);
        default: return false;
        }
    }
};

struct Anchor {
    int slot;
    std::uint64_t generation;
    std::int64_t position;
    std::int32_t token;
};

struct Proposal {
    Source source;
    const std::int32_t* tokens;
    std::size_t available;
};

struct Rows {
    std::int32_t* data;
    int capacity;
};

struct VerifiedRows {
    const std::int32_t* input;
    const std::int32_t* target;
    int count;
};

// The scheduler owns the row buffers. A retry replaces the old decision.
// Never retain pointers across a cancelled batch step or a slot reassignment.
class Window {
public:
    Window() = default;
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    bool stage(Mode mode, Anchor at, Proposal draft, int rows, Rows input) {
        count_ = 0;
        if (at.slot < 0 || at.position < 0 || at.token < 0 || !input.data || rows < 1 ||
            rows > max_rows || rows > input.capacity) return false;
        switch (mode) {
        case Mode::raw:
        case Mode::idle:
            if (draft.source != Source::none || rows != 1) return false;
            break;
        case Mode::mtp: if (draft.source != Source::mtp) return false; break;
        case Mode::df2: if (draft.source != Source::df2) return false; break;
        default: return false;
        }
        if (rows > 1 && (!draft.tokens || draft.available < std::size_t(rows - 1))) return false;
        input.data[0] = at.token;
        for (int i = 1; i < rows; ++i) input.data[i] = draft.tokens[i - 1];
        at_ = at;
        count_ = rows;
        return true;
    }

    // Only the target chooses a prefix. Row zero feeds the anchor. The output
    // of row k must predict the input of k+1 for that next row to stand.
    // Zero means no valid decision. A greedy match carries no score evidence.
    template<class CanExtend>
    int greedy(Anchor live, VerifiedRows rows, CanExtend can_extend) {
        const int staged = count_;
        count_ = 0;
        if (!staged || rows.count != staged || !rows.input || !rows.target ||
            rows.input[0] != at_.token || live.slot != at_.slot ||
            live.generation != at_.generation || live.position != at_.position ||
            live.token != at_.token) return 0;
        int keep = 1;
        while (keep < staged && rows.target[keep - 1] == rows.input[keep] && can_extend(keep)) ++keep;
        return keep;
    }

private:
    Anchor at_{};
    int count_ = 0;
};

} // namespace strata::spec::linear
