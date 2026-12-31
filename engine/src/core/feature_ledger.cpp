// src/core/feature_ledger.cpp - the registry behind the startup feature table (W25).
//
// One vector, filled during engine init, read once before READY.  The vector (not a map) keeps the
// registration order, which is the order the engine reached its decisions - a reader comparing the log with
// docs/FEATURE-MAP.md walks both top-down.
#include "strata/core/feature_ledger.hpp"

#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {
namespace {

struct Entry {
    std::string name;
    FeatureStatus status;
    std::string detail;
};

// Function-local on purpose: a namespace-scope vector would make the line order depend on the link order of
// the translation units that register features, and the engines would print a different table per backend.
std::vector<Entry>& ledger() {
    static std::vector<Entry> entries;
    return entries;
}

// Registration is not confined to one thread: nemotron's batch_set and a serve loop can reach the same
// names while another thread is still initializing.  The mutex guards the vector only - a record's text is
// copied in, so no caller keeps a reference into it.
std::mutex& ledger_mtx() {
    static std::mutex m;
    return m;
}

unsigned count_unlocked() { return (unsigned) ledger().size(); }

bool line_at_unlocked(unsigned i, char* buf, std::size_t cap) {
    const std::vector<Entry>& e = ledger();
    if (i >= e.size()) return false;
    const Entry& rec = e[i];
    // ASCII separator: stderr on Windows is cp866, and a non-ASCII dash arrives as noise that breaks both
    // the eye and the grep a harness uses to read this table.
    const int n = std::snprintf(buf, cap, "[feature] %s: %s - %s\n", rec.name.c_str(),
                                feature_status_text(rec.status), rec.detail.c_str());
    return n > 0 && (std::size_t) n < cap;
}

}  // namespace

void feature(const char* name, FeatureStatus status, const char* detail) {
    if (name == nullptr || *name == '\0') return;
    std::lock_guard<std::mutex> lock(ledger_mtx());
    std::vector<Entry>& e = ledger();
    for (Entry& rec : e) {
        if (rec.name == name) {
            rec.status = status;
            rec.detail = (detail != nullptr && *detail != '\0') ? detail : "no detail recorded";
            return;
        }
    }
    e.push_back({name, status, (detail != nullptr && *detail != '\0') ? detail : "no detail recorded"});
}

unsigned feature_count() {
    std::lock_guard<std::mutex> lock(ledger_mtx());
    return count_unlocked();
}

bool feature_line_at(unsigned i, char* buf, std::size_t cap) {
    if (buf == nullptr || cap == 0) return false;
    std::lock_guard<std::mutex> lock(ledger_mtx());
    return line_at_unlocked(i, buf, cap);
}

// One hold for the whole table: taking the lock per line would let a late registration interleave a row
// into an already-printed table, and a reader would see a list that no init path ever produced.
unsigned print_feature_banner() {
    std::lock_guard<std::mutex> lock(ledger_mtx());
    static bool printed = false;
    if (printed) return 0;
    printed = true;
    unsigned lines = 0;
    char buf[512];
    for (unsigned i = 0; i < count_unlocked(); ++i) {
        if (!line_at_unlocked(i, buf, sizeof buf)) continue;
        std::fputs(buf, stderr);
        ++lines;
    }
    std::fflush(stderr);
    return lines;
}

}  // namespace strata::core
