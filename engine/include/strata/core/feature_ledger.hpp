// include/strata/core/feature_ledger.hpp - the startup feature registry shared by all three engines (W25).
//
// The engines already print what they decided, but in three different dialects and only where a developer
// happened to add a line: to learn whether a feature is actually live you had to know which sentence to
// grep for.  This registry keeps one record per feature - name, on/off/degraded, and the reason the engine
// saw - and prints the whole list once, in stderr, right before the protocol's READY line.
//
// The ledger reports; it never switches anything.  A feature that needs a new flag to be visible in the log
// is a bug in the ledger, not a reason to add a flag: the switch already exists in the engine, and the
// record is placed where that switch's value has its final form (after clamping, after the route check).
#pragma once

#include <cstddef>

namespace strata::core {

enum class FeatureStatus { On, Off, Degraded };

// on: the route the feature describes was chosen and validated.
// off: disabled by a flag/env, or not applicable to this model - stated in the detail.
// degraded: enabled, but the engine fell back to a secondary path; the detail must say what it fell back from.
inline const char* feature_status_text(FeatureStatus s) {
    return s == FeatureStatus::On ? "on" : s == FeatureStatus::Off ? "off" : "degraded";
}

// Registers a feature, replacing any earlier record of the same name (a feature refines its own state once
// the final route is known, instead of emitting two lines that a reader has to reconcile).  A null detail
// prints as "no detail recorded", because a bare "degraded" tells the reader nothing to act on.
void feature(const char* name, FeatureStatus status, const char* detail);
inline void feature(const char* name, bool on, const char* detail) {
    feature(name, on ? FeatureStatus::On : FeatureStatus::Off, detail);
}

// Number of registered features - the size of the table print_feature_banner() emits.
unsigned feature_count();

// Writes record i (registration order) as "[feature] name: status - detail\n" into buf, NUL-terminated.
// Returns false when i is out of range or the line does not fit; the engines print through this same path,
// so a test can read the table without touching the streams.
bool feature_line_at(unsigned i, char* buf, std::size_t cap);

// Prints every record as one line to stderr, in registration order, and returns the number of lines.
// Idempotent: the second call prints nothing and returns 0, so a shared init path can call it without
// knowing whether the engine already did.  stdout is the READY/ERR protocol that terminal/serve/server.py
// parses, so this never writes there.
unsigned print_feature_banner();

}  // namespace strata::core
