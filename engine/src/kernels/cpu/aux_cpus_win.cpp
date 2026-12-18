// src/kernels/cpu/aux_cpus_win.cpp - --aux-cpus on Windows (strata/platform/aux_cpus.hpp).  In a file of its own because
// the header must not pull <windows.h> into the files that include it.
//
// The process's default CPU Sets place every thread that has no place of its own: the ones that exist, the ones created
// later and the ones other code creates (the CUDA driver's, std::async's pool).  A pool worker's hard affinity and the
// host thread's own CPU Set selection take precedence over the default, so neither moves, and there is nothing to sweep.
// A worker without a CPU of its own would move, so a pool that has one gets no placement.
//
// Without it Windows may run a helper on a pool worker's own logical CPU, where the two take turns, and leave it there
// for many seconds.  The prompt's CPU share feels it most: its std::async thread drains the pool's queue next to the
// workers, and every layer waits for the slowest of them.
#if defined(_WIN32)
#include "strata/platform/aux_cpus.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstddef>

namespace strata::aux_cpus {
namespace {

struct State {
    std::mutex mu;
    Config cfg;
    bool enabled = false;
    std::vector<int> plan;         // the aux CPUs (empty: nothing to do)
    std::vector<ULONG> target;     // the CPU Set ids the default is set to
    std::vector<ULONG> original;   // the default it had before
};

State& state() {
    static State s;
    return s;
}

struct WinCpu {
    LogicalCpu cpu;
    ULONG id = 0;   // the CPU Set's id: opaque, only Windows maps it to a processor
};

// The CPUs this process may use, numbered group * 64 + processor as the pool numbers them.
std::vector<WinCpu> read_cpus() {
    std::vector<WinCpu> out;
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    std::vector<unsigned char> buf(bytes);
    if (bytes == 0 || !GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), bytes, &bytes,
                                                  GetCurrentProcess(), 0)) {
        std::fprintf(stderr, "strata aux cpus: GetSystemCpuSetInformation failed: %lu\n", GetLastError());
        return out;
    }
    // a hard affinity of the process (start /affinity) limits it within its one group; both masks are 0 when it spans several
    DWORD_PTR process = 0, system = 0;
    USHORT group = 0, groups = 1;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) ||
        !GetProcessGroupAffinity(GetCurrentProcess(), &groups, &group)) process = 0;
    for (size_t at = 0; at + offsetof(SYSTEM_CPU_SET_INFORMATION, CpuSet) < bytes;) {
        const auto* i = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + at);
        if (i->Size == 0) break;
        at += i->Size;
        if (i->Type != CpuSetInformation || (i->CpuSet.Allocated && !i->CpuSet.AllocatedToTargetProcess)) continue;
        const int lp = i->CpuSet.LogicalProcessorIndex;
        if (process != 0 && process != system && (i->CpuSet.Group != group || (process >> lp & 1) == 0)) continue;
        out.push_back({{i->CpuSet.Group * 64 + lp, i->CpuSet.Group, i->CpuSet.CoreIndex}, i->CpuSet.Id});   // a core's index is its group's own
    }
    std::sort(out.begin(), out.end(), [](const WinCpu& a, const WinCpu& b) { return a.cpu.cpu < b.cpu.cpu; });
    return out;
}

bool set_default(const std::vector<ULONG>& ids) {
    if (SetProcessDefaultCpuSets(GetCurrentProcess(), ids.empty() ? nullptr : ids.data(), (ULONG) ids.size())) return true;
    std::fprintf(stderr, "strata aux cpus: SetProcessDefaultCpuSets failed: %lu\n", GetLastError());
    return false;
}

bool get_default(std::vector<ULONG>& ids) {
    ULONG n = 0;
    const bool none = GetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0, &n) != 0;   // it fails when there are ids to fetch
    ids.assign(n, 0);
    if (none || (n != 0 && GetProcessDefaultCpuSets(GetCurrentProcess(), ids.data(), n, &n))) return true;
    std::fprintf(stderr, "strata aux cpus: GetProcessDefaultCpuSets failed: %lu\n", GetLastError());
    return false;
}

}  // namespace

bool configure(const std::string& spec, std::string& err) {
    Config cfg;
    if (!parse_spec(spec, cfg, err)) return false;
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.cfg = cfg;
    return true;
}

std::vector<LogicalCpu> read_topology(const std::vector<int>& cpus) {
    std::vector<LogicalCpu> out;
    for (const WinCpu& c : read_cpus())
        if (cpus.empty() || std::find(cpus.begin(), cpus.end(), c.cpu.cpu) != cpus.end()) out.push_back(c.cpu);
    return out;
}

std::vector<int> plan() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.plan;
}

bool enabled() {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.enabled;
}

void set_enabled(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (on == s.enabled || (on && s.target.empty())) return;
    if (on && !get_default(s.original)) return;   // no way back: leave the threads where they are
    if (set_default(on ? s.target : s.original)) s.enabled = on;
}

std::string set_topology(int host_cpu, const std::vector<int>& worker_cpus, int floating_workers) {
    set_enabled(false);
    State& s = state();
    if (floating_workers > 0) {
        std::lock_guard<std::mutex> lk(s.mu);
        s.plan.clear();
        s.target.clear();
        return "strata aux cpus: no thread is placed: " + std::to_string(floating_workers) + " pool worker(s) have no CPU of their own "
               "and would move as well";
    }
    bool on = false, list = false;
    std::string cpus;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        const std::vector<WinCpu> all = read_cpus();
        std::vector<LogicalCpu> allowed;
        for (const WinCpu& c : all) allowed.push_back(c.cpu);
        s.plan = s.cfg.use_list ? restrict_list(s.cfg.list, allowed, host_cpu, worker_cpus)
                                : derive(allowed, host_cpu, worker_cpus);
        // `auto` leaves the helpers the host's own CPU as well: the host mostly waits while a prompt is read, and with
        // all of them on its one SMT sibling prompts took ~6% longer (i9-7900X, GTX 1660 Ti, 9 workers, faster local
        // prompt kernels than this release has)
        std::vector<int> place = s.plan;
        if (!place.empty() && !s.cfg.use_list && host_cpu >= 0) place.push_back(host_cpu);
        s.target.clear();
        for (const WinCpu& c : all)
            if (std::find(place.begin(), place.end(), c.cpu.cpu) != place.end()) {
                s.target.push_back(c.id);
                cpus += (cpus.empty() ? "" : ",") + std::to_string(c.cpu.cpu);
            }
        on = s.cfg.on;
        list = s.cfg.use_list;
    }
    if (on) set_enabled(true);
    if (cpus.empty())
        return std::string("strata aux cpus: threads that are neither pool workers nor the host stay where Windows puts them: ") +
               (list ? "none of the listed CPUs is one this process may use and neither the host's nor a worker's"
                     : "no CPU is spare (none found that is not the host's, a worker's or on a worker's core)");
    return "strata aux cpus: threads that are neither pool workers nor the host go to CPUs " + cpus +
           (enabled() ? " (on)" : on ? " (failed, see above)" : " (off at start; a request's aux_cpus=1 turns it on)");
}

}  // namespace strata::aux_cpus
#endif
