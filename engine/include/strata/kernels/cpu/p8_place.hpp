#pragma once
// strata/kernels/cpu/p8_place.hpp - placement by the card's NUMA node on the POWER8 box (two nodes, 10 cores x SMT8 each).
//
// card_node.hpp's general rule keeps the pool spread over both nodes when one node fits fewer workers than the pool has (18
// on two nodes vs 9 on one), and every engine then pins its workers to the same logical CPUs (8, 80, 16, 88 ...): two engines
// side by side shared them and decode fell from ~40 to 5-7 tok/s.  Here an engine whose cards all sit on one node takes only
// that node's cores, and within each core a slot of `width` SMT threads: slot k = threads [k*width, (k+1)*width) of every
// core.  The slot is the lowest one whose lock file (/tmp/strata-place/node<N>-slot<k>.lock, flock held for the life of the
// process) is free, so a second engine on the same node lands on other hardware threads of the same cores; when every slot
// is taken the engine shares slot 0.  The pool's workers go to the slot's threads of every core but the host's (first core),
// `per_core` of them a core.  An engine with cards on both nodes (a layer split across the two cards) takes a slot on each
// node, the host on the primary card's node and the pool on the slot threads of every other core of both; a node the
// process may not run on (numactl --cpunodebind, taskset) is left out.  STRATA_P8_PLACE=0 turns all of it off (card_node.hpp's
// rule decides again).
#include "strata/kernels/cpu/card_node.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::kernels::cpu {

struct P8Place {
    bool on = false;
    int node = -1;
    int slot = 0;                   ///< the primary node's slot
    std::vector<int> nodes, slots;  ///< every card node and its slot
    int width = 1;                  ///< SMT threads of each core the process takes
    std::vector<int> cpus;          ///< the process's CPUs (ascending)
    std::vector<int> pool_cpus;     ///< the pool workers' CPUs (one entry a worker)
    int host_cpu = -1;
    std::string why;                ///< why not (when !on)
};

/// The node's cores, each as its hardware threads in order (thread_siblings_list), cores in order of their first thread.
inline std::vector<std::vector<int>> p8_node_cores(const std::string& sys, const std::vector<int>& node_cpus) {
    std::map<int, std::vector<int>> by_first;
    for (int c : node_cpus) {
        std::string text;
        std::vector<int> sib;
        if (!card_node_read_file(sys + "/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list", text) ||
            !card_node_parse_cpulist(text, sib) || sib.empty())
            sib = {c};
        std::sort(sib.begin(), sib.end());
        by_first[sib.front()] = sib;
    }
    std::vector<std::vector<int>> cores;
    for (auto& kv : by_first) {
        std::vector<int> t;
        for (int c : kv.second)
            if (std::find(node_cpus.begin(), node_cpus.end(), c) != node_cpus.end()) t.push_back(c);   // online, on the node
        if (!t.empty()) cores.push_back(t);
    }
    return cores;
}

/// The CPUs of slot `slot` (width `width`) on one node's `cores`, appended to `p`, and the pool's CPUs (`per_core` a core); the
/// first core of the first node is the host's (`host_here`).
inline void p8_slot_cpus(const std::vector<std::vector<int>>& cores, int slot, int width, int per_core, bool host_here, P8Place& p) {
    for (size_t i = 0; i < cores.size(); ++i) {
        const auto& t = cores[i];
        const int lo = std::min<int>(slot * width, (int) t.size() - 1);
        const int hi = std::min<int>(lo + width, (int) t.size());
        for (int j = lo; j < hi; ++j) p.cpus.push_back(t[(size_t) j]);
        if (i == 0 && host_here) { p.host_cpu = t[(size_t) lo]; continue; }
        for (int j = lo; j < std::min(hi, lo + per_core); ++j) p.pool_cpus.push_back(t[(size_t) j]);
    }
}

inline int p8_env_int(const char* name, int dflt, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return std::clamp(std::atoi(v), lo, hi);
}

/// The lowest free slot lock of `node` (its descriptor stays open for the life of the process); every slot taken: 0.
inline int p8_take_slot(int node, int slots) {
#if defined(__linux__)
    (void) mkdir("/tmp/strata-place", 01777);
    (void) chmod("/tmp/strata-place", 01777);
    for (int k = 0; k < slots; ++k) {
        const std::string f = "/tmp/strata-place/node" + std::to_string(node) + "-slot" + std::to_string(k) + ".lock";
        const int fd = open(f.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
        if (fd < 0) continue;
        (void) fchmod(fd, 0666);
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) return k;   // held until the process ends
        close(fd);
    }
#else
    (void) node; (void) slots;
#endif
    return 0;
}

/// The decision for a run whose cards sit on `card_nodes` (the primary card first); takes one slot lock per node.  Cards on two
/// nodes: both nodes' cores, a slot on each, the host on the primary card's node and the pool on every other core of both (the
/// spread the general rule gave such an engine, but on free hardware threads instead of the same CPUs as every other engine).
inline P8Place p8_place(const std::string& sys, const std::map<int, std::vector<int>>& node_cpus, const std::vector<int>& card_nodes) {
    P8Place p;
#if defined(__linux__) && (defined(__powerpc64__) || defined(__PPC64__))
    const char* sw = std::getenv("STRATA_P8_PLACE");
    if (sw != nullptr && sw[0] == '0') { p.why = "STRATA_P8_PLACE=0"; return p; }
    if (node_cpus.size() < 2) { p.why = "one NUMA node"; return p; }
    if (card_nodes.empty()) { p.why = "no card"; return p; }
    std::vector<int> nodes;
    for (int n : card_nodes) {
        if (n < 0) { p.why = "a card's NUMA node is not known"; return p; }
        if (std::find(nodes.begin(), nodes.end(), n) == nodes.end()) nodes.push_back(n);
    }
    const std::vector<int> mine = card_node_thread_cpus();   // only the CPUs this process may use (a taskset is kept)
    std::vector<std::vector<std::vector<int>>> per_node;
    size_t smt = 64;
    for (int n : nodes) {
        const auto it = node_cpus.find(n);
        if (it == node_cpus.end()) { p.why = "a card's node has no CPUs"; return p; }
        std::vector<int> cand;
        for (int c : it->second)
            if (std::find(mine.begin(), mine.end(), c) != mine.end()) cand.push_back(c);
        if (cand.empty()) continue;   // a taskset / numactl that leaves the node out: that card's threads stay where the person put them
        per_node.push_back(p8_node_cores(sys, cand));
        if (per_node.back().size() < 2) { p.why = "fewer than two cores of a card's node are allowed"; return p; }
        for (const auto& t : per_node.back()) smt = std::min(smt, t.size());
        p.nodes.push_back(n);
    }
    if (per_node.empty()) { p.why = "the process may run on no CPU of its cards' nodes"; return p; }
    p.node = p.nodes.front();
    p.width = p8_env_int("STRATA_P8_SMT", 1, 1, (int) smt);
    const int per_core = p8_env_int("STRATA_P8_POOL_SMT", 1, 1, p.width);
    const int slots = std::max(1, (int) smt / p.width);
    for (size_t i = 0; i < p.nodes.size(); ++i) {
        const int k = p8_take_slot(p.nodes[i], slots);
        if (i == 0) p.slot = k;
        p.slots.push_back(k);
        p8_slot_cpus(per_node[i], k, p.width, per_core, i == 0, p);
    }
    std::sort(p.cpus.begin(), p.cpus.end());
    p.on = !p.cpus.empty() && !p.pool_cpus.empty();
    if (!p.on) p.why = "no CPUs left for the pool";
#else
    (void) sys; (void) node_cpus; (void) card_nodes;
    p.why = "not POWER";
#endif
    return p;
}

}  // namespace strata::kernels::cpu
