// SPDX-License-Identifier: MIT
// xe2_replay.dp.cpp - recorded command lists (interface: xe2_replay.hpp).  Compile it once; it does not depend on a weight format.
#include "xe2_replay.hpp"

#include <functional>
#include <stdexcept>
#include <variant>

#if !defined(STRATA_XE2_HOST_MODEL)
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace strata::xe2 {

Mailbox::Mailbox(sycl::queue& q) : q_(q) {
    host_ = sycl::aligned_alloc_host<Note>(64, kMailSlots, q); now_ = sycl::aligned_alloc_device<Note>(64, 1, q); seen_ = sycl::aligned_alloc_device<uint32_t>(64, 16, q); box_ = sycl::aligned_alloc_device<MailBox>(64, 1, q);
    if (!host_ || !now_ || !seen_ || !box_) throw std::runtime_error("xe2 replay: out of memory");
    const MailBox b{host_, now_, seen_, {}}; const uint32_t none[16] = {}; std::memset(host_, 0, sizeof(Note) * kMailSlots); q_.memcpy(box_, &b, sizeof b).wait(); q_.memcpy(seen_, none, sizeof none).wait();
}
Mailbox::~Mailbox() { try { drain(q_); } catch (...) {} for (void* p : {(void*) host_, (void*) now_, (void*) seen_, (void*) box_}) sycl::free(p, q_); }
void Mailbox::post(const Note& n) {
    if (ring_.full()) { drain(q_); ring_.drained(); }
    host_[ring_.take()] = n;
}

#if defined(STRATA_XE2_HOST_MODEL)
// ---------------------------------------------------------------------------------------------------- stand-in for tests without a GPU
struct Replay::Impl { std::vector<std::pair<const void*, std::function<void(const void*)>>> todo; std::vector<std::pair<int, const void*>> news; };
Replay::Replay(sycl::queue& q, bool may_change) : i_(new Impl), q_(q), may_change_(may_change) {}
Replay::~Replay() = default;
bool Replay::possible(sycl::queue&, bool, std::string*) { return true; }
int Replay::add_model(const void* args, std::function<void(const void*)> go) { if (!open_) throw std::logic_error("xe2 replay: the list is closed"); i_->todo.push_back({args, go}); return n_++; }
void Replay::close() { open_ = false; }
void Replay::run() { if (open_) throw std::logic_error("xe2 replay: close() first"); for (auto& t : i_->todo) t.second(t.first); }
void Replay::change(int launch, const void* args) { if (!may_change_ || launch < 0 || launch >= n_) throw std::logic_error("xe2 replay: this launch cannot be changed"); i_->news.push_back({launch, args}); }
void Replay::commit() { for (auto& c : i_->news) i_->todo[c.first].first = c.second; i_->news.clear(); }
#else
// ---------------------------------------------------------------------------------------------------- the few things of Level Zero that are needed
namespace {
using namespace l0;
struct Ze {
    Result (*list_create)(Handle ctx, Handle dev, const ListDesc*, Handle*); Result (*list_destroy)(Handle); Result (*list_close)(Handle);
    Result (*launch)(Handle list, Handle kernel, const GroupCount*, Handle signal, uint32_t waits, Handle*); Result (*group_size)(Handle kernel, uint32_t, uint32_t, uint32_t);
    Result (*set_arg)(Handle kernel, uint32_t index, size_t size, const void*); Result (*indirect)(Handle kernel, uint32_t flags);
    Result (*groups)(Handle dev, uint32_t* n, GroupProps*); Result (*extensions)(Handle driver, uint32_t* n, Extension*); Result (*ext_function)(Handle driver, const char*, void**);
    Result (*append)(Handle immediate, uint32_t n, Handle* lists, Handle signal, uint32_t waits, Handle*) = nullptr;
    Result (*next_id)(Handle list, const Flagged*, uint64_t*) = nullptr; Result (*update)(Handle list, const Flagged*) = nullptr; uint32_t kinds = 0;     // first structure type of the mutable extension
    std::string missing;
};
void* library() {
#if defined(_WIN32)
    static HMODULE h = [] { HMODULE m = GetModuleHandleA("ze_loader.dll"); return m ? m : LoadLibraryA("ze_loader.dll"); }(); return (void*) h;
#else
    static void* h = [] { void* m = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_NOLOAD); return m ? m : dlopen("libze_loader.so.1", RTLD_LAZY); }(); return h;
#endif
}
void* symbol(const char* name) {
#if defined(_WIN32)
    return library() ? (void*) GetProcAddress((HMODULE) library(), name) : nullptr;
#else
    return library() ? dlsym(library(), name) : nullptr;
#endif
}
template <class F> bool find(F& f, const char* name) { f = reinterpret_cast<F>(symbol(name)); return f != nullptr; }
void must(Result r, const char* what) { if (r) { char t[160]; std::snprintf(t, sizeof t, "xe2 replay: %s returned 0x%08x", what, r); throw std::runtime_error(t); } }
constexpr auto kL0 = sycl::backend::ext_oneapi_level_zero;

const Ze& ze(const sycl::device& d) {                                    // once per process
    static const Ze z = [&] {
        Ze z{}; bool ok = find(z.list_create, "zeCommandListCreate") & find(z.list_destroy, "zeCommandListDestroy") & find(z.list_close, "zeCommandListClose") & find(z.launch, "zeCommandListAppendLaunchKernel") & find(z.group_size, "zeKernelSetGroupSize")
            & find(z.set_arg, "zeKernelSetArgumentValue") & find(z.indirect, "zeKernelSetIndirectAccess") & find(z.groups, "zeDeviceGetCommandQueueGroupProperties") & find(z.extensions, "zeDriverGetExtensionProperties") & find(z.ext_function, "zeDriverGetExtensionFunctionAddress");
        if (!ok) { z.missing = "the Level Zero library was not found"; return z; }
        const Handle driver = (Handle) sycl::get_native<kL0>(d.get_platform()); uint32_t n = 0; z.extensions(driver, &n, nullptr); std::vector<Extension> e(n); z.extensions(driver, &n, e.data());
        auto has = [&](const char* name) { for (const Extension& x : e) if (!std::strcmp(x.name, name)) return true; return false; };
        auto take = [&](auto& f, const char* name) { void* p = nullptr; if (!find(f, name) && !z.ext_function(driver, name, &p) && p) f = reinterpret_cast<std::decay_t<decltype(f)>>(p); return f != nullptr; };
        if (!has("ZE_experimental_immediate_command_list_append") || !take(z.append, "zeCommandListImmediateAppendCommandListsExp")) z.missing = "the driver cannot append a recorded list to a queue (ZE_experimental_immediate_command_list_append)";
        // the extension under its first name, and under the one it got later.  The structures are the same, their type numbers are not
        if (has("ZE_experimental_mutable_command_list") && take(z.next_id, "zeCommandListGetNextCommandIdExp") && take(z.update, "zeCommandListUpdateMutableCommandsExp")) z.kinds = kMutableExp;
        else if (has("ZE_extension_mutable_command_list") && take(z.next_id, "zeCommandListGetNextCommandIdExt") && take(z.update, "zeCommandListUpdateMutableCommandsExt")) z.kinds = kMutableExt;
        return z;
    }();
    return z;
}
}  // namespace

struct Replay::Impl {
    const Ze& z; Handle list = nullptr, to = nullptr; std::vector<uint64_t> ids; std::vector<ArgDesc> news; std::vector<const void*> values;
};
bool Replay::possible(sycl::queue& q, bool may_change, std::string* why) {
    std::string w;
    if (q.get_backend() != kL0) w = "the queue does not run on Level Zero"; else if (!q.is_in_order()) w = "the queue is not in order"; else if (sycl::get_native<kL0>(q).index() != 1) w = "the queue has no immediate command list";
    else if (q.get_device().get_platform().get_info<sycl::info::platform::name>().find("V2") == std::string::npos) w = "SYCL runs on its old Level Zero adapter, which keeps the order of commands itself (set SYCL_UR_USE_LEVEL_ZERO_V2=1)";
    else { const Ze& z = ze(q.get_device()); w = z.missing; if (w.empty() && may_change && !z.kinds) w = "the driver has no mutable command lists (ZE_experimental_mutable_command_list)"; }
    if (why) *why = w; return w.empty();
}
Replay::Replay(sycl::queue& q, bool may_change) : q_(q), may_change_(may_change) {
    std::string why; if (!possible(q, may_change, &why)) throw std::runtime_error("xe2 replay: " + why);
    const Ze& z = ze(q.get_device()); i_.reset(new Impl{z}); const Handle dev = (Handle) sycl::get_native<kL0>(q.get_device()), ctx = (Handle) sycl::get_native<kL0>(q.get_context()); i_->to = (Handle) std::get<1>(sycl::get_native<kL0>(q));
    uint32_t n = 0; must(z.groups(dev, &n, nullptr), "zeDeviceGetCommandQueueGroupProperties"); std::vector<GroupProps> g(n); must(z.groups(dev, &n, g.data()), "zeDeviceGetCommandQueueGroupProperties");
    ListDesc d; d.flags = kInOrder; while (d.ordinal < n && !(g[d.ordinal].flags & kCompute)) ++d.ordinal;
    const Flagged m{z.kinds, nullptr, 0}; if (may_change) d.next = &m;
    must(z.list_create(ctx, dev, &d, &i_->list), "zeCommandListCreate");
}
Replay::~Replay() { if (i_ && i_->list) { try { drain(q_); } catch (...) {} i_->z.list_destroy(i_->list); } }
int Replay::add(const sycl::kernel& k, sycl::nd_range<1> r, const void* args) {
    if (!open_) throw std::logic_error("xe2 replay: the list is closed");
    const Ze& z = i_->z; const Handle h = (Handle) sycl::get_native<kL0>(k); const size_t local = r.get_local_range()[0]; const GroupCount c{(uint32_t) (r.get_global_range()[0] / local), 1, 1}; uint64_t id = 0;
    must(z.group_size(h, (uint32_t) local, 1, 1), "zeKernelSetGroupSize"); must(z.set_arg(h, 0, sizeof args, &args), "zeKernelSetArgumentValue"); must(z.indirect(h, kIndirect), "zeKernelSetIndirectAccess");       // the arguments point to other buffers
    if (may_change_) { const Flagged f{z.kinds + 1, nullptr, kArguments}; must(z.next_id(i_->list, &f, &id), "zeCommandListGetNextCommandId"); }
    must(z.launch(i_->list, h, &c, nullptr, 0, nullptr), "zeCommandListAppendLaunchKernel"); i_->ids.push_back(id); return n_++;
}
void Replay::close() { if (open_) must(i_->z.list_close(i_->list), "zeCommandListClose"); open_ = false; }
void Replay::run() {
    if (open_ || !i_->news.empty()) throw std::logic_error("xe2 replay: close() or commit() first");
    must(i_->z.append(i_->to, 1, &i_->list, nullptr, 0, nullptr), "zeCommandListImmediateAppendCommandListsExp");
}
void Replay::change(int launch, const void* args) {
    if (!may_change_ || open_ || launch < 0 || launch >= n_) throw std::logic_error("xe2 replay: this launch cannot be changed");
    i_->values.push_back(args); i_->news.push_back({i_->z.kinds + 3, nullptr, i_->ids[launch], 0, sizeof(void*), nullptr});
}
void Replay::commit() {
    if (i_->news.empty()) return;
    drain(q_);                                                           // a list must not be changed while it runs
    const Flagged f = chain_changes(i_->news, i_->values, i_->z.kinds); must(i_->z.update(i_->list, &f), "zeCommandListUpdateMutableCommands"); must(i_->z.list_close(i_->list), "zeCommandListClose"); i_->news.clear(); i_->values.clear();
}
#endif
}  // namespace strata::xe2
