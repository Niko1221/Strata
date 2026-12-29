// SPDX-License-Identifier: MIT
// xe2_replay.hpp - records a chain of kernel launches once and submits it again for every token with ONE call (Level Zero command list, driven from SYCL).
//
//   Replay r(q);                                         q: an in-order queue on Level Zero
//   r.add<MyKernel>({groups * local, local}, args);      once per launch, in order.  MyKernel has one member: a pointer to its arguments in device memory
//   r.close();
//   r.run();                                             per token.  In order with everything else in q
//
// What changes from token to token does not go through the recorded list:
//   Mailbox m(q);   r.add<Mailbox::Fetch>({1, 1}, m.args());         the first launch of the chain copies a 64-byte note of the host into device memory, where the other kernels read it
//   m.post(note);   r.run();                             one note per run.  Up to 7 tokens may be on their way at the same time
// Where a kernel needs another set of arguments altogether:
//   Replay r(q, true);  r.change(launch, other_args);  r.commit();        mutable command list.  Waits for the queue first, so use it for rare changes, not for every token
//
// Everything is looked up in the Level Zero library that SYCL has already loaded: no Level Zero header and no import library are needed.
#pragma once
#include "xe2_replay_core.hpp"

#include <functional>
#include <memory>
#include <string>
#include <sycl/sycl.hpp>

namespace strata::xe2 {

/// waits for everything in the queue, also for what went past SYCL into its command list
inline void drain(sycl::queue& q) {
#if defined(STRATA_XE2_HOST_MODEL)
    q.wait();
#else
    q.ext_oneapi_submit_barrier().wait();
#endif
}

class Mailbox {
public:
    /// first launch of the chain, one thread
    struct Fetch { static constexpr bool kStateful = true; const MailBox* p; void operator()(sycl::nd_item<1>) const SYCL_ESIMD_KERNEL { fetch_note(args_from(p)); } };       // kStateful: for the stand-in runtime of the tests
    explicit Mailbox(sycl::queue& q); ~Mailbox();
    Mailbox(const Mailbox&) = delete;
    /// for the next run().  Waits for the queue if 7 notes may still be unread
    void post(const Note& n);
    const MailBox* args() const { return box_; }
    const Note* note() const { return now_; }                            // on the device: for the arguments of the other kernels
private:
    sycl::queue q_; Note *host_, *now_; uint32_t* seen_; MailBox* box_; MailRing ring_;
};

class Replay {
public:
    /// may_change: change() is possible.  Needs the driver's extension for mutable command lists
    explicit Replay(sycl::queue& q, bool may_change = false); ~Replay();
    Replay(const Replay&) = delete;
    /// what this queue and its driver can do; `why` says what is missing
    static bool possible(sycl::queue& q, bool may_change, std::string* why = nullptr);
    /// returns the number of the launch
    template <class K> int add(sycl::nd_range<1> r, const void* args) {
        static_assert(sizeof(K) == sizeof(void*) && std::is_trivially_copyable_v<K>, "a recorded kernel has one member: a pointer to its arguments");
#if defined(STRATA_XE2_HOST_MODEL)
        return add_model(args, [this, r](const void* a) { K k; std::memcpy((void*) &k, &a, sizeof k); q_.parallel_for(r, k); });
#else
        (void) +[](sycl::queue& q, sycl::nd_range<1> n) { q.parallel_for(n, K{}); };                                // never called: it makes the compiler put K into the program, even if K is only ever recorded
        const auto id = sycl::get_kernel_id<K>(); return add(sycl::get_kernel_bundle<sycl::bundle_state::executable>(q_.get_context(), {q_.get_device()}, {id}).get_kernel(id), r, args);
#endif
    }
    void close();
    void run();
    /// other arguments for one launch, from the next run() on.  Several changes, then one commit()
    void change(int launch, const void* args);
    void commit();
    int size() const { return n_; }
private:
#if defined(STRATA_XE2_HOST_MODEL)
    int add_model(const void* args, std::function<void(const void*)> go);
#else
    int add(const sycl::kernel& k, sycl::nd_range<1> r, const void* args);
#endif
    struct Impl; std::unique_ptr<Impl> i_; sycl::queue q_; int n_ = 0; bool may_change_, open_ = true;
};

}  // namespace strata::xe2
