// sycl_ring_q8_test: the INT8 prompt-ring sum (FNX_PF_RING_Q8) and the cross-queue event handshake (EventMailbox) on ONE card.  No model, no second card.
//
// 1. The two-card ring's reduce-scatter hop with INT8: card A sends its f32 addend of a part as int8 plus one f16 scale a row (fused, from the f32
//    values, which is what FNX_PF_RING_P3 + FNX_PF_RING_Q8 do; or from the f16 pack, which Q8 alone does); card B dequantizes it, adds its own f32
//    addend and rounds to f16 (k_pfr_q8_add).  The result is compared with the exact sum of the two addends and with the plain f16 ring's sum
//    (k_pfr_pack + k_pfr_add).  The bound stated and checked: |out - (a + b)| <= amax_a (1/254 + 2^-10) + |a + b| 2^-10 for every element, where amax_a is
//    the sender's row maximum (half a code step, the f16 rounding of the scale, the f16 rounding of the result, the f16 pack of the unfused path).
//    Rows: Gaussian, a heavy tail (one value 200 x the rest), an all-zero row, a row of 1e-7s, a row near the f16 limit.
// 2. EventMailbox: a "producer" queue runs a long kernel and publishes its event; a "consumer" queue waits through the mailbox and then reads what the
//    producer wrote, several rounds, through a host-visible flag the way the ring's flags work: the data must never be stale.
// Exit 0 when everything passes.
#include "pf_common.dp.hpp"
#include "ze_peer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace fnx;

namespace {

int check_q8(sycl::queue& q, bool fused) {
    constexpr int R = 40;
    const size_t n = (size_t) R * N;
    std::mt19937 rng(fused ? 11 : 22);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = g(rng) * 3.f;
        b[i] = g(rng) * 3.f;
    }
    a[(size_t) 5 * N + 17] = 600.f;                                  // row 5: a heavy tail
    for (int i = 0; i < N; ++i) a[(size_t) 6 * N + i] = 0.f;          // row 6: all zero
    for (int i = 0; i < N; ++i) a[(size_t) 7 * N + i] = 1e-7f * g(rng);   // row 7: tiny
    for (int i = 0; i < N; ++i) a[(size_t) 8 * N + i] = 30000.f * g(rng) / 4.f;   // row 8: near the f16 limit (|a + b| stays under 65504)
    float* da = sycl::malloc_device<float>(n, q);
    float* db = sycl::malloc_device<float>(n, q);
    sycl::half* dh = sycl::malloc_device<sycl::half>(n, q);
    int8_t* dq = sycl::malloc_device<int8_t>(n, q);
    sycl::half* dsc = sycl::malloc_device<sycl::half>(R, q);
    sycl::half* dout = sycl::malloc_device<sycl::half>(n, q);
    sycl::half* dplain = sycl::malloc_device<sycl::half>(n, q);
    unsigned* derr = sycl::malloc_device<unsigned>(1, q);
    q.memcpy(da, a.data(), n * 4);
    q.memcpy(db, b.data(), n * 4);
    q.memset(derr, 0, 4).wait();
    const int n2 = (int) (n / 2);
    auto grid = [&]() { return sycl::nd_range<3>(sycl::range<3>(1, 1, grid_for(n2)) * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)); };
    // the f16 pack (the plain ring and the unfused Q8)
    q.submit([&](sycl::handler& h) {
        const sycl::float2* x = (const sycl::float2*) da;
        sycl::half2* o = (sycl::half2*) dh;
        h.parallel_for(grid(), [=](sycl::nd_item<3>) { k_pfr_pack(x, n2, o, derr); });
    });
    if (fused) pfr_q8_quant(&q, (const float*) da, R, dq, dsc);
    else pfr_q8_quant(&q, (const sycl::half*) dh, R, dq, dsc);
    q.submit([&](sycl::handler& h) {
        const sycl::float2* x = (const sycl::float2*) db;
        sycl::half2* o = (sycl::half2*) dout;
        const int8_t* qq = dq;
        const sycl::half* ss = dsc;
        h.parallel_for(grid(), [=](sycl::nd_item<3>) { k_pfr_q8_add(qq, ss, x, n2, o, derr); });
    });
    q.submit([&](sycl::handler& h) {
        const sycl::half2* in = (const sycl::half2*) dh;
        const sycl::float2* x = (const sycl::float2*) db;
        sycl::half2* o = (sycl::half2*) dplain;
        h.parallel_for(grid(), [=](sycl::nd_item<3>) { k_pfr_add(in, x, n2, o, derr); });
    }).wait();
    std::vector<sycl::half> out(n), plain(n);
    unsigned err = 0;
    q.memcpy(out.data(), dout, n * 2);
    q.memcpy(plain.data(), dplain, n * 2);
    q.memcpy(&err, derr, 4).wait();
    for (void* p : {(void*) da, (void*) db, (void*) dh, (void*) dq, (void*) dsc, (void*) dout, (void*) dplain, (void*) derr}) sycl::free(p, q);
    double worst_q = 0, worst_p = 0, rms_q = 0, rms_p = 0;
    int bad = 0;
    for (int r = 0; r < R; ++r) {
        float amax = 0.f;
        for (int i = 0; i < N; ++i) amax = std::fmax(amax, std::fabs(a[(size_t) r * N + i]));
        for (int i = 0; i < N; ++i) {
            const size_t k = (size_t) r * N + i;
            const double exact = (double) a[k] + (double) b[k];
            const double bound = amax * (1.0 / 254 + 1.0 / 1024) + std::fabs(exact) / 1024 + 1e-30;
            const double eq = std::fabs((double) (float) out[k] - exact), ep = std::fabs((double) (float) plain[k] - exact);
            if (eq > bound) ++bad;
            worst_q = std::fmax(worst_q, eq / bound);
            worst_p = std::fmax(worst_p, ep / bound);
            rms_q += eq * eq;
            rms_p += ep * ep;
        }
    }
    double ref = 0;
    for (size_t k = 0; k < n; ++k) ref += ((double) a[k] + b[k]) * ((double) a[k] + b[k]);
    std::printf("INT8 ring (%s pack): max error as a fraction of the bound %.3f (the plain f16 ring: %.3f)  relative RMS error %.3e (plain f16 ring %.3e)  elements over the bound %d  err flag %u  %s\n",
                fused ? "fused f32" : "f16", worst_q, worst_p, std::sqrt(rms_q / ref), std::sqrt(rms_p / ref), bad, err, bad == 0 && err == 0 ? "PASS" : "FAIL");
    return bad == 0 && err == 0 ? 0 : 1;
}

int check_mailbox(sycl::queue& prod) {
    sycl::queue cons(prod.get_context(), prod.get_device(), sycl::property::queue::in_order{});
    sycl_port::EventMailbox box;
    constexpr int W = 1 << 20;
    uint32_t* data = sycl::malloc_device<uint32_t>(W, prod);
    unsigned* word = sycl::malloc_host<unsigned>(1, prod);
    uint32_t* seen = sycl::malloc_host<uint32_t>(1, prod);
    int failed = 0;
    for (unsigned round = 1; round <= 6; ++round) {
        *seen = 0;
        // the producer: a long kernel (spin of dependent arithmetic) then the payload
        prod.single_task([=] {
            uint32_t v = round;
            for (int i = 0; i < 3000000; ++i) v = v * 1664525u + 1013904223u;
            data[0] = v ^ round;
            data[W - 1] = v ^ round;
        });
        box.signal(&prod, word, round);   // publishes the event of everything submitted so far
        // the consumer: waits through the mailbox, then reads the payload into a host word
        box.wait(&cons, word, round);
        cons.single_task([=] { *seen = data[0] == data[W - 1] ? data[0] : 0xFFFFFFFFu; });
        cons.wait_and_throw();
        uint32_t v = round;
        for (int i = 0; i < 3000000; ++i) v = v * 1664525u + 1013904223u;
        if (*seen != (v ^ round)) {
            std::printf("mailbox round %u: consumer read %08x, expected %08x\n", round, *seen, v ^ round);
            ++failed;
        }
    }
    prod.wait_and_throw();
    sycl::free(data, prod);
    sycl::free(word, prod);
    sycl::free(seen, prod);
    std::printf("EventMailbox: 6 rounds across two queues of one card, %s\n", failed ? "FAIL (stale data)" : "PASS");
    return failed ? 1 : 0;
}

}  // namespace

int main() {
    try {
        dpct::select_device(0);
        sycl::queue& q = sycl_port::current_queue();
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::printf("Level Zero peer-access query (card 0 -> card 0; 1 yes, 0 no, -1 not asked): %d\n", sycl_port::ze_peer_access(q.get_device(), q.get_device()));
        int bad = 0;
        bad += check_q8(q, false);
        bad += check_q8(q, true);
        bad += check_mailbox(q);
        std::printf("%s\n", bad ? "FAILED" : "ALL PASS");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 2;
    }
}
