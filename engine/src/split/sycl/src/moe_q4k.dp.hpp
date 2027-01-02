#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "sycl_port.hpp"
// Expert gate|up for Q4_K weights (included by kernels.cu after moe.cuh). A
// lane takes whole 64-value groups of a row (32 bytes of nibbles: low =
// sub-block 2g, high = 2g+1, plus the block's 16-byte header), three 16-byte
// loads per group (qdot.dp.hpp reads the same data in 2- and 4-byte pieces). Same
// arithmetic as qdot.dp.hpp's Q4_K dot: per sub-block d8 * (sc * dot(q, a)) and d8 *
// (m * sum(a)) on the quantized activations, then d * . - dmin * .
namespace {

constexpr int Q4K_THREADS = 256, Q4K_LPR = 8, Q4K_ROWS = Q4K_THREADS / Q4K_LPR;

// byte k (0..11) of the 12 scale bytes held in the header words y, z, w
__dpct_inline__ unsigned q4k_sbyte(const sycl::uint4 &h, int k) {
    const unsigned word = k < 4 ? h.y() : k < 8 ? h.z() : h.w();
    return (word >> (8 * (k & 3))) & 0xFFu;
}
// 6-bit scale and min of sub-block j (get_scale_min_k4)
__dpct_inline__ void q4k_scale_min(const sycl::uint4 &h, int j, float &sc,
                                   float &m) {
    if (j < 4) {
        sc = (float) (q4k_sbyte(h, j) & 63);
        m = (float) (q4k_sbyte(h, j + 4) & 63);
    } else {
        sc = (float) ((q4k_sbyte(h, j + 4) & 0xF) | ((q4k_sbyte(h, j - 4) >> 6) << 4));
        m = (float) ((q4k_sbyte(h, j + 4) >> 4) | ((q4k_sbyte(h, j) >> 6) << 4));
    }
}

// rows of N columns: N / 64 groups, Q4K_GPL per lane
constexpr int Q4K_GPL = N / 64 / Q4K_LPR;
static_assert(N % (64 * Q4K_LPR) == 0, "groups per lane");

// the lane's groups [I0, I1): their weights loaded together, then each token's dots in group order
template <int I0, int I1>

__dpct_inline__ void q4k_groups(const char *wrow, int lane8, int n,
                                const block_q8_1 *y, const int *ys,
                                int y_stride, float *tmp) {
    constexpr int G = I1 - I0;
    sycl::uint4 hdr[G], q0[G], q1[G];
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int g = lane8 + (I0 + ii) * Q4K_LPR, b = g >> 2, jg = g & 3;
        const char* blk = wrow + (size_t) b * 144;
        
        hdr[ii] = *reinterpret_cast<const sycl::uint4 *>(blk);
        
        q0[ii] = *reinterpret_cast<const sycl::uint4 *>(blk + 16 + 32 * jg);
        
        q1[ii] = *reinterpret_cast<const sycl::uint4 *>(blk + 32 + 32 * jg);
    }
#pragma unroll
    for (int ii = 0; ii < G; ++ii) {
        const int i = I0 + ii;
        const int g = lane8 + i * Q4K_LPR, b = g >> 2, jg = g & 3;
        const float d =
            sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                         (uint16_t)(hdr[ii].x() & 0xffff)))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        const float dmin =
            sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                         (uint16_t)(hdr[ii].x() >> 16)))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        float sc0, m0, sc1, m1;
        q4k_scale_min(hdr[ii], 2 * jg, sc0, m0);
        q4k_scale_min(hdr[ii], 2 * jg + 1, sc1, m1);
        const unsigned qw[8] = {q0[ii].x(), q0[ii].y(), q0[ii].z(), q0[ii].w(),
                                q1[ii].x(), q1[ii].y(), q1[ii].z(), q1[ii].w()};
        // rolled over the job's tokens: unrolled, the body repeats per token and the kernel no longer fits the
        // instruction cache it is fetched into cold at every launch
#pragma unroll 1
        for (int j = 0; j < n; ++j) {
            const block_q8_1* yb = y + (size_t) ys[j] * y_stride + b * 8 + jg * 2;
            // q8_1 blocks are 36 bytes with qs at offset 4: 4-byte loads
            const int* a0 = reinterpret_cast<const int*>(yb[0].qs);
            const int* a1 = reinterpret_cast<const int*>(yb[1].qs);
            int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const unsigned q = qw[w];
                const int al = a0[w], ah = a1[w];
                dl = dpct::dp4a((int)(q & 0x0F0F0F0Fu), al, dl);
                dh = dpct::dp4a((int)((q >> 4) & 0x0F0F0F0Fu), ah, dh);
                sl = dpct::dp4a(0x01010101, al, sl);
                sh = dpct::dp4a(0x01010101, ah, sh);
            }
            const float d8l = yb[0].ds[0], d8h = yb[1].ds[0];
            tmp[j] += d * (d8l * (sc0 * (float) dl) + d8h * (sc1 * (float) dh)) - dmin * (d8l * (m0 * (float) sl) + d8h * (m1 * (float) sh));
        }
    }
}

// the lane's groups in two passes, the second's loads after the first's dots (a compiler barrier between): all five
// held at once took the registers of 3 blocks an SM. Each token's sum takes the groups in the same order
template <int TT>
__dpct_inline__ void q4k_row(const char *wrow, int lane8, int n,
                             const block_q8_1 *y, const int *ys, int y_stride,
                             float *tmp) {
    constexpr int SPLIT = (Q4K_GPL + 1) / 2;
    q4k_groups<0, SPLIT>(wrow, lane8, n, y, ys, y_stride, tmp);
    
    asm volatile("" ::: "memory");
    q4k_groups<SPLIT, Q4K_GPL>(wrow, lane8, n, y, ys, y_stride, tmp);
}

// sd.rows: the launch's first sd_rows rows of blocks make the shared expert's swiglu and down, a q8s block or two each
// (one row of 14 blocks doing ~23 each took the launch 34 -> 61 us); first, so they start first (TT: the window's rows)
template <int TT>
void k_moe_gu_q4k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                          const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd,
                                                          int sd_rows, Job &jb,
                                                          int8_t *tq, float *td) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    static_assert(Q4K_THREADS == Q8S_THREADS,
                  "the shared expert's q8s blocks in the gate|up launch");
    if ((int)item_ct1.get_group(1) < sd_rows) {
        shexp_down_blocks<TT>(sd,
                              item_ct1.get_group(1) *
                                      item_ct1.get_group_range(2) +
                                  item_ct1.get_group(2),
                              sd_rows * item_ct1.get_group_range(2), tq, td);
        return;
    }
    const int ji = item_ct1.get_group(1) - sd_rows;
    if (ji >= *njobs) return;

    if (item_ct1.get_local_id(2) == 0) jb = jobs[ji];
    
    item_ct1.barrier();
    const int row = item_ct1.get_group(2) * Q4K_ROWS +
                    item_ct1.get_local_id(2) / Q4K_LPR,
              lane8 = item_ct1.get_local_id(2) % Q4K_LPR;
    const bool live = row < w.nrows;
    float tmp[TT] = {};
    if (live) q4k_row<TT>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, jb.n, y, jb.y, N / 32, tmp);
    job_store<Q4K_LPR, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// k_moe_gu_q4k for BigJobs: the job's pairs MAXT at a time through the row (re-reads of the row hit the caches)
void k_moe_gu_q4k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                              const block_q8_1* __restrict__ y, float* __restrict__ out,
                                                              BigJob &jb) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int ji = item_ct1.get_group(1);
    if (ji >= *njobs) return;

    load_bigjob(jb, jobs + ji);
    const int row = item_ct1.get_group(2) * Q4K_ROWS +
                    item_ct1.get_local_id(2) / Q4K_LPR,
              lane8 = item_ct1.get_local_id(2) % Q4K_LPR;
    const bool live = row < w.nrows;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = sycl::min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        if (live) q4k_row<MAXT>(moe_expert(w, jb.w) + (size_t) row * w.row_a, lane8, nb, y, jb.y + b0, N / 32, tmp);
        job_store<Q4K_LPR>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

void gu_q4k_launch(int T, const MoeW &w, const Job *jobs, const int *njobs,
                   int njobs_max, const block_q8_1 *y, float *out,
                   dpct::queue_ptr s, const ShexpDown &sd = ShexpDown{}) {
    if (w.ncols != N || w.row_a != (size_t) N / 256 * 144) throw std::runtime_error("moe gate|up q4_K: row layout");
    const int gx = (w.nrows + Q4K_ROWS - 1) / Q4K_ROWS, sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dpct::dim3 grid(gx, njobs_max + sd_rows);
    switch (T) {
        case 1: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(1 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(1 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<1>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 2: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(2 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(2 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<2>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 3: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(3 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(3 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<3>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 4: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(4 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(4 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<4>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 5: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(5 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(5 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<5>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 6: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(6 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(6 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<6>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 7: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(7 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(7 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<7>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 8: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(8 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(8 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<8>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 9: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(9 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(9 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<9>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 10: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(10 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(10 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<10>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 11: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(11 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(11 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<11>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 12: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(12 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(12 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<12>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 13: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(13 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(13 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<13>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 14: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(14 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(14 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<14>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 15: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(15 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(15 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<15>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        case 16: s->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<Job, 0> jb_acc_ct1(cgh);
            sycl::local_accessor<int8_t, 1> tq_acc_ct1(
                sycl::range<1>(16 * SH_MAXF), cgh);
            sycl::local_accessor<float, 1> td_acc_ct1(
                sycl::range<1>(16 * (SH_MAXF / 32)), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(grid * sycl::range<3>(1, 1, Q4K_THREADS),
                                  sycl::range<3>(1, 1, Q4K_THREADS)),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                    32)]] {
                    k_moe_gu_q4k<16>(
                        w, jobs, njobs, y, out, sd, sd_rows, jb_acc_ct1,
                        tq_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get(),
                        td_acc_ct1.get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
            break;
        default: throw std::runtime_error("moe gate|up q4_K: T out of range");
    }
}

}  // namespace
