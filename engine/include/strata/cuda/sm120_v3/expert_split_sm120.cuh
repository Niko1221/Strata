#pragma once
// expert_split_sm120.cuh — how much of every missing expert should the CPU compute on this machine? Measured at start-up, with the engine that will do the
// work: no table of processors, because host memory, link, cores and a container's quota all count.
//
//   offload::Split split;
//   offload::measure_split(shape, act, limit, book1, book2, wide, whole, count, engine_cfg, &split);        // 1 to 4 s per pair of formats
//   shape.cpu_blocks = split.cpu_blocks;                                                               // then cut() the experts and start the step
//   offload::Streaming way;
//   offload::measure_stream(shape, act, limit, book1, book2, whole, count, engine_cfg, 2, &way);        // under a second: doorbell or which pull kernel?
//   way.apply(&step_config);
//
// For every possible cut it lets the CPU compute its part of two experts while DMA copies move the other part, both at the same time as in the step, and
// takes the cut with the smallest time until both are done. Four passes over all cuts, a median in each; the mean of the two better medians counts. Ties within
// 2% go to the smaller CPU part. Nothing else may run on the card or the link. Before each median the engine works for 60 ms, because processors that were idle
// need up to 40 ms to reach their full clock (measured; without this the choice was wrong on a desktop with the governor "powersave"). With more than 8 blocks
// only every second cut is tried.
//
// IT CAN CHOOSE WRONGLY if other programs use the processors meanwhile: on a desktop where compilers were running it once took 0 of 6 blocks instead of 3 of 6
// and gave the whole gain away. Repeating it helps against short disturbances only. An engine should measure again when its steps take much longer than at first.
// Not contained: the card's own computing of its part (a few us per expert).

// measure_stream() runs the step itself, with every pick missing and without its weight kernels, once per way to bring the card's part over. Which way is best depends on
// the link, on the size of the experts and on the CPU's part: with one token and nothing for the CPU a pull kernel won by 5% on PCIe 4.0 and by 17% on PCIe 5.0 (Qwen4), with
// a CPU part or many missing experts mostly the doorbell.

#include "expert_step_sm120.cuh"

namespace strata::cuda::sm120_v3::offload {

struct Split {
    int cpu_blocks = 0;
    std::vector<int> cuts;    // that were tried: blocks on the CPU
    std::vector<double> us;   // their times, two missing experts
    double seconds = 0;       // that the measurement took
};

// whole[count]: some real experts as they lie on the card (gate rows, up rows, W2 at offset2); at least 4, better 16.
inline cudaError_t measure_split(LayerShape s, moe::Activation act, float limit, const cpu::Codebook* book1, const cpu::Codebook* book2, bool wide, const std::uint8_t* const* whole, int count, const cpu::EngineConfig& cfg,
                                 Split* out, std::size_t pool_bytes = std::size_t{512} << 20, int rounds = 24) {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point begin = Clock::now();
    const int blocks = s.hidden / 256, per_request = 2;
    if (blocks < 1 || count < per_request || !whole || !out) return cudaErrorInvalidValue;
    const cpu::LooseAffinity loose(cfg.cpus);  // this thread spins below: not on a core of the engine
    s.cpu_blocks = 0;
    const std::size_t largest = parts_of(s, act).whole + 1024;
    const int n = static_cast<int>(pool_bytes / largest) / count * count;  // a pool larger than most caches: the weights have to come from memory
    if (n < 2 * count) return cudaErrorInvalidValue;
    std::uint8_t *pool = nullptr, *ring_memory = nullptr, *card = nullptr;
    std::uint32_t *word = nullptr, *there = nullptr;
    cudaStream_t copy = nullptr;
    cpu::ExpertShape x;
    x.f1 = s.f1;
    x.f2 = s.f2;
    x.k1 = s.k1;
    x.n2 = s.n2;
    x.act = act == moe::Activation::kSwiGLU ? cpu::Activation::kSwiGLU : cpu::Activation::kReLU2;
    x.limit = limit;
    x.book1 = book1;
    x.book2 = book2;
    x.wide = wide;
    const cpu::RingLayout lay = cpu::ring_layout(x);
    cpu::Ring ring;
    ring.slots = 16;
    const std::size_t ring_bytes = ring.slots * (lay.mail_bytes + lay.reply_bytes);
    cudaError_t e = cudaHostAlloc(&pool, n * largest, cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaHostAlloc(&ring_memory, ring_bytes, cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaHostAlloc(&word, 256, cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaMalloc(&card, per_request * largest);
    if (e == cudaSuccess) e = cudaMalloc(&there, 4);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking);
    Split result;
    std::vector<cpu::ExpertWeights> weights(static_cast<std::size_t>(n));
    for (int c = 0; c <= blocks; c += blocks > 8 ? 2 : 1) result.cuts.push_back(c);
    const int tried = static_cast<int>(result.cuts.size());
    std::vector<std::vector<double>> seen(result.cuts.size());
    for (int turn = 0; e == cudaSuccess && turn < 4 * tried; ++turn) {
        const int at = turn % (2 * tried), which = at < tried ? at : 2 * tried - 1 - at, cut_at = result.cuts[static_cast<std::size_t>(which)];  // up, down, up, down
        s.cpu_blocks = cut_at;
        const Parts p = parts_of(s, act);
        for (int i = 0; i < n; ++i) {
            if (i < count) cut(s, p, whole[i], pool + i * p.host);
            else std::memcpy(pool + i * p.host, pool + (i % count) * p.host, p.host);
            weights[i] = cpu_part(s, p, pool + i * p.host);
        }
        std::memset(ring_memory, 0, ring_bytes);
        ring.mail = ring_memory;
        ring.reply = ring_memory + ring.slots * lay.mail_bytes;
        cpu::ExpertEngine engine;
        x.hidden = 256 * std::max(1, cut_at);
        if (cut_at > 0 && !engine.start(x, weights.data(), 1, n, ring, cfg)) {
            e = cudaErrorNotSupported;
            break;
        }
        volatile std::uint32_t* landed = word + 32;
        *landed = 0;
        std::vector<double> us;
        std::uint32_t pick = 12345;
        const Clock::time_point warm = Clock::now() + std::chrono::milliseconds(cut_at > 0 ? 60 : 2);
        for (int r = 1; e == cudaSuccess && static_cast<int>(us.size()) < rounds; ++r) {
            std::uint8_t* mail = ring.mail + (r & (ring.slots - 1)) * lay.mail_bytes;
            cpu::Ask* ask = reinterpret_cast<cpu::Ask*>(mail + lay.ask);
            std::memset(mail + lay.scale, 0, lay.mail_bytes - lay.scale);
            for (int i = 0; i < s.k1 * (wide ? 2 : 1); ++i) mail[lay.q + i] = static_cast<std::uint8_t>((i * 37 + r) % 251 & (wide && i % 2 ? 0x3F : 0x7F));
            for (int i = 0; i < s.k1 / 32; ++i) reinterpret_cast<float*>(mail + lay.scale)[i] = 1e-4f;
            int who[per_request];
            for (int i = 0; i < per_request; ++i) {
                pick = pick * 1664525u + 1013904223u;
                who[i] = static_cast<int>((static_cast<std::uint64_t>(pick) * n) >> 32);
                ask[i].expert = who[i];
                ask[i].tokens = 1;
                ask[i].gate[0] = 0.1f;
            }
            cpu::MailHead* head = reinterpret_cast<cpu::MailHead*>(mail);
            head->layer = 0;
            head->tokens = 1;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            const Clock::time_point t0 = Clock::now();
            if (cut_at > 0) head->header = static_cast<std::uint64_t>(r) << 32 | per_request;
            if (cut_at < blocks) {
                for (int i = 0; e == cudaSuccess && i < per_request; ++i) e = cudaMemcpyAsync(card + i * largest, pool + who[i] * p.host + p.cpu_bytes, p.host - p.cpu_bytes, cudaMemcpyHostToDevice, copy);
                word[0] = static_cast<std::uint32_t>(r);
                if (e == cudaSuccess) e = cudaMemcpyAsync(there, word, 4, cudaMemcpyHostToDevice, copy);
                if (e == cudaSuccess) e = cudaMemcpyAsync(word + 32, there, 4, cudaMemcpyDeviceToHost, copy);
            }
            const volatile std::uint32_t* flag = reinterpret_cast<const volatile std::uint32_t*>(ring.reply + (r & (ring.slots - 1)) * lay.reply_bytes + lay.flag);
            while (e == cudaSuccess && ((cut_at > 0 && *flag != static_cast<std::uint32_t>(r)) || (cut_at < blocks && *landed != static_cast<std::uint32_t>(r)))) {
                _mm_pause();
                if (Clock::now() - t0 > std::chrono::seconds(2)) e = cudaErrorTimeout;
            }
            if (t0 > warm) us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        if (us.empty()) break;
        std::sort(us.begin(), us.end());
        seen[static_cast<std::size_t>(which)].push_back(us[us.size() / 2]);
    }
    if (copy) {
        cudaStreamSynchronize(copy);
        cudaStreamDestroy(copy);
    }
    cudaFree(card);
    cudaFree(there);
    cudaFreeHost(pool);
    cudaFreeHost(ring_memory);
    cudaFreeHost(word);
    if (e != cudaSuccess) return e;
    for (std::vector<double>& v : seen) {
        if (v.size() < 2) return cudaErrorUnknown;
        std::sort(v.begin(), v.end());
        result.us.push_back(0.5 * (v[0] + v[1]));
    }
    const double best = *std::min_element(result.us.begin(), result.us.end());
    std::size_t first = 0;
    while (result.us[first] > 1.02 * best) ++first;
    result.cpu_blocks = result.cuts[first];
    result.seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    *out = result;
    return cudaSuccess;
}

struct StreamWay {
    bool doorbell = true;
    int ctas = 0, warps = 0;  // of the pull kernel
    double us = 0;            // per layer
};
struct Streaming {
    StreamWay best;
    std::vector<StreamWay> tried;
    void apply(StepConfig* c) const {
        c->doorbell = best.doorbell;
        if (!best.doorbell) c->pull_ctas = best.ctas, c->pull_warps = best.warps;
    }
};
// s: with its cpu_blocks. missing: different missing experts per layer that count (2 is typical for one token). whole, count: as for measure_split().
inline cudaError_t measure_stream(const LayerShape& s, moe::Activation act, float limit, const cpu::Codebook* book1, const cpu::Codebook* book2, const std::uint8_t* const* whole, int count, const cpu::EngineConfig& cfg, int missing, Streaming* out) {
    constexpr int kLayers = 4, kExpertsHere = 64, kRounds = 24;
    const Parts p = parts_of(s, act);
    if (missing < 1 || missing > 32 || count < 1 || !whole || !out) return cudaErrorInvalidValue;
    Streaming result;
    if (p.gpu1 == 0) return *out = result, cudaSuccess;  // the CPU does everything
    const cpu::LooseAffinity loose(cfg.cpus);
    std::uint8_t* pool = nullptr;
    std::int32_t *ids = nullptr, *ids_host = nullptr;
    float *gates = nullptr, *y = nullptr;
    std::int16_t* q = nullptr;
    Q81Meta* meta = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t a = nullptr, b = nullptr;
    const std::size_t picks = static_cast<std::size_t>(kLayers) * missing;
    cudaError_t e = cudaHostAlloc(&pool, kLayers * kExpertsHere * p.host, cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaHostAlloc(&ids_host, picks * 4, cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaMalloc(&ids, picks * 4);
    if (e == cudaSuccess) e = cudaMalloc(&gates, picks * 4);
    if (e == cudaSuccess) e = cudaMalloc(&y, static_cast<std::size_t>(s.n2) * 4);
    if (e == cudaSuccess) e = cudaMalloc(&q, static_cast<std::size_t>(s.k1) * 2);
    if (e == cudaSuccess) e = cudaMalloc(&meta, static_cast<std::size_t>(s.k1 / 32) * sizeof(Q81Meta));
    if (e == cudaSuccess) e = cudaMemset(gates, 0, picks * 4);
    if (e == cudaSuccess) e = cudaMemset(q, 0, static_cast<std::size_t>(s.k1) * 2);
    if (e == cudaSuccess) e = cudaMemset(meta, 0, static_cast<std::size_t>(s.k1 / 32) * sizeof(Q81Meta));
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&a, cudaEventBlockingSync);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&b, cudaEventBlockingSync);
    std::vector<const std::uint8_t*> host;
    for (int i = 0; e == cudaSuccess && i < kLayers * kExpertsHere; ++i) {
        std::uint8_t* to = pool + static_cast<std::size_t>(i) * p.host;
        if (i < count) cut(s, p, whole[i], to);
        else std::memcpy(to, pool + static_cast<std::size_t>(i % count) * p.host, p.host);
        host.push_back(to);
    }
    Model m;
    m.layers = kLayers, m.experts = kExpertsHere, m.top_k = missing;
    m.shape.assign(kLayers, s);
    m.act = act, m.act_limit = limit;
    m.score = Router::kSoftmax;
    m.book[static_cast<int>(s.f1)] = book1;
    m.book[static_cast<int>(s.f2)] = book2;
    struct NoKernels {  // the weight kernels are the same for every way
        cudaError_t operator()(int, const GroupedGemv<ActQ16>&, cudaStream_t, bool) const { return cudaSuccess; }
        cudaError_t operator()(int, const GroupedGemv<HiddenRows>&, cudaStream_t, bool) const { return cudaSuccess; }
    };
    for (const StreamWay& w : {StreamWay{true, 0, 0}, StreamWay{false, 4, 2}, StreamWay{false, 8, 2}, StreamWay{false, 16, 2}, StreamWay{false, 32, 2}, StreamWay{false, 64, 2}}) result.tried.push_back(w);
    std::uint32_t pick = 777;
    for (int turn = 0; e == cudaSuccess && turn < 2 * static_cast<int>(result.tried.size()); ++turn) {  // every way twice, up and down
        const int ways = static_cast<int>(result.tried.size()), at = turn < ways ? turn : 2 * ways - 1 - turn;
        StreamWay& w = result.tried[static_cast<std::size_t>(at)];
        StepConfig c;
        c.engine = cfg;
        c.doorbell = w.doorbell;
        if (!w.doorbell) c.pull_ctas = w.ctas, c.pull_warps = w.warps;
        OffloadStep<ActQ16> step;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        if ((e = step.init(m, c, host.data())) != cudaSuccess) break;
        if ((e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)) != cudaSuccess) break;
        e = step.begin(stream);
        for (int l = 0; e == cudaSuccess && l < kLayers; ++l) e = step.layer_chosen(stream, l, 1, ids + l * missing, gates + l * missing, ActQ16{q, meta}, y, NoKernels{});
        const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
        if (e == cudaSuccess) e = ended;
        if (e == cudaSuccess) e = cudaGraphInstantiate(&exec, graph, 0);
        std::vector<double> us;
        const auto warm = std::chrono::steady_clock::now() + std::chrono::milliseconds(s.cpu_blocks > 0 ? 40 : 2);  // see measure_split()
        while (e == cudaSuccess && static_cast<int>(us.size()) < kRounds) {
            for (int l = 0; l < kLayers; ++l) {
                pick = pick * 1664525u + 1013904223u;
                for (int k = 0; k < missing; ++k) ids_host[l * missing + k] = static_cast<int>((pick >> 8) % (kExpertsHere - missing)) + k;  // different and ascending
            }
            e = cudaMemcpyAsync(ids, ids_host, picks * 4, cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = cudaEventRecord(a, stream);
            if (e == cudaSuccess) e = step.launch_step(exec, stream);
            if (e == cudaSuccess) e = cudaEventRecord(b, stream);
            if (e == cudaSuccess) e = cudaEventSynchronize(b);
            float ms = 0;
            if (e == cudaSuccess) e = cudaEventElapsedTime(&ms, a, b);
            if (std::chrono::steady_clock::now() > warm) us.push_back(1e3 * ms / kLayers);
        }
        if (e == cudaSuccess) e = step.health();
        cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (e != cudaSuccess) break;
        std::sort(us.begin(), us.end());
        const double mid = us[us.size() / 2];
        w.us = w.us == 0 ? mid : std::min(w.us, mid);
    }
    if (stream) cudaStreamSynchronize(stream), cudaStreamDestroy(stream);
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
    for (void* v : {static_cast<void*>(ids), static_cast<void*>(gates), static_cast<void*>(y), static_cast<void*>(q), static_cast<void*>(meta)}) cudaFree(v);
    cudaFreeHost(pool);
    cudaFreeHost(ids_host);
    if (e != cudaSuccess) return e;
    // The doorbell stays unless a pull kernel is at least 7% faster here. The hits, which run beside the misses in a real step, are not in this measurement, and with the
    // doorbell their branch starts earlier: a pull kernel that won by 3 to 5% here lost by up to 5% in the whole step (NemoChonk, RTX 5070, 4 and 8 tokens).
    StreamWay pull = result.tried[1];
    for (std::size_t i = 2; i < result.tried.size(); ++i) if (result.tried[i].us < pull.us) pull = result.tried[i];
    result.best = pull.us < 0.93 * result.tried[0].us ? pull : result.tried[0];
    *out = result;
    return cudaSuccess;
}

}  // namespace strata::cuda::sm120_v3::offload
