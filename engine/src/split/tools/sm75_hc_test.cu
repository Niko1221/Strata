#define FNX_KPART 3
#include "../src/kernels.cu"

#include <random>

namespace fnx {
// Part 0 owns the registry in production.
std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> twins;
    return twins;
}
}

namespace {
using namespace fnx;

void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    check(cudaMalloc(&device, host.size() * sizeof(T)));
    check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

template <class T>
std::vector<T> download(const T* device, size_t n) {
    std::vector<T> host(n);
    if (n) check(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

double relative_l2(const std::vector<float>& ref, const std::vector<float>& out, float max_abs) {
    double error = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double diff = double(ref[i]) - out[i];
        require(std::isfinite(diff) && std::abs(diff) <= max_abs, "HC absolute or finite-value check failed");
        error += diff * diff;
        norm += double(ref[i]) * ref[i];
    }
    return std::sqrt(error / std::max(norm, 1.e-30));
}

std::vector<float> dequantize(const std::vector<block_q8_1>& q, const std::vector<float>& mixed,
                              const std::vector<int8_t>& twin, const std::vector<float>& scale) {
    std::vector<float> values(mixed.size());
    for (size_t b = 0; b < q.size(); ++b) {
        const float dq = __low2float(q[b].ds);
        float sum = 0.f;
        for (int lane = 0; lane < 32; ++lane) {
            const size_t i = b * 32 + lane;
            sum += mixed[i];
            values[i] = dq * q[b].qs[lane];
            if (!twin.empty()) require(twin[i] == q[b].qs[lane] && scale[b] == dq, "HC Q8 twin mismatch");
        }
        require(std::abs(__high2float(q[b].ds) - sum) <= 1.e-3f * std::max(1.f, std::abs(sum)),
                "HC Q8 sum mismatch");
    }
    return values;
}

void run(int dev) {
    check(cudaSetDevice(dev));
    std::mt19937 random(91);
    const auto floats = [&](size_t n, float scale) {
        std::vector<float> values(n);
        for (auto& x : values) x = (int(random() % 2001) - 1000) * scale;
        return values;
    };
    const auto weights = [&] {
        std::vector<int8_t> codes(size_t(LR) * D);
        for (auto& x : codes) x = int(random() % 256) - 128;
        return Q8S{upload(codes), upload(std::vector<uint16_t>(codes.size() / 32, __half_as_ushort(__float2half(.0002f))))};
    };
    const Q8S down = weights(), up = weights();
    const auto initial = floats(MAXT * D, .001f);
    auto* bo = upload(floats(MAXT * N, .0001f));
    auto* prev = upload(floats(MAXT * HC, .001f));
    auto* norm = upload(floats(D, .001f));
    std::vector<uint16_t> bf16(HC * D);
    const auto iw = floats(bf16.size(), .00001f);
    for (size_t i = 0; i < bf16.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &iw[i], sizeof(bits));
        bf16[i] = bits >> 16;
    }
    auto* injection = upload(bf16);
    struct Buffers {
        float *r, *mix, *inj, *scratch, *scale;
        unsigned* err;
        block_q8_1* q;
        int8_t* twin;
    };
    Buffers buffers[2];
    for (auto& b : buffers) {
        b = {upload(initial), upload(std::vector<float>(MAXT * N)), upload(std::vector<float>(MAXT * HC)),
             upload(std::vector<float>(hc_scratch_floats(MAXT))), upload(std::vector<float>(MAXT * N / 32)),
             upload(std::vector<unsigned>(1)), upload(std::vector<block_q8_1>(MAXT * N / 32)),
             upload(std::vector<int8_t>(MAXT * N))};
        hc_prepare(b.scratch);
    }

    for (int T : {2, 3, 4, 5, 6}) {
        for (bool write : {false, true}) {
            for (bool inject : {false, true}) {
                for (int q_mode : {0, 1, 2}) {
                    const std::vector<float> untouched(MAXT * HC, 123.f);
                    q8_twins().clear();
                    for (int i = 0; i < 2; ++i) {
                        auto& b = buffers[i];
                        check(cudaMemcpy(b.r, initial.data(), initial.size() * sizeof(float), cudaMemcpyHostToDevice));
                        check(cudaMemcpy(b.inj, untouched.data(), untouched.size() * sizeof(float), cudaMemcpyHostToDevice));
                        if (q_mode == 2) q8_twins().push_back({reinterpret_cast<const char*>(b.q),
                                                             q8_1_bytes(N) * MAXT, b.twin, b.scale});
                        hc_read_impl(b.r, write ? bo : nullptr, prev, norm, down, up, inject ? injection : nullptr,
                                     1.e-6f, b.mix, b.inj, b.scratch, b.err, T, nullptr, q_mode ? b.q : nullptr, i == 1);
                        check(cudaDeviceSynchronize());
                        require(download(b.err, 1)[0] == 0, "HC barrier error");
                    }

                    const auto residual = download(buffers[1].r, MAXT * D);
                    require(residual == (write ? download(buffers[0].r, MAXT * D) : initial), "HC writeback mismatch");
                    const auto inj = download(buffers[1].inj, MAXT * HC);
                    require(inj == (inject ? download(buffers[0].inj, MAXT * HC) : untouched), "HC injection mismatch");
                    const auto ref = download(buffers[0].mix, T * N), out = download(buffers[1].mix, T * N);
                    require(relative_l2(ref, out, 1.e-5f) <= 2.e-5, "HC mixed output mismatch");
                    if (q_mode) {
                        const auto read_q = [&](const Buffers& b, const std::vector<float>& mixed) {
                            return dequantize(download(b.q, T * N / 32), mixed, download(b.twin, q_mode == 2 ? T * N : 0),
                                              download(b.scale, q_mode == 2 ? T * N / 32 : 0));
                        };
                        require(relative_l2(read_q(buffers[0], ref), read_q(buffers[1], out), .01f) <= 1.e-3,
                                "HC Q8 dequantized output mismatch");
                    }
                }
            }
        }
    }
    q8_twins().clear();
    for (const auto& b : buffers) {
        check(cudaFree(b.r)); check(cudaFree(b.mix)); check(cudaFree(b.inj)); check(cudaFree(b.scratch));
        check(cudaFree(b.scale)); check(cudaFree(b.err)); check(cudaFree(b.q)); check(cudaFree(b.twin));
    }
    check(cudaFree(down.q)); check(cudaFree(down.d)); check(cudaFree(up.q)); check(cudaFree(up.d));
    check(cudaFree(bo)); check(cudaFree(prev)); check(cudaFree(norm)); check(cudaFree(injection));
    std::printf("SM75 HC parity passed on device %d\n", dev);
}
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    bool found = false;
    try {
        for (int dev = 0; dev < count; ++dev) {
            cudaDeviceProp props{};
            check(cudaGetDeviceProperties(&props, dev));
            if (props.major == 7 && props.minor == 5) {
                run(dev);
                found = true;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return found ? 0 : 77;
}
