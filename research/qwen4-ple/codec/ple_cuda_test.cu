#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "ple_decode.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
using U8 = std::uint8_t;
using U16 = std::uint16_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr std::size_t max_file = 1u << 20;
constexpr std::size_t max_payload = 256u << 10;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void checked(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + " " + cudaGetErrorString(e));
}
#define CUDA_CHECK(call) checked((call), #call)

struct Fixture {
    std::vector<U8> file;
    std::vector<U16> lut, expected;
    std::vector<U64> offsets;
    std::vector<U32> status, a, b;
    U32 n, count, bytes, start;

    template<class T> std::vector<T> take(std::size_t& cursor, std::size_t number) const {
        require(cursor <= file.size() && number <= (file.size() - cursor) / sizeof(T), "short fixture");
        std::vector<T> values(number);
        std::memcpy(values.data(), file.data() + cursor, number * sizeof(T));
        cursor += number * sizeof(T);
        return values;
    }

    explicit Fixture(const char* path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        require(bool(in), "cannot open fixture");
        const std::streamoff length = in.tellg();
        require(length >= 8192 && length <= std::streamoff(max_file) && length % 4096 == 0,
                "bad fixture length");
        file.resize(std::size_t(length));
        in.seekg(0);
        require(bool(in.read(reinterpret_cast<char*>(file.data()), length)), "short read");
        require(std::memcmp(file.data(), "PLETST1\0", 8) == 0, "wrong magic");
        std::size_t cursor = 8;
        const auto header = take<U32>(cursor, 4);
        n = header[0]; count = header[1]; bytes = header[2]; start = header[3];
        require(n >= 3 && n <= 1024 && count >= 2 && count <= 1024, "unsafe counts");
        require(bytes > 0 && bytes <= max_payload && start % 4096 == 0 &&
                start <= file.size() && bytes <= file.size() - start, "unsafe payload");
        const auto widths = take<U8>(cursor, 256);
        lut = take<U16>(cursor, 2048);
        // Rebuild the 11-bit table independently of the Python generator.
        std::vector<U16> canonical(2048, 0);
        U32 next = 0;
        for (U8 w : widths) require(w <= 11, "illegal width");
        for (U32 bits = 1; bits <= 11; ++bits) {
            next <<= 1;
            for (U32 symbol = 0; symbol < 256; ++symbol) {
                if (widths[symbol] != bits) continue;
                require(next < (1u << bits), "oversubscribed canonical table");
                const U32 span = 1u << (11 - bits);
                std::fill_n(canonical.begin() + next * span, span, U16((bits << 8) | symbol));
                ++next;
            }
        }
        require(canonical == lut, "canonical LUT mismatch");
        offsets = take<U64>(cursor, n + 1);
        status = take<U32>(cursor, n);
        expected = take<U16>(cursor, std::size_t(n) * 128);
        a = take<U32>(cursor, count);
        b = take<U32>(cursor, count);
        require(cursor <= start && offsets.front() == 0 && offsets.back() == bytes &&
                std::is_sorted(offsets.begin(), offsets.end()), "invalid metadata");
        require(a[0] != b[0] && a[0] < n && b[0] < n &&
                std::memcmp(&expected[a[0] * 128], &expected[b[0] * 128], 256) != 0,
                "fixture cannot distinguish graph replays");
        require(status[0] == 0 && offsets[1] < 256, "expected first row compressed");
    }
};

// One page-aligned read-only mapping. Registration is attempted only for the
// bounded row payload. No file mapping ever needs write access.
struct Mapping {
    void* base = nullptr;
    std::size_t length = 0;
    bool open_readonly(const char* path, std::size_t size) {
        length = size;
#ifdef _WIN32
        HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER n{};
        HANDLE view = nullptr;
        if (GetFileSizeEx(file, &n) && U64(n.QuadPart) == size)
            view = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (!view) return false;
        base = MapViewOfFile(view, FILE_MAP_READ, 0, 0, size);
        CloseHandle(view);
#else
        int fd = open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat info{};
        if (fstat(fd, &info) == 0 && U64(info.st_size) == size)
            base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (base == MAP_FAILED) base = nullptr;
#endif
        return base != nullptr;
    }
    ~Mapping() {
        if (!base) return;
#ifdef _WIN32
        UnmapViewOfFile(base);
#else
        munmap(base, length);
#endif
    }
};

struct Source {
    Mapping mapping;
    void* host = nullptr;
    void* device = nullptr;
    bool registered = false;
    std::size_t pinned_bytes = 0;

    void open_source(const Fixture& f, const char* path, int ordinal, bool force_stage) {
        int supported = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrHostRegisterReadOnlySupported, ordinal));
        if (!force_stage && supported && mapping.open_readonly(path, f.file.size())) {
            auto* data = static_cast<U8*>(mapping.base) + f.start;
            require(std::memcmp(data, f.file.data() + f.start, f.bytes) == 0, "mapped input changed");
            const std::size_t pages = (std::size_t(f.bytes) + 4095u) & ~std::size_t(4095u);
            require(pages <= max_payload && pages <= f.file.size() - f.start, "unbounded registration");
            cudaError_t e = cudaHostRegister(data, pages, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
            if (e == cudaSuccess) {
                host = data;
                registered = true;
                e = cudaHostGetDevicePointer(&device, host, 0);
                if (e == cudaSuccess) {
                    pinned_bytes = pages;
                    return;
                }
                (void)cudaGetLastError();
                CUDA_CHECK(cudaHostUnregister(host));
                host = nullptr;
                registered = false;
            }
            std::fprintf(stderr, "read-only registration unavailable (%s), staging\n", cudaGetErrorString(e));
            (void)cudaGetLastError();
        } else {
            std::printf("staging_reason=%s\n", force_stage ? "forced" :
                        supported ? "file_mapping_unavailable" : "readonly_registration_unsupported");
        }
        // Only a bounded synthetic payload is staged, never the whole model.
        pinned_bytes = f.bytes;
        CUDA_CHECK(cudaHostAlloc(&host, pinned_bytes, cudaHostAllocMapped));
        std::memcpy(host, f.file.data() + f.start, f.bytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
    }
    ~Source() {
        if (registered) (void)cudaHostUnregister(host);
        else if (host) (void)cudaFreeHost(host);
    }
};

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(std::size_t n) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Buffer() { if (p) (void)cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Execution {
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Execution() {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (exec) (void)cudaGraphExecDestroy(exec);
        if (graph) (void)cudaGraphDestroy(graph);
        if (stream) (void)cudaStreamDestroy(stream);
    }
};

void run(const Fixture& f, const Source& src) {
    const auto capacity = std::max(f.n, f.count);
    Buffer<U64> offsets(f.n + 1);
    Buffer<U16> lut(2048), out(128 * (capacity + 2));
    Buffer<U32> ids(capacity), status(capacity + 2);
    Execution x;
    CUDA_CHECK(cudaStreamCreateWithFlags(&x.stream, cudaStreamNonBlocking));
    const auto stream = x.stream;
    auto upload = [&](void* dst, const void* source, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst, source, bytes, cudaMemcpyHostToDevice, stream));
    };
    upload(offsets.p, f.offsets.data(), (f.n + 1) * sizeof(U64));
    upload(lut.p, f.lut.data(), 4096);
    ple::Table table{static_cast<const U8*>(src.device), offsets.p, lut.p, f.bytes, f.n};
    auto launch = [&](const U32* selection, U32 count) {
        CUDA_CHECK(ple::decode(table, selection, count, out.p + 128, status.p + 1, stream));
    };
    unsigned cases = 0;
    auto verify = [&](const char* label, const std::vector<U32>& selection,
                      bool bulk = false, bool replay = false, U32 override_error = 0) {
        const U32 count = U32(selection.size());
        require(count <= capacity && (!replay || count == f.count), "case size");
        // Test the two guard rows and all unused bytes, including partial warps.
        std::vector<U16> want(128 * (capacity + 2), 0xa5a5), got(want.size());
        std::vector<U32> want_status(capacity + 2, 0xa5a5a5a5u), got_status(capacity + 2);
        for (U32 i = 0; i < count; ++i) {
            U32 id = selection[i];
            const U32 code = override_error ? override_error :
                             id >= f.n ? U32(ple::bad_id) : f.status[id];
            want_status[i + 1] = code;
            auto dest = want.begin() + 128 * (i + 1);
            if (code) std::fill_n(dest, 128, U16(0));
            else std::copy_n(f.expected.begin() + 128 * id, 128, dest);
        }
        CUDA_CHECK(cudaMemsetAsync(out.p, 0xa5, got.size() * sizeof(U16), stream));
        CUDA_CHECK(cudaMemsetAsync(status.p, 0xa5, got_status.size() * sizeof(U32), stream));
        if (!bulk) upload(ids.p, selection.data(), count * sizeof(U32));
        if (replay) CUDA_CHECK(cudaGraphLaunch(x.exec, stream));
        else launch(bulk ? nullptr : ids.p, count);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), out.p, got.size() * sizeof(U16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(got_status.data(), status.p, got_status.size() * sizeof(U32),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < got_status.size(); ++i) {
            if (got_status[i] != want_status[i]) {
                std::fprintf(stderr, "%s status[%zu]=%u expected=%u (includes guard)\n",
                             label, i, unsigned(got_status[i]), unsigned(want_status[i]));
                throw std::runtime_error("status mismatch");
            }
        }
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] != want[i]) {
                std::fprintf(stderr, "%s word[%zu]=%04x expected=%04x (includes guard)\n",
                             label, i, unsigned(got[i]), unsigned(want[i]));
                throw std::runtime_error("bit mismatch");
            }
        }
        std::printf("PASS %s count=%u\n", label, unsigned(count));
        ++cases;
    };

    std::vector<U32> order(f.n);
    std::iota(order.begin(), order.end(), 0u);
    verify("bulk", order, true);
    verify("gather", f.a);
    verify("single-packed", {0});
    U32 raw = 0;
    while (raw < f.n && (f.status[raw] || f.offsets[raw + 1] - f.offsets[raw] != 256)) ++raw;
    require(raw < f.n, "missing raw test row");
    verify("single-raw", {raw});
    verify("single-invalid-index", {0xffffffffu});

    // Capture once. No captured allocation or host pointer to the indices.
    // Each replay consumes the new values at the same device address.
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(ids.p, f.count);
    CUDA_CHECK(cudaStreamEndCapture(stream, &x.graph));
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&x.exec, x.graph, 0));
    verify("graph-A", f.a, false, true);
    verify("graph-B", f.b, false, true);
    verify("graph-A2", f.a, false, true);

    const U64 reversed = f.offsets[1] + 1;
    upload(offsets.p, &reversed, sizeof(reversed));
    verify("decreasing-offset", {0}, false, false, ple::bad_offset);
    upload(offsets.p, f.offsets.data(), sizeof(U64));
    const U64 outside = ~U64(0);
    upload(offsets.p + 1, &outside, sizeof(outside));
    verify("past-end-offset", {0}, false, false, ple::bad_offset);
    upload(offsets.p + 1, f.offsets.data() + 1, sizeof(U64));
    CUDA_CHECK(cudaMemsetAsync(lut.p, 0, 4096, stream));
    verify("invalid-LUT-prefix", {0}, false, false, ple::bad_code);
    CUDA_CHECK(cudaMemsetAsync(lut.p, 0xff, 4096, stream));
    verify("oversized-code", {0}, false, false, ple::bad_code);
    upload(lut.p, f.lut.data(), 4096);
    verify("graph-restored", f.b, false, true);
    std::printf("PASS cases=%u rows=%u graph_replays=4 guarded_outputs=1\n", cases, unsigned(f.n));
}
} // namespace

int main(int argc, char** argv) {
    try {
        require((argc == 3 || argc == 4) && (argc != 4 || std::strcmp(argv[3], "--staging") == 0),
                "usage: ple_cuda_test FILE DEVICE_ORDINAL [--staging]");
        char* tail = nullptr;
        const long selected = std::strtol(argv[2], &tail, 10);
        require(tail != argv[2] && !*tail && selected >= 0 && selected < 1024, "bad ordinal");
        const int ordinal = int(selected);
        const Fixture fixture(argv[1]);
        CUDA_CHECK(cudaSetDevice(ordinal));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, ordinal));
        require(prop.canMapHostMemory != 0, "mapped host memory unavailable");
        char pci[32] = {};
        CUDA_CHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
        std::printf("device=%d name=%s pci=%s sm=%d%d\n", ordinal, prop.name, pci, prop.major, prop.minor);
        Source src;
        src.open_source(fixture, argv[1], ordinal, argc == 4);
        std::printf("source=%s payload_bytes=%u pinned_bytes=%zu\n",
                    src.registered ? "readonly-file-map" : "bounded-mapped-staging",
                    unsigned(fixture.bytes), src.pinned_bytes);
        run(fixture, src);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
