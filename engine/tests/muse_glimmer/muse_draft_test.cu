// Compare all seven conditional next IDs and abstention with the Python
// reference. Generate cases using tools/evolution/muse_draft_replay.py.
#include "muse_draft.cuh"
#include <algorithm>
#include <iostream>

namespace d = strata::muse_glimmer::draft;
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&data, n*sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void put(const T* src, size_t n) {
        check(cudaMemcpy(data, src, n*sizeof(T), cudaMemcpyHostToDevice));
    }
};

struct Cases {
    int n = 0;
    std::vector<int32_t> ids;
    std::vector<int> lengths;
    std::vector<d::Prediction> expected;
    explicit Cases(const char* file) {
        static_assert(sizeof(d::Prediction) == 40);
        std::ifstream input(file, std::ios::binary);
        input.exceptions(std::ios::badbit | std::ios::failbit);
        auto read = [&](void* ptr, size_t bytes) { input.read(static_cast<char*>(ptr), bytes); };
        char magic[8];
        read(magic, sizeof(magic));
        read(&n, sizeof(n));
        if (std::memcmp(magic,"MGDTEST1",8) || n < 16 || n > 4096)
            throw std::runtime_error("bad case header");
        ids.resize(n*d::window);
        lengths.resize(n);
        expected.resize(n);
        for (int i = 0; i < n; ++i) {
            int& count = lengths[i];
            read(&count, sizeof(count));
            if (count < 1 || count > d::window) throw std::runtime_error("bad prefix length");
            auto* p = ids.data()+i*d::window;
            read(p, count*sizeof(int32_t));
            for (int j = 0; j < count; ++j)
                if (p[j] < 0 || p[j] >= d::vocab) throw std::runtime_error("bad context ID");
            read(&expected[i], sizeof(d::Prediction));
            if (!std::isfinite(expected[i].margin) ||
                expected[i].offered != int(expected[i].margin > 0) || expected[i].ids[0] != p[count-1])
                throw std::runtime_error("bad golden result");
        }
        if (input.peek() != EOF) throw std::runtime_error("trailing bytes");
    }
};

void validate(int device, const Cases& cases, const d::Network& weights) {
    check(cudaSetDevice(device));
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device));
    DeviceBuffer<d::Network> net(1);
    DeviceBuffer<int32_t> prefixes(cases.ids.size());
    DeviceBuffer<int> lengths(cases.n);
    DeviceBuffer<d::Prediction> out(cases.n);
    net.put(&weights,1);
    prefixes.put(cases.ids.data(), cases.ids.size());
    lengths.put(cases.lengths.data(), cases.n);
    d::predict<<<cases.n,d::slots*32>>>(net.data,prefixes.data,d::window,lengths.data,
                                         0,d::vocab,out.data,0.f);
    check(cudaGetLastError());
    std::vector<d::Prediction> got(cases.n);
    check(cudaMemcpy(got.data(),out.data,cases.n*sizeof(d::Prediction),cudaMemcpyDeviceToHost));
    float worst = 0;
    int offered = 0, mismatches = 0;
    for (int i = 0; i < cases.n; ++i) {
        const auto& a = cases.expected[i];
        const auto& b = got[i];
        worst = std::max(worst, std::fabs(a.margin-b.margin));
        offered += b.offered;
        if (!std::isfinite(b.margin) || std::fabs(a.margin-b.margin)>0.0001f ||
            a.offered != b.offered || std::memcmp(a.ids,b.ids,sizeof(a.ids))) {
            if (mismatches++ < 3) {
                std::cerr << "case " << i << " margins " << a.margin << " " << b.margin << " ids";
                for (int j=0;j<d::rows;++j) std::cerr << ' ' << a.ids[j] << '/' << b.ids[j];
                std::cerr << '\n';
            }
        }
    }
    std::cout << props.name << " SM " << props.major << props.minor << " tested " << cases.n
              << " offered " << offered << " mismatches " << mismatches
              << " maximum margin error " << worst << '\n';
    if (mismatches || !offered || offered == cases.n) throw std::runtime_error("failed GPU replay");
    if (d::run(net.data,prefixes.data,0,d::vocab,out.data) != cudaErrorInvalidValue)
        throw std::runtime_error("invalid prefix accepted");
    if (d::run(net.data,prefixes.data,d::window+1,d::vocab,out.data) != cudaErrorInvalidValue)
        throw std::runtime_error("overlong prefix accepted");
}
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: muse_draft_test proposal.mgd cases.bin");
    const auto weights = d::read(argv[1]);
    const Cases cases(argv[2]);
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("no devices");
    for (int i = 0; i < count; ++i) validate(i, cases, weights);
    std::cout << "ALL PASSED\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
