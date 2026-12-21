// Windows CPU-only test. No model or GPU required.
#include "muse_expert_overlay.hpp"
#include "muse_file_guard.hpp"
#include <filesystem>
#include <numeric>

namespace {
using namespace strata;
using namespace strata::muse_glimmer;
using namespace strata::muse_glimmer::expert_overlay;

template<class Test>
void rejected(Test test) {
    try { test(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid overlay accepted");
}

// Describe the real dimensions in memory without creating a sparse model file.
struct Fixture {
    Identity source{"1a2b3c4d-0000001a0000001b", 133000000000000123ull};
    std::vector<TensorInfo> tensors;
    std::vector<uint8_t> data;
    size_t directory = 0;
    uint64_t bytes = 0;

    template<class T>
    void put(T value) {
        const auto* p = reinterpret_cast<const uint8_t*>(&value);
        data.insert(data.end(), p, p + sizeof value);
    }
    void text(const std::string& s) {
        put<uint64_t>(s.size());
        data.insert(data.end(), s.begin(), s.end());
    }
    void key(const std::string& name, uint32_t type) {
        text(name);
        put(type);
    }
    explicit Fixture(const std::vector<int64_t>& layers) {
        std::string list;
        for (auto layer : layers) {
            if (!list.empty()) list += ',';
            list += std::to_string(layer);
            const auto stem = "blk." + std::to_string(layer) + ".ffn_";
            for (const std::string role : {"down", "gate", "up"}) {
                TensorInfo t{stem + role + "_exps.weight", {6656, 4992, 4}, 8, tensors.size() * stack_bytes};
                if (role == "down") std::swap(t.shape[0], t.shape[1]);
                tensors.push_back(t);
            }
        }
        put<uint32_t>(0x46554747);
        put<uint32_t>(3);
        put<uint64_t>(tensors.size());
        put<uint64_t>(9);
        key("general.architecture", 8);
        text("muse-glimmer");
        key("general.alignment", 4);
        put<uint32_t>(32);
        key("strata.muse.overlay.version", 4);
        put<uint32_t>(1);
        key("strata.muse.overlay.source_sha256", 8);
        text("6d8dd38f476e2647cb8b5cb354e76758747fdefd227cdbf57ae13095835b0d1c");
        key("strata.muse.overlay.source_bytes", 10);
        put<uint64_t>(29'618'511'808ull);
        key("strata.muse.overlay.layers", 8);
        text(list);
        key("strata.muse.overlay.source_file_id", 8);
        text(source.file_id);
        key("strata.muse.overlay.source_mtime", 10);
        put(source.mtime);
        key("strata.muse.overlay.overlay_bytes", 10);
        const auto size_at = data.size();
        put<uint64_t>(0);
        directory = data.size();
        for (const auto& tensor : tensors) {
            text(tensor.name);
            put<uint32_t>(3);
            for (auto dim : tensor.shape) put(dim);
            put(tensor.type);
            put(tensor.offset);
        }
        while (data.size() % 32) data.push_back(0);
        bytes = data.size() + tensors.size() * (4ull * 4992 * 6656 / 32 * 34);
        std::memcpy(data.data() + size_at, &bytes, sizeof bytes);
    }
    auto read() const { return validate_header(data, bytes, source, tensors); }
};

void test_header() {
    for (auto list : {"", "1,", ",1", "2,1", "0,0", "1,,2", "04", "52", "-0", "0, 1", "+1", "12x"})
        rejected([&] { parse_layers(list); });
    std::vector<int64_t> all(52);
    std::iota(all.begin(), all.end(), 0);
    require(Fixture(all).read() == all, "maximum layer list");
    Fixture f({0, 17, 51});
    require(f.read() == std::vector<int64_t>{0, 17, 51}, "sparse layer list");
    const auto name = f.directory + 8;
    const auto dim_count = name + f.tensors.front().name.size();
    // Bad magic, version, counts, string lengths, metadata type, byte count,
    // tensor name, rank, shape, Q8_0 type, and a 32-byte gap in the first offset.
    for (size_t pos : std::vector<size_t>{0, 4, 8, 16, 31, 32 + 20, f.directory - 8, name, dim_count,
                                          dim_count + 4, dim_count + 28, dim_count + 32}) {
        f.data.at(pos) ^= 32;
        rejected([&] { f.read(); });
        f.data.at(pos) ^= 32;
    }
    ++f.source.mtime;
    rejected([&] { f.read(); });
    --f.source.mtime;
    ++f.source.file_id[0];
    rejected([&] { f.read(); });
    --f.source.file_id[0];
    f.tensors.front().type = 12;
    rejected([&] { f.read(); });
    f.tensors.front().type = 8;
    std::swap(f.tensors[0], f.tensors[1]);
    rejected([&] { f.read(); });
    std::swap(f.tensors[0], f.tensors[1]);
    f.data.pop_back();
    rejected([&] { f.read(); });
    validate_hashes(std::string(192, 'b'), 3);
    rejected([] { validate_hashes(std::string(64, 'A'), 1); });
    rejected([] { validate_hashes(std::string(192, 'c') + "\n", 3); });
    rejected([] { validate_hashes(std::string(64, '0'), 2); });
}

void test_transfer() {
    uint8_t data[34]{};
    std::iota(std::begin(data), std::end(data), uint8_t{0});
    const std::string digest = "14cdbf171499f86bd18b262243d669067efbdbb5431a48289cf02f2b5448b3d4";
    Sha256 hash;
    hash.add(data, 3);
    hash.add(data + 3, 31);
    require(hash.finish() == digest, "multi-chunk SHA-256");
    const auto path = std::filesystem::temp_directory_path() /
        ("muse-overlay-" + std::to_string(GetCurrentProcessId()) + ".bin");
    FILE* out = _wfopen(path.c_str(), L"wbx");
    require(out != nullptr, "create fixture");
    struct Cleanup {
        const std::filesystem::path& path;
        ~Cleanup() { DeleteFileW(path.c_str()); }
    } cleanup{path};
    const auto n = std::fwrite(data, 1, sizeof data, out);
    require(!std::fclose(out) && n == sizeof data, "write fixture");
    MuseFileGuard files;
    require(files.protect(path), "could not protect the fixture");
    const auto handle = files.shards().at(0);
    require(identity(handle).file_id.size() == 25, "invalid NTFS identity");
    DirectRead reader;
    const TensorInfo info{"synthetic", {32, 1, 1}, 8, 0};
    Stack stack{&info, digest};
    size_t received = 0;
    auto sink = [&](const uint8_t* p, size_t size) {
        require(size == sizeof data && !std::memcmp(p, data, size), "wrong upload bytes");
        received += size;
    };
    rejected([&] { stack.transfer(reader, handle, 0, 1, 33, sink); });
    require(!stack.verified && !received, "partial range forwarded");
    stack.transfer(reader, handle, 0, 0, 34, sink);
    require(stack.verified && received == 34, "expected one verified upload");
    rejected([&] { stack.transfer(reader, handle, 0, 0, 34, sink); });
    require(received == 34, "duplicate upload");
    Stack corrupt{&info, std::string(64, '0')};
    rejected([&] { corrupt.transfer(reader, handle, 0, 0, 34, sink); });
    require(!corrupt.verified && received == 68, "wrong digest accepted or transfer skipped");
}
}  // namespace

int main() {
    try {
        test_header();
        test_transfer();
        std::puts("Muse expert overlay PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
