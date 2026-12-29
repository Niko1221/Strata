// Exercise the actual file/rename contract without a model or GPU.
#include "strata/core/snapshot_publish.hpp"
#include <fstream>
#include <random>
#ifndef _WIN32
#include <sys/stat.h>
#endif

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #test); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    using namespace strata::core;
    const auto root = fs::temp_directory_path() / ("snapshot-publish-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(root));
    struct Cleanup {
        fs::path root;
        ~Cleanup() { std::error_code ec; fs::remove_all(root, ec); }
    } cleanup{root};
    const auto folder = root / u8"\u4f1a\u8bdd";
    CHECK(fs::create_directory(folder));
    const auto file = folder / u8"\u524d\u7f00.bin";
    auto tmp = file;
    tmp += ".tmp";
    CHECK(snapshot_path("").empty());
    const auto name = snapshot_utf8(file);
    CHECK(snapshot_path(name) == file);
#ifndef _WIN32
    const auto old = ::umask(0022);
#endif
    SessionStatus state;
    {
        SnapshotPublication t(snapshot_path(name), state);
        auto* f = t.open();
        CHECK(f && !fs::exists(file) && fs::exists(tmp));
#ifdef _WIN32
        DWORD flags;
        CHECK(GetHandleInformation(reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(f))), &flags));
        CHECK(!(flags & HANDLE_FLAG_INHERIT));
#else
        struct stat st{};
        CHECK(!::fstat(::fileno(f), &st) && (st.st_mode & 0777) == 0600);
        const int flags = ::fcntl(::fileno(f), F_GETFD);
        CHECK(flags >= 0 && (flags & FD_CLOEXEC));
#endif
        SessionStatus other;
        CHECK(!SnapshotPublication(file, other).open());
        CHECK(other.unremoved_temp.empty() && fs::exists(tmp));
        CHECK(std::fputc('a', f) == 'a' && t.commit());
    }
#ifndef _WIN32
    ::umask(old);
#endif
    CHECK(state.published && !state.sidecar_published && state.unremoved_temp.empty());
    CHECK(!fs::exists(tmp) && std::ifstream(snapshot_path(name)).get() == 'a');
    {
        // A name already in use is not ours to overwrite or remove.
        SessionStatus collision;
        SnapshotPublication t(file, collision);
        CHECK(t.open() && !t.commit() && !collision.published);
    }
    CHECK(!fs::exists(tmp) && std::ifstream(file).get() == 'a');

    // A failed sidecar must not steal ownership of an existing index or
    // lose the fact that the payload has already been published.
    auto meta = file;
    meta.replace_extension(".meta");
    {
        SnapshotPublication t(meta, state, true);
        auto* f = t.open();
        CHECK(f && std::fputc('b', f) == 'b');
        CHECK(std::ofstream(meta).put('c'));
        CHECK(!t.commit());
    }
    CHECK(state.published && !state.sidecar_published && state.unremoved_temp.empty());
    CHECK(std::ifstream(meta).get() == 'c');
    CHECK(fs::remove(meta));
    {
        SnapshotPublication t(meta, state, true);
        std::atomic<bool> stop{true};
        CHECK(t.open() && !t.commit(&stop));
    }
    CHECK(!fs::exists(meta) && state.unremoved_temp.empty() && !state.sidecar_published);
    {
        SnapshotPublication t(meta, state, true);
        CHECK(t.open() && t.commit());
    }
    CHECK(state.published && state.sidecar_published && fs::is_regular_file(meta));
    CHECK(fs::remove(meta) && fs::remove(file) && fs::is_empty(folder));
    return 0;
}
