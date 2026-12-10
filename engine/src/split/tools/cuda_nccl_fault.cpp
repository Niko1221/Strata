// API-boundary fault injection over a real NCCL library. Test target only.
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {
struct Id {
    char bytes[128];
};
int submissions = 0, initializations = 0, aborts = 0;
bool fault(const char *name) { return std::strcmp(std::getenv("FNX_TEST_NCCL_FAULT"), name) == 0; }
template <class T> T sym(const char *name) {
    static void *lib = dlopen(std::getenv("FNX_TEST_NCCL_REAL"), RTLD_NOW | RTLD_LOCAL);
    void *p = lib ? dlsym(lib, name) : nullptr;
    if (!p)
        std::abort();
    return reinterpret_cast<T>(p);
}
} // namespace
extern "C" int ncclCommInitAll(void **c, int n, const int *d) {
    std::fputs("unexpected blocking initialization\n", stderr);
    std::abort();
}
extern "C" int ncclGetUniqueId(Id *id) { return sym<int (*)(Id *)>("ncclGetUniqueId")(id); }
extern "C" int ncclCommInitRankConfig(void **c, int n, Id id, int rank, void *config) {
    if (++initializations == 2 && fault("init-error"))
        return 3;
    return sym<int (*)(void **, int, Id, int, void *)>("ncclCommInitRankConfig")(c, n, id, rank, config);
}
extern "C" int ncclGroupStart() { return sym<int (*)()>("ncclGroupStart")(); }
extern "C" int ncclGroupEnd() { return sym<int (*)()>("ncclGroupEnd")(); }
extern "C" int ncclCommDestroy(void *) { std::abort(); } // failed runs must cancel, not wait for completion
extern "C" int ncclCommAbort(void *c) {
    ++aborts;
    std::fprintf(stderr, "abort communicator %d\n", aborts);
    return sym<int (*)(void *)>("ncclCommAbort")(c);
}
extern "C" int ncclCommGetAsyncError(void *c, int *state) {
    int r = sym<int (*)(void *, int *)>("ncclCommGetAsyncError")(c, state);
    if (submissions >= 2 && fault("async-error"))
        *state = 3;
    return r;
}
extern "C" const char *ncclGetErrorString(int r) { return sym<const char *(*)(int)>("ncclGetErrorString")(r); }
extern "C" int ncclAllReduce(const void *s, void *d, size_t n, int t, int op, void *c, void *stream) {
    if (++submissions == 2) {
        if (fault("missing-rank"))
            return 0;
        if (fault("rank-error"))
            return 3;
    }
    if (fault("wrong-sum"))
        n -= 16;
    return sym<int (*)(const void *, void *, size_t, int, int, void *, void *)>("ncclAllReduce")(s, d, n, t, op, c,
                                                                                                 stream);
}
