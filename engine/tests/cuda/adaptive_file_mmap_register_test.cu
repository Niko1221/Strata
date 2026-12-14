// Linux CUDA regression: a file-backed mmap can be registered for asynchronous H2D DMA,
// and remains valid until the stream event recorded after the copy completes.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        (void) cudaGetLastError();
        return 77;
    }

    constexpr size_t bytes = 1u << 20;
    char path[] = "/tmp/strata-adapt-file-pin-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        std::perror("mkstemp");
        return 1;
    }
    unlink(path);
    if (ftruncate(fd, (off_t) bytes) != 0) {
        std::perror("ftruncate");
        close(fd);
        return 1;
    }
    std::vector<uint8_t> expected(bytes);
    for (size_t i = 0; i < bytes; ++i) expected[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    size_t written = 0;
    while (written < bytes) {
        const ssize_t n = pwrite(fd, expected.data() + written, bytes - written, (off_t) written);
        if (n <= 0) {
            std::perror("pwrite");
            close(fd);
            return 1;
        }
        written += (size_t) n;
    }
    void* mapping = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        std::perror("mmap");
        close(fd);
        return 1;
    }

    auto* host = static_cast<const uint8_t*>(mapping);

    uint8_t* device = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    bool registered = false;
    int rc = 1;
    do {
        cudaError_t e = cudaHostRegister(mapping, bytes, cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaHostRegister(file mmap) failed: %s\n", cudaGetErrorString(e));
            break;
        }
        registered = true;
        if ((e = cudaMalloc(&device, bytes)) != cudaSuccess ||
            (e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess ||
            (e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming)) != cudaSuccess) {
            std::fprintf(stderr, "CUDA setup failed: %s\n", cudaGetErrorString(e));
            break;
        }
        if ((e = cudaMemcpyAsync(device, mapping, bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
            (e = cudaEventRecord(done, stream)) != cudaSuccess ||
            (e = cudaEventSynchronize(done)) != cudaSuccess) {
            std::fprintf(stderr, "asynchronous mmap H2D failed: %s\n", cudaGetErrorString(e));
            break;
        }
        std::vector<uint8_t> copied(bytes);
        if ((e = cudaMemcpy(copied.data(), device, bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) {
            std::fprintf(stderr, "D2H verification copy failed: %s\n", cudaGetErrorString(e));
            break;
        }
        if (std::memcmp(copied.data(), expected.data(), bytes) != 0) {
            std::fprintf(stderr, "file-backed mmap H2D payload mismatch\n");
            break;
        }
        rc = 0;
    } while (false);

    if (done != nullptr) (void) cudaEventSynchronize(done);
    if (registered) {
        const cudaError_t e = cudaHostUnregister(mapping);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaHostUnregister(file mmap) failed: %s\n", cudaGetErrorString(e));
            rc = 1;
        }
    }
    if (done != nullptr) (void) cudaEventDestroy(done);
    if (stream != nullptr) (void) cudaStreamDestroy(stream);
    if (device != nullptr) (void) cudaFree(device);
    (void) munmap(mapping, bytes);
    close(fd);
    if (rc == 0) std::puts("file-backed mmap registration and async H2D parity: PASS");
    return rc;
}
