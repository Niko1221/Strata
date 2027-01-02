// metal/tests/nemochonk_kv_park_autorelease_test.mm
// Regression test for ARC NS_RETURNS_INNER_POINTER retention in nc_engine.mm:
// calling [eng.vc.at(lid) contents] and [eng.ikc.at(lid) contents] under -fobjc-arc
// emits objc_retainAutorelease. Without an inner @autoreleasepool, replaced Metal KV
// buffers stay alive in the outer pool across kv-grow / kv-shrink cycles.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>

static constexpr int kLayers = 8;
static constexpr size_t kKBytes = 4u << 20;   // 4 MiB/layer -> 32 MiB total (matches 8192-cell kc)
static constexpr size_t kVBytes = 4u << 20;   // 4 MiB/layer -> 32 MiB total (matches 8192-cell vc)
static constexpr size_t kIkBytes = 2u << 20;  // 2 MiB/layer -> 16 MiB total (matches 8192-cell ikc)

__attribute__((noinline))
static uint8_t touch_map_contents_no_pool(const std::map<int, id<MTLBuffer>>& kc,
                                          const std::map<int, id<MTLBuffer>>& vc,
                                          const std::map<int, id<MTLBuffer>>& ikc) {
    uint8_t sum = 0;
    for (const auto& kv : kc) {
        const int lid = kv.first;
        sum ^= static_cast<const uint8_t*>([kv.second contents])[0];
        sum ^= static_cast<const uint8_t*>([vc.at(lid) contents])[0];
        sum ^= static_cast<const uint8_t*>([ikc.at(lid) contents])[0];
    }
    return sum;
}

__attribute__((noinline))
static uint8_t touch_map_contents_with_pool(const std::map<int, id<MTLBuffer>>& kc,
                                            const std::map<int, id<MTLBuffer>>& vc,
                                            const std::map<int, id<MTLBuffer>>& ikc) {
    uint8_t sum = 0;
    @autoreleasepool {
        for (const auto& kv : kc) {
            const int lid = kv.first;
            sum ^= static_cast<const uint8_t*>([kv.second contents])[0];
            sum ^= static_cast<const uint8_t*>([vc.at(lid) contents])[0];
            sum ^= static_cast<const uint8_t*>([ikc.at(lid) contents])[0];
        }
    }
    return sum;
}

static void alloc_set(id<MTLDevice> dev,
                      std::map<int, id<MTLBuffer>>& kc,
                      std::map<int, id<MTLBuffer>>& vc,
                      std::map<int, id<MTLBuffer>>& ikc) {
    for (int i = 0; i < kLayers; ++i) {
        kc[i] = [dev newBufferWithLength:kKBytes options:MTLResourceStorageModeShared];
        vc[i] = [dev newBufferWithLength:kVBytes options:MTLResourceStorageModeShared];
        ikc[i] = [dev newBufferWithLength:kIkBytes options:MTLResourceStorageModeShared];
        assert(kc[i] != nil && vc[i] != nil && ikc[i] != nil);
    }
}

int main() {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        std::puts("nemochonk_kv_park_autorelease_test: no Metal device, skipping");
        return 77;
    }

    const uint64_t base = uint64_t([dev currentAllocatedSize]);
    uint64_t leaked_without_pool = 0;

    // 1. Reproduce the leak when no inner @autoreleasepool drains [map.at(lid) contents].
    @autoreleasepool {
        std::map<int, id<MTLBuffer>> kc, vc, ikc;
        alloc_set(dev, kc, vc, ikc);
        (void)touch_map_contents_no_pool(kc, vc, ikc);
        kc.clear();
        vc.clear();
        ikc.clear();
        const uint64_t after_clear = uint64_t([dev currentAllocatedSize]);
        leaked_without_pool = after_clear > base ? (after_clear - base) : 0;
    }
    const uint64_t after_outer_drain = uint64_t([dev currentAllocatedSize]);
    assert(after_outer_drain == base);

    // 2. Verify that draining inside @autoreleasepool frees 100% of replaced KV buffers
    //    immediately across repeated park + reallocate cycles while the outer pool stays open.
    @autoreleasepool {
        for (int cycle = 0; cycle < 5; ++cycle) {
            std::map<int, id<MTLBuffer>> kc, vc, ikc;
            alloc_set(dev, kc, vc, ikc);
            (void)touch_map_contents_with_pool(kc, vc, ikc);
            kc.clear();
            vc.clear();
            ikc.clear();
            const uint64_t cur = uint64_t([dev currentAllocatedSize]);
            assert(cur == base);
        }
    }

    std::printf(
        "nemochonk_kv_park_autorelease_test: PASS (device=%s, leaked_without_pool=%.1f MiB, leaked_with_pool=0.0 MiB across 5 cycles)\n",
        [[dev name] UTF8String],
        double(leaked_without_pool) / 1048576.0);
    return 0;
}
