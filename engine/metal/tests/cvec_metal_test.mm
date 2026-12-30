// metal/tests/cvec_metal_test.mm - Metal numerical parity test for cvec_apply (kernels/gr.metal)
// against an FP64 CPU reference across both N=2048 (float4 fast path) and N=2560 (general path),
// single and batched tokens, project/add modes, write=0/1, on=0/1, and multiple scales.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <vector>

#ifndef STRATA_METAL_KERNELS_DEFAULT
#define STRATA_METAL_KERNELS_DEFAULT "engine/metal/kernels"
#endif

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::puts("cvec_metal_test: no Metal device, skipping");
            return 77;
        }
        NSError* err = nil;
        NSString* path = [NSString stringWithFormat:@"%s/gr.metal", STRATA_METAL_KERNELS_DEFAULT];
        NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            NSLog(@"Failed to read %@: %@", path, err);
            return 1;
        }
        NSRange start = [src rangeOfString:@"struct CvecArgs {"];
        if (start.location == NSNotFound) {
            std::puts("cvec_metal_test: struct CvecArgs not found in gr.metal");
            return 1;
        }
        NSString* code = [@"#include <metal_stdlib>\nusing namespace metal;\n"
            stringByAppendingString:[src substringFromIndex:start.location]];
        id<MTLLibrary> lib = [dev newLibraryWithSource:code options:nil error:&err];
        if (!lib) {
            NSLog(@"Metal compile failed: %@", err);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"cvec_apply"];
        if (!fn) {
            std::puts("cvec_metal_test: cvec_apply function not found");
            return 1;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 256) {
            NSLog(@"Pipeline creation failed: %@", err);
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        constexpr unsigned hc = 4, layer = 5, n_layers = 8;
        int cases = 0;

        for (unsigned n : {2048u, 2560u})
        for (unsigned m : {1u, 17u})
        for (int on : {0, 1})
        for (unsigned mode : {0u, 1u})
        for (unsigned write : {0u, 1u})
        for (float scale : {0.0f, 0.5f, 1.0f}) {
            @autoreleasepool {
                const unsigned count = m * n;
                std::vector<float> h(count * hc), dir(n_layers * n, 0.0f), s_l(n_layers, 0.0f);
                std::vector<float> bo(count), inj(m * hc);
                double norm = 0.0;
                for (unsigned i = 0; i < n; ++i) {
                    const double v = std::sin(i * 0.013 + n * 0.001);
                    dir[layer * n + i] = (float) v;
                    norm += v * v;
                }
                const double inv_n = 1.0 / std::sqrt(norm);
                for (unsigned i = 0; i < n; ++i) dir[layer * n + i] = (float) (dir[layer * n + i] * inv_n);
                // In add mode, host loader stores pre-scaled direction in dir and 1.0 in s_l (0.0 if scale==0)
                if (mode == 1u) {
                    for (unsigned i = 0; i < n; ++i) dir[layer * n + i] *= scale;
                    s_l[layer] = (scale != 0.0f) ? 1.0f : 0.0f;
                } else {
                    s_l[layer] = scale;
                }
                for (unsigned i = 0; i < h.size(); ++i) h[i] = (float) (std::cos(i * 0.02) + 20.0 * dir[layer * n + (i % n)]);
                for (unsigned i = 0; i < count; ++i) bo[i] = (float) std::sin(i * 0.03);
                for (unsigned i = 0; i < inj.size(); ++i) inj[i] = (float) (4.0 * std::sin(i * 0.1));

                auto mk = [&](const auto& v) {
                    return [dev newBufferWithBytes:v.data() length:v.size() * sizeof(float) options:MTLResourceStorageModeShared];
                };
                id<MTLBuffer> bR = mk(h), bBo = mk(bo), bInj = mk(inj), bDir = mk(dir), bS = mk(s_l);
                id<MTLBuffer> bOn = [dev newBufferWithBytes:&on length:sizeof(int) options:MTLResourceStorageModeShared];
                struct CvecArgs { unsigned n_embd, hc, layer, mode, write; } args{n, hc, layer, mode, write};

                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bR offset:0 atIndex:0];
                [enc setBuffer:bBo offset:0 atIndex:1];
                [enc setBuffer:bInj offset:0 atIndex:2];
                [enc setBuffer:bDir offset:0 atIndex:3];
                [enc setBuffer:bS offset:0 atIndex:4];
                [enc setBuffer:bOn offset:0 atIndex:5];
                [enc setBytes:&args length:sizeof(args) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    NSLog(@"Command buffer failed: %@", cb.error);
                    return 1;
                }

                const float* got = (const float*) bR.contents;
                const bool steer = (on != 0) && (s_l[layer] != 0.0f);
                for (unsigned r = 0; r < m * hc; ++r) {
                    double dot = 0.0;
                    const double g = write ? (2.0 / (1.0 + std::exp(-double(inj[r]) / double(hc)))) : 0.0;
                    for (unsigned i = 0; i < n; ++i) {
                        const double xv = double(h[r * n + i]) + (write ? g * double(bo[(r / hc) * n + i]) : 0.0);
                        h[r * n + i] = (float) xv;
                        dot += xv * double(dir[layer * n + i]);
                    }
                    for (unsigned i = 0; i < n; ++i) {
                        double expected = double(h[r * n + i]);
                        if (steer) {
                            expected += (mode == 0u) ? (-double(s_l[layer]) * dot * double(dir[layer * n + i]))
                                                     : double(dir[layer * n + i]);
                        }
                        const double diff = std::fabs(double(got[r * n + i]) - expected);
                        if (!(diff < 2e-5)) {
                            std::printf("FAIL n=%u m=%u on=%d mode=%u write=%u scale=%.1f row=%u col=%u got=%g exp=%g diff=%g\n",
                                        n, m, on, mode, write, scale, r, i, got[r * n + i], expected, diff);
                            return 1;
                        }
                    }
                }
                ++cases;
            }
        }
        std::printf("cvec_metal_test: %d Metal control-vector cases PASSED\n", cases);
        return 0;
    }
}
