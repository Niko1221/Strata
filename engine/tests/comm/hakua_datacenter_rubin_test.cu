// Live CUDA 13.5 Datacenter-to-Vera-Rubin (sm_107) verification test.
#include "strata/comm/hakua_datacenter_rubin.hpp"
#include <cassert>
#include <cstdio>

__global__ void hakua_rubin_smoke_kernel(float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = static_cast<float>(idx) * 1.5f;
    }
}

int main() {
    using namespace strata::comm::datacenter;

    // 1. Verify Vera Rubin (sm_107) & Blackwell Ultra (sm_103) classification
    assert(classify_arch_tier(10, 7) == ArchTier::Vera_Rubin_SM107);
    assert(classify_arch_tier(10, 3) == ArchTier::Blackwell_Ultra_SM103);
    assert(classify_arch_tier(10, 0) == ArchTier::Blackwell_DC_SM100);
    assert(classify_arch_tier(9, 0) == ArchTier::Hopper_SM90);
    assert(classify_arch_tier(12, 0) == ArchTier::Blackwell_Consumer_SM120);

    // 2. Verify Green Context SM plan math on simulated Vera Rubin (208 SMs)
    DatacenterDeviceProfile rubin_sim{};
    rubin_sim.cc_major = 10;
    rubin_sim.cc_minor = 7;
    rubin_sim.sm_count = 208;
    rubin_sim.supports_green_ctx_api = true;
    auto rplan = plan_green_ctx_sm_split(rubin_sim, 0.30f);
    assert(rplan.hardware_green_ctx_ready);
    assert(rplan.decode_sms + rplan.prefill_sms == 208);
    assert(rplan.decode_sms % 8 == 0);

    // 3. Live GPU probe + dual priority stream execution
    print_datacenter_rubin_summary(stdout);
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        HakuaDatacenterScheduler sched;
        assert(sched.init(0, 0.30f));
        assert(sched.ok());

        float* d_out = nullptr;
        assert(cudaMalloc(&d_out, 256 * sizeof(float)) == cudaSuccess);
        hakua_rubin_smoke_kernel<<<1, 256, 0, sched.decode_stream()>>>(d_out, 256);
        assert(cudaStreamSynchronize(sched.decode_stream()) == cudaSuccess);

        float h_out[4] = {0};
        assert(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost) == cudaSuccess);
        assert(h_out[0] == 0.0f && h_out[1] == 1.5f && h_out[2] == 3.0f && h_out[3] == 4.5f);
        assert(cudaFree(d_out) == cudaSuccess);
    }

    std::printf("HAKUA_DATACENTER_RUBIN_SM107_TEST: ALL PASS\n");
    return 0;
}
