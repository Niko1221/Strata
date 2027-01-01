// engine/tests/core/ink_vision_policy_test.cpp - the picture-reader rule of Inkling-2-Mini (ink_vision_policy.h) on every backend and card size
// MIT License - Copyright (c) 2026 Strata contributors
#include "../../src/inkling2/ink_vision_policy.h"

#include <cstdio>
#include <string>

using namespace ink2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_fail;
    }
}

int main() {
    // Universal ALL-GPU Dynamic Elastic Vision: GPU reader by default on ALL card sizes (6..96 GB) across CUDA, HIP, SYCL, Metal
    for (const char* be : {"cuda", "cuda-ep2", "cuda-ls", "hip", "hip-ep2", "sycl"}) {
        for (double gib : {6.0, 7.9, 11.6, 15.7, 19.8, 23.4, 23.5, 24.0, 31.4, 47.5, 95.0}) {
            const VisionPlan p = plan_vision_reader(VisionAsk::Auto, be, gib);
            check(p.gpu && !p.forced, std::string(be) + " " + std::to_string(gib) + " GiB: GPU elastic reader by default");
        }
        check(plan_vision_reader(VisionAsk::Auto, be, 0.0).gpu, std::string(be) + ": unknown memory takes the card's reader");
        const VisionPlan g = plan_vision_reader(VisionAsk::Gpu, be, 11.6);
        check(g.gpu && g.forced, std::string(be) + ": --vision gpu on 12 GB is kept");
        const VisionPlan c = plan_vision_reader(VisionAsk::Cpu, be, 32.0);
        check(!c.gpu && c.forced, std::string(be) + ": --vision cpu on 32 GB is kept");
    }
    // Mac: always the GPU, whatever the memory; cpu asked is kept
    for (double gib : {8.0, 16.0, 24.0, 128.0}) {
        check(plan_vision_reader(VisionAsk::Auto, "metal", gib).gpu, "metal " + std::to_string(gib) + " GiB: GPU");
    }
    check(!plan_vision_reader(VisionAsk::Cpu, "metal", 16.0).gpu, "metal: --vision cpu kept");
    {
        const VisionPlan p = plan_vision_reader(VisionAsk::Gpu, "metal", 8.0);
        check(p.gpu && p.reason.find("kept as you chose") == std::string::npos, "metal: gpu asked on 8 GB gives no small-card note");
    }
    // the CPU backend and unknown names read on the CPU, even when gpu is asked
    check(!plan_vision_reader(VisionAsk::Auto, "cpu", 64.0).gpu, "cpu backend: CPU");
    check(!plan_vision_reader(VisionAsk::Gpu, "cpu", 64.0).gpu, "cpu backend: gpu asked cannot be met");
    // the numbers Control holds (terminal/strata_control/vision_reader.py): the parity test in terminal/ reads them from this header
    check(kVisionGpuMinGiB == 0.0, "kVisionGpuMinGiB");
    check(kVisionIdleSecondsDefault == 120, "kVisionIdleSecondsDefault");
    check(kVisionIntelGpuByDefault, "kVisionIntelGpuByDefault");
    check(vision_idle_seconds(-1) == 120.0 && vision_idle_seconds(0) == 0.0 && vision_idle_seconds(30) == 30.0, "vision_idle_seconds");
    check(vision_ask_from("gpu") == VisionAsk::Gpu && vision_ask_from("cpu") == VisionAsk::Cpu && vision_ask_from("auto") == VisionAsk::Auto &&
              vision_ask_from("") == VisionAsk::Auto,
          "vision_ask_from");
    if (g_fail == 0) std::printf("ink_vision_policy_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
