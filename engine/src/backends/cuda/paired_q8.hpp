#pragma once
namespace strata::cuda_provider {
constexpr bool paired_shape(int k,int t,int a,int b,int c) noexcept {
    return t>=17 && t<=32 &&
        ((k==2048 && a==8192 && ((b==4096 && c==0) || (b==512 && c==512))) ||
         (k==4096 && a==2048 && b==0 && c==0));
}
}
namespace strata::kernels {
bool set_paired_capture(bool enable);
}
