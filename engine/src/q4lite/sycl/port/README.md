# engine/src/q4lite/sycl/port: the Intel Arc (SYCL) strata-q4-lite of the owner's branch f-0226-q4-b70-b

This folder is a self-contained copy of `engine/src/q4lite/` exactly as the owner gated it on the Arc Pro B70 (branch `f-0226-q4-b70-b`, tip `0a307f52e2`: SYCL / Level Zero v2
port, 1-pass Xe2 XMX trunk and MoE, packed S8/S6 dp4a, fused HC, MTP.strata, Loop.safetensors, Vision.strata, GPU 27L ViT), with one change: `CMakeLists.txt` finds the engine
root four levels up instead of two.

Why a copy and not a merge: `engine/src/q4lite/` of the integration branch (CUDA / HIP / Metal) grew on its own since that branch left (batch slots, elastic tier, graphs, its own
MTP / Loop / spec code, a different mixers interface).  The two sides wrote q4_mtp.*, q4_loop.* and the mixers interface twice.  To keep the CUDA / HIP / Metal engine byte-identical,
the SYCL engine builds from this folder:

    cmake -S engine/src/q4lite/sycl/port -B build-q4lite-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DQ4LITE_SYCL=ON -DQ4LITE_SYCL_TARGETS=intel_gpu_bmg_g31
    cmake --build build-q4lite-sycl --target strata-q4-lite

Follow-up (not done here): converge the two implementations of MTP / Loop / the mixers interface into ONE (feature by feature, with the CUDA / HIP / Metal compile matrix after every
file), then delete this folder.  Until then the SYCL engine has none of the integration branch's newer q4lite features (--parallel, elastic tiers, graph windows from its own MTP).
