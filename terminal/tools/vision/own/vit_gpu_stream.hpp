// tools/vision/own/vit_gpu_stream.hpp - the VRAM budget of the GPU picture reader: every layer on the card (resident) or the per-layer
// weights streamed from the RAM copy through one VRAM slot (the RAM<->VRAM mode, for a full-window engine whose experts need the card).
#pragma once

namespace strata_vit {

struct VitGeometry;

// The bytes the per-layer weights take on the card when resident: every layer's qkv/o/up/down matrices, 2 bytes per weight (the card keeps F16/BF16).
long long stream_weight_bytes(const VitGeometry& g);

// True when the layers must be streamed: a budget (MiB, env STRATA_VIT_VRAM_MIB) is set and the resident weights plus the work headroom do not fit.
// budget_mib <= 0 keeps the resident reader (the default path).
bool stream_by_budget(long long budget_mib, long long resident_weight_bytes, long long work_headroom_mib);

}  // namespace strata_vit
