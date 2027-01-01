// LoRA adapters are not ported to Metal: --lora is refused at load (lora_upload), so nothing below ever runs with
// an adapter; these keep the shared layer / prefill / verify sources linking.
#include "strata/kernels/lora.hpp"

namespace strata::kernels {
namespace {
bool refuse(std::string& err) { err = "--lora / --lora-scaled is not supported on Metal"; return false; }
}
const Lora& lora() { static const Lora none; return none; }
bool lora_upload(const std::vector<LoraLayerHost>&, std::string& err) { return refuse(err); }
bool lora_upload(const std::vector<LoraLayerHost>&, int64_t, std::string& err) { return refuse(err); }
bool lora_add_rows(LoraTarget, LoraTarget, const std::vector<int32_t>&, std::string&) { return true; }
bool lora_replicate(std::string&) { return true; }
void lora_set_enabled(bool) {}
bool lora_enabled() { return false; }
uint64_t lora_device_bytes() { return 0; }
uint64_t lora_device_bytes(const std::vector<LoraLayerHost>&) { return 0; }
void lora_apply(int64_t, const float*, int64_t, int64_t, float*, int64_t, void*) {}
void lora_apply_f16(int64_t, const uint16_t*, int64_t, int64_t, float*, int64_t, void*) {}
void lora_apply_group(const LoraGroupItem*, int, const float*, int64_t, int64_t, void*) {}
}  // namespace strata::kernels
