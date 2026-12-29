#include "engine.hpp"
#include "strata/xe2/xe2_gdn_api.hpp"
#include <algorithm>
#include <cmath>

namespace strata::minicpmo {

static constexpr auto mixer_shape = xe2::gdn_fused(KeyHeads, ValueHeads, Head);

void Engine::make_mixer() {
    for (int i = 0; i < Layers; ++i) {
        auto& s = state[i];
        if (model.layers[i].attention()) {
            const int pitch = cache_pitch(ctx);
            s.keys = memory.alloc<Half>(size_t(pitch) * KVHeads * Dim);
            q.memset(s.keys, 0, size_t(pitch) * KVHeads * Dim * sizeof(Half));
            s.values = memory.alloc<Half>(size_t(pitch) * KVHeads * Dim);
        } else {
            s.mixer = memory.alloc<uint8_t>(xe2::gdn_state_bytes(mixer_shape));
        }
    }
    static_assert(Draft::MaxStep <= xe2::kGdnMaxStep);
    w.gdbytes = xe2::gdn_work_bytes(mixer_shape, std::min(DenseRows, chunk));
    w.gdwork = memory.alloc<uint8_t>(w.gdbytes);
}

void Engine::reset() {
    position = 0;
    for (auto& s : state) {
        s.packed = false;
        if (s.mixer) {
            xe2::GdnCursor cursor{};
            xe2::gdn_reset(q, mixer_shape, s.mixer, cursor);
            s.pos = s.base = 0;
        }
    }
}

// Unlike Qwen4, this gate multiplies the normalized head by SiLU(z).
// Key heads are paired by h modulo Hk, as in the q36 engine.
void Engine::mix(const Layer& l, State& s, int rows) {
    xe2::GdnArgs a{};
    a.s = mixer_shape;
    a.M = rows;
    a.x = w.qkv;
    a.x_tok = Channels;
    a.w = l.taps;
    a.silu = true;
    a.unit = true;
    a.eps_unit = Epsilon;
    a.q_scale = 1.f / std::sqrt(float(Head));
    a.k_scale = 1.f;
    a.a = w.ab;
    a.b = w.ab + ValueHeads;
    a.a_tok = a.b_tok = ValueHeads * 2;
    a.a_head = a.b_head = a.b_sub = 1;
    a.gain = l.gain;
    a.bias = l.bias;
    a.beta_scale = 1.f;
    a.z = w.z;
    a.z_tok = StateWidth;
    a.gate_sigmoid = false;
    a.key_mod = true;
    a.weight = l.norm;
    a.weight_head = 0;
    a.eps_norm = Epsilon;
    a.out = w.mix;
    a.state = s.mixer;
    a.work = w.gdwork;
    a.work_bytes = w.gdbytes;
    xe2::GdnCursor at{s.pos, s.base};
    if (rows <= xe2::kGdnMaxStep)
        xe2::gdn_step(q, a, at);
    else
        xe2::gdn_prefill(q, a, at);
    s.pos = at.pos;
    s.base = at.base;
}
} // namespace strata::minicpmo
