// metal/src/engine/loop.inc - the Looped Qwen3.8-Flash-Next recurrent-core adapter on Metal (--loop-adapter FILE
// [--loop-passes T]), included by window.cpp.  The same math as the CUDA fork's (alesha-pro/Strata feat/looped-qwen4exp,
// engine/src/kernels/cuda/loop_adapter.cu): after the prelude [0, core_start) and core pass 0, the core
// [core_start, core_end) runs T - 1 more times on the same base weights and routed experts, each extra pass with its own
// GDN / QSA running state (extra slots after the model's own in gst_ / kq_ ...), an HCWorkspaceEntry before its first
// step, an HCCrossPassMixer before every step and pre-folded per-pass LoRAs on the core's projections; the coda's first
// layers carry their own LoRAs on pass 0.  Unloaded: nothing here runs and the window is the stock one.
//
// The checkpoint's JSON keeps its settings under "loop_config"; absent keys take the CUDA loader's defaults.

namespace {
std::string g_loop_path;   // --loop-adapter
int g_loop_passes = 0;     // --loop-passes (0: kLoopDefaultPasses)

constexpr int kLoopDefaultPasses = 2;       // T when --loop-passes is not given (the checkpoint's evaluated setting)
constexpr int kLoopMaxPasses = 8;           // the checkpoint's pass_delta / rem_delta rows (7 extra passes)
constexpr int kLoopDefCoreStart = 16;       // the CUDA loader's defaults (loop_adapter.hpp LoopAdapter)
constexpr int kLoopDefCoreEnd = 32;
constexpr int kLoopDefCodaLayers = 8;
constexpr int kLoopDefTMax = 0;             // t_max absent or null: no per-pass slot clamp (the vLLM plugin's rule); t_max >= 2 clamps at t_max - 2
constexpr float kLoopDefAlpha = 32.0f;      // LoRA alpha (scale alpha / rank)
constexpr int kLoopMaxRank = 128;           // the largest rank the scratch rows hold (entry / mixer rank)

// the 13 LoRA targets (LoopT, window.cpp): the checkpoint's name suffix per target (loop_adapter.cu target_suffix)
const char* const kLoopSuffix[kLoopT] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
                                         "linear_attn.in_proj_b", "linear_attn.out_proj", "self_attn.q_proj",
                                         "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate",
                                         "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                                         "mlp.shared_expert.down_proj", "(dual attn)", "(dual mlp)"};
std::string g_loop_coda = "universal";   // --loop-coda (strata_dual_coda_loop_v1 only): universal | compact
// --loop-pullback: after the last pass, R = h_T + c_s * (h_T - h_{T-1}) per hc stream s at the coda's entry ("B2+", HanaLLM/looped-qwen4-b2plus-notes:
// fixed T = 2 with OLS-fitted c < 0 matched T = 3 on AIME 2025 at -31% wall time).  Empty: off.
std::string g_loop_pullback;
// the B2+ preset: the four per-stream coefficients the notes fit on Looped-Qwen4-35B-A3B ckpt_best_alesha_v3 at T = 2 (E_stream_t2)
constexpr float kLoopB2Plus[4] = {-0.380894f, -0.435584f, -0.400372f, -0.216942f};
constexpr const char* kLoopB2PlusName = "b2plus";

// a number after "key": in the JSON text (the checkpoint's flat loop_config); false when absent or not a number
bool loop_json_num(const std::string& s, const char* key, double& v) {
    const std::string k = std::string("\"") + key + "\"";
    size_t i = s.find(k);
    if (i == std::string::npos) return false;
    i = s.find(':', i + k.size());
    if (i == std::string::npos) return false;
    ++i;
    while (i < s.size() && std::isspace((unsigned char) s[i])) ++i;
    if (i < s.size() && s[i] == 't') { v = 1; return s.compare(i, 4, "true") == 0; }
    if (i < s.size() && s[i] == 'f') { v = 0; return s.compare(i, 5, "false") == 0; }
    char* e = nullptr;
    v = std::strtod(s.c_str() + i, &e);
    return e != s.c_str() + i;
}
bool loop_json_str_is(const std::string& s, const char* key, const char* want) {
    const std::string k = std::string("\"") + key + "\"";
    size_t i = s.find(k);
    if (i == std::string::npos) return true;   // absent: the default mode
    i = s.find('"', s.find(':', i + k.size()));
    return i != std::string::npos && s.compare(i + 1, std::strlen(want), want) == 0 && s[i + 1 + std::strlen(want)] == '"';
}
}  // namespace

void loop_adapter_set(const char* path, int passes) {
    g_loop_path = path ? path : "";
    g_loop_passes = passes;
}
bool loop_adapter_wanted() { return !g_loop_path.empty(); }
void loop_coda_set(const char* sel) { g_loop_coda = sel ? sel : "universal"; }
void loop_pullback_set(const char* spec) { g_loop_pullback = spec ? spec : ""; }

struct Window::LoopA {
    // strata_dual_coda_loop_v1 (Qwen4-35B-A3B-Loop.safetensors, trainer 03_train_dual_coda_loop.py): attn / mlp LoRAs (scale 0.25) on the
    // block outputs, mixer R = x + sigmoid(gate) * up(silu(down(rms(m_prev - x) * (1 + norm)))), the entry of an extra pass is the anchor,
    // the coda LoRA delta is scaled by cd_omega[layer] from the first </think> on
    bool dual = false;
    std::vector<float> cd;                 // meta.cd_omega, one per coda layer
    mtl::Buffer flag;                      // [MAXT] the window rows' after-</think> flags (1 / 0)
    int64_t close_pos = INT64_MAX;         // the position of the first </think> token of the sequence in the KV (INT64_MAX: none yet)
    int T = 1, core_start = 0, core_end = 0, coda = 0, t_max = kLoopDefTMax;
    float alpha = kLoopDefAlpha;
    bool per_pass = true;
    bool drm = false;                      // delta_rms_match (Looped-Qwen4 v4 contract): the low-rank deltas RMS-matched per stream, tanh gates
    bool pull = false;                     // --loop-pullback on
    float pull_c[4] = {0, 0, 0, 0};
    int zero_loras = 0;                    // LoRA pairs whose B is all zero (Phase-A checkpoints): not hooked, no work
    int ngc = 0, nqc = 0;                  // GDN / QSA layers in the core
    int entry_rank = 0, mixer_rank = 0, hooks = 0;
    int lib = -1;
    mtl::Buffer W;                         // every weight (FP32), the offsets below index it (bytes)
    struct Lora { size_t a = 0, b = 0; uint32_t in = 0, out = 0, rank = 0; };
    std::map<int64_t, Lora> lora;          // (pass, layer, target)
    static int64_t key(int pass, int l, int t) { return ((int64_t) pass * 256 + l) * kLoopT + t; }
    size_t we_ns = 0, we_na = 0, we_a = 0, we_b = 0;
    std::vector<size_t> we_gs, we_gm;      // per extra pass [hc_dim] (gs tanh-folded)
    struct Mix { bool on = false; size_t norm = 0, a = 0, b = 0; std::vector<size_t> g, dk; };
    std::vector<Mix> mix;                  // per core step (on: false where the checkpoint has no mixer: alesha-v3 keeps the QSA steps' only)
    // scratch: the anchor (core input on pass 0), m_prev (core output of the last pass), the entry's normed rows
    mtl::Buffer anchor, mprev, ns, na, rms, tmp;
    const Lora* find(int pass, int l, int t) const {
        auto it = lora.find(key(pass, l, t));
        return it == lora.end() ? nullptr : &it->second;
    }
    bool core(int l) const { return l >= core_start && l < core_end; }
};

// the adapter read and folded into one shared buffer (loop_adapter.cu upload_to_store, the same folds)
bool Window::loop_open(std::string& err) {
    using strata::image::StFile;
    StFile sf;
    std::string e = strata::image::st_read_header(g_loop_path, sf);
    if (!e.empty()) { err = "loop adapter: " + e; return false; }
    std::vector<unsigned char> raw;
    e = strata::image::st_read_all(g_loop_path, sf, raw);
    if (!e.empty()) { err = "loop adapter: " + e; return false; }
    auto lp = std::make_unique<LoopA>();
    LoopA& L = *lp;
    L.T = g_loop_passes > 0 ? g_loop_passes : kLoopDefaultPasses;
    if (L.T < 2 || L.T > kLoopMaxPasses) { err = "loop adapter: --loop-passes must be 2.." + std::to_string(kLoopMaxPasses); return false; }
    L.core_start = kLoopDefCoreStart; L.core_end = kLoopDefCoreEnd; L.coda = kLoopDefCodaLayers;
    {
        std::string jp = g_loop_path;
        const size_t dot = jp.rfind(".safetensors");
        if (dot != std::string::npos) jp.replace(dot, std::string(".safetensors").size(), ".json");
        std::ifstream jf(jp);
        if (jf) {
            const std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            double v;
            if (loop_json_num(js, "core_start", v)) L.core_start = (int) v;
            if (loop_json_num(js, "core_end", v)) L.core_end = (int) v;
            if (loop_json_num(js, "coda_lora_layers", v)) L.coda = (int) v;
            if (loop_json_num(js, "lora_alpha", v)) L.alpha = (float) v;
            if (loop_json_num(js, "t_max", v)) L.t_max = (int) v;
            if (loop_json_num(js, "T_max", v)) L.t_max = (int) v;
            if (loop_json_num(js, "delta_rms_match", v)) L.drm = v != 0;
            if (loop_json_num(js, "per_pass_conditioning", v)) L.per_pass = v != 0;
            if (!loop_json_str_is(js, "mode", "gated_workspace")) { err = "loop adapter: only mode gated_workspace is implemented"; return false; }
        }
    }
    L.dual = sf.tensors.count("meta.cd_omega") != 0;
    if (L.dual) {   // the owner's file: core L12..27, coda L28..39 (its metadata says the same), at most T = 3 (core_lora.pass_1 / pass_2)
        L.core_start = 12; L.core_end = 28; L.coda = 12;
        if (L.T > 3) { err = "loop adapter: the dual-coda file supports --loop-passes 2 or 3"; return false; }
        if (g_loop_coda != "universal" && g_loop_coda != "compact") { err = "loop adapter: --loop-coda is universal or compact"; return false; }
    }
    if (L.core_start < 1 || L.core_end <= L.core_start || L.core_end > G_NL) { err = "loop adapter: core range outside the model"; return false; }
    L.coda = std::max(0, std::min(L.coda, G_NL - L.core_end));
    if (!g_loop_pullback.empty()) {
        if (HC != 4) { err = "loop adapter: --loop-pullback needs the model's 4 hc streams"; return false; }
        if (g_loop_pullback == kLoopB2PlusName) std::copy(kLoopB2Plus, kLoopB2Plus + 4, L.pull_c);
        else {
            char extra = 0;
            if (std::sscanf(g_loop_pullback.c_str(), "%f,%f,%f,%f %c", &L.pull_c[0], &L.pull_c[1], &L.pull_c[2], &L.pull_c[3], &extra) != 4 ||
                !std::all_of(L.pull_c, L.pull_c + 4, [](float c) { return std::isfinite(c); })) {
                err = std::string("loop adapter: --loop-pullback is ") + kLoopB2PlusName + " or four finite numbers c0,c1,c2,c3";
                return false;
            }
        }
        if (L.T != 2) { err = "loop adapter: --loop-pullback was fitted for --loop-passes 2 (it extrapolates pass 2 against pass 1)"; return false; }
        L.pull = true;
    }
    for (int l = L.core_start; l < L.core_end; ++l) (l % G_QI == G_QI - 1 ? L.nqc : L.ngc)++;
    const int64_t HD = (int64_t) HC * N;
    const int extra = L.T - 1;
    const int max_slot = L.t_max >= 2 ? std::max(0, L.t_max - 2) : -1;
    auto clamp_slot = [&](int idx, int n) { int cap = n - 1; if (max_slot >= 0) cap = std::min(cap, max_slot); return std::max(0, std::min(idx, cap)); };

    // host copies of every tensor as float (F32 in this checkpoint; BF16 / F16 widened)
    auto get = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) -> bool {
        auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) return false;
        const auto& t = it->second;
        uint64_t n = 1;
        for (int64_t d : t.shape) n *= (uint64_t) d;
        const unsigned char* p = raw.data() + t.begin;
        out.resize(n);
        if (t.dtype == "F32" && t.end - t.begin == n * 4) std::memcpy(out.data(), p, n * 4);
        else if (t.dtype == "BF16" && t.end - t.begin == n * 2)
            for (uint64_t i = 0; i < n; ++i) { uint32_t w = (uint32_t) ((const uint16_t*) p)[i] << 16; std::memcpy(&out[i], &w, 4); }
        else if (t.dtype == "F16" && t.end - t.begin == n * 2)
            for (uint64_t i = 0; i < n; ++i) out[i] = ref::f16_to_f32(((const uint16_t*) p)[i]);
        else { err = "loop adapter: tensor " + name + " has dtype " + t.dtype + " or a wrong size"; return false; }
        if (shape) *shape = t.shape;
        return true;
    };
    std::vector<float> blob;   // everything for W, appended; offsets in bytes
    auto put = [&](const std::vector<float>& v) { const size_t o = blob.size() * 4; blob.insert(blob.end(), v.begin(), v.end()); return o; };
    auto need = [&](const std::string& name, std::vector<float>& v, int64_t n) {
        if (!get(name, v)) { if (err.empty()) err = "loop adapter: missing tensor " + name; return false; }
        if ((int64_t) v.size() != n) { err = "loop adapter: tensor " + name + " has the wrong size"; return false; }
        return true;
    };
    // a per-pass vector: base + pass row + rem row (when per_pass and both exist)
    auto fold_pass = [&](const std::string& pass_name, const std::string& rem_name, std::vector<float>& v, int p_idx, int rem_idx) {
        std::vector<float> P, R;
        std::vector<int64_t> sp;
        if (!L.per_pass || !get(pass_name, P, &sp) || !get(rem_name, R) || sp.size() != 2 || sp[1] != (int64_t) v.size()) return;
        const int ns = (int) sp[0];
        const size_t w = v.size(), pi = (size_t) clamp_slot(p_idx, ns), ri = (size_t) clamp_slot(rem_idx, ns);
        for (size_t j = 0; j < w; ++j) v[j] += P[pi * w + j] + R[ri * w + j];
    };
    if (L.dual) {
        const int core_len = L.core_end - L.core_start;
        std::vector<float> zeros((size_t) HD, 0.0f);
        const size_t zero_off = put(zeros);
        for (int i = 0; i < core_len; ++i) {
            const std::string pf = "mixers." + std::to_string(L.core_start + i) + ".";
            std::vector<float> w1, ma, mb, gt;
            std::vector<int64_t> sa;
            if (!need(pf + "norm.weight", w1, HD)) return false;
            if (!get(pf + "mix_a.weight", ma, &sa) || sa.size() != 2 || sa[1] != HD || sa[0] > kLoopMaxRank) {
                err = "loop adapter: " + pf + "mix_a.weight missing or of the wrong shape"; return false;
            }
            L.mixer_rank = (int) sa[0];
            if (!need(pf + "mix_b.weight", mb, HD * L.mixer_rank) || !need(pf + "gate.weight", gt, HD)) return false;
            for (float& v : w1) v += 1.0f;                          // rms_norm_f32(delta, 1 + norm)
            for (float& v : gt) v = 1.0f / (1.0f + std::exp(-v));   // g = sigmoid(gate)
            LoopA::Mix m;
            m.norm = put(w1); m.a = put(ma); m.b = put(mb);
            const size_t go = put(gt);
            for (int p = 1; p < L.T; ++p) { m.g.push_back(go); m.dk.push_back(zero_off); }
            L.mix.push_back(std::move(m));
        }
        auto pair = [&](const std::string& an, const std::string& bn, int pass, int l, int t) -> bool {
            std::vector<float> A, B;
            std::vector<int64_t> sa, sb;
            if (!get(an, A, &sa) || !get(bn, B, &sb) || sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > kLoopMaxRank) {
                if (err.empty()) err = "loop adapter: missing or bad LoRA pair " + an;
                return false;
            }
            for (float& v : B) v *= 0.25f;                          // the trainer's apply_lora scale
            LoopA::Lora x;
            x.a = put(A); x.b = put(B);
            x.in = (uint32_t) sa[1]; x.out = (uint32_t) sb[0]; x.rank = (uint32_t) sa[0];
            L.lora[LoopA::key(pass, l, t)] = x;
            ++L.hooks;
            return true;
        };
        const char* kinds[2] = {"attn", "mlp"};
        for (int p = 1; p < L.T; ++p)
            for (int i = 0; i < core_len; ++i)
                for (int k = 0; k < 2; ++k) {
                    const std::string b = "core_lora.pass_" + std::to_string(p) + "." + std::to_string(L.core_start + i) + "." + kinds[k];
                    if (!pair(b + "_a.weight", b + "_b.weight", p, L.core_start + i, kAttn + k)) return false;
                }
        for (int j = 0; j < L.coda; ++j)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "coda_lora." + g_loop_coda + "." + std::to_string(L.core_end + j) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight", 0, L.core_end + j, kAttn + k)) return false;
            }
        if (!need("meta.cd_omega", L.cd, L.coda)) return false;
        for (float& v : L.cd) v = std::min(1.0f, std::max(0.0f, v));
    } else {
    // 1. the workspace entry
    {
        std::vector<float> nsw, naw, ea, eb, gsb, gmb;
        std::vector<int64_t> sa;
        if (!need("workspace_entry.norm_s.weight", nsw, HD) || !need("workspace_entry.norm_a.weight", naw, HD)) return false;
        if (!get("workspace_entry.entry_a", ea, &sa) || sa.size() != 2 || sa[1] != 2 * HD || sa[0] > kLoopMaxRank) {
            err = "loop adapter: workspace_entry.entry_a missing or of the wrong shape"; return false;
        }
        L.entry_rank = (int) sa[0];
        if (!need("workspace_entry.entry_b", eb, HD * L.entry_rank) || !need("workspace_entry.g_state_base", gsb, HD) ||
            !need("workspace_entry.g_mix_base", gmb, HD)) return false;
        L.we_ns = put(nsw); L.we_na = put(naw); L.we_a = put(ea); L.we_b = put(eb);
        for (int p = 1; p < L.T; ++p) {
            std::vector<float> gs = gsb, gm = gmb;
            fold_pass("workspace_entry.g_state_pass", "workspace_entry.g_state_rem", gs, p - 1, L.T - 1 - p);
            fold_pass("workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", gm, p - 1, L.T - 1 - p);
            for (float& x : gs) x = std::tanh(x);
            if (L.drm) for (float& x : gm) x = std::tanh(x);
            L.we_gs.push_back(put(gs));
            L.we_gm.push_back(put(gm));
        }
    }
    // 2. the cross-pass mixers, one per core step
    for (int i = 0; i < L.core_end - L.core_start; ++i) {
        const std::string pf = "core_steps." + std::to_string(i) + ".mixer.";
        std::vector<float> nw, ma, mb, gm, dk;
        std::vector<int64_t> sa;
        if (!sf.tensors.count(pf + "norm.weight")) { L.mix.emplace_back(); continue; }   // no mixer at this step: R passes through
        if (!need(pf + "norm.weight", nw, HD)) return false;
        if (!get(pf + "mix_a", ma, &sa) || sa.size() != 2 || sa[1] != HD || sa[0] > kLoopMaxRank) { err = "loop adapter: " + pf + "mix_a missing or of the wrong shape"; return false; }
        L.mixer_rank = (int) sa[0];
        if (!need(pf + "mix_b", mb, HD * L.mixer_rank) || !need(pf + "gamma", gm, HD) || !need(pf + "delta_kappa", dk, HD)) return false;
        LoopA::Mix m;
        m.on = true;
        m.norm = put(nw); m.a = put(ma); m.b = put(mb);
        for (int p = 1; p < L.T; ++p) {
            std::vector<float> g = gm, d = dk;
            fold_pass(pf + "gamma_pass", pf + "gamma_rem", g, p - 1, L.T - 1 - p);
            fold_pass(pf + "dkappa_pass", pf + "dkappa_rem", d, p - 1, L.T - 1 - p);
            if (L.drm) { for (float& x : g) x = std::tanh(x); for (float& x : d) x = std::tanh(x); }
            m.g.push_back(put(g));
            m.dk.push_back(put(d));
        }
        L.mix.push_back(std::move(m));
    }
    if (std::none_of(L.mix.begin(), L.mix.end(), [](const LoopA::Mix& m) { return m.on; })) { err = "loop adapter: no cross-pass mixer in core_steps"; return false; }
    // 3. the LoRAs: B scaled by alpha / rank and the per-pass rank gate (1 + pass_delta + rem_delta)
    auto add_lora = [&](const std::string& pfx, int pass, int l, int t, int p_idx, int rem_idx) -> bool {
        std::vector<float> A, B;
        std::vector<int64_t> sa, sb;
        if (!get(pfx + ".lora_a", A, &sa)) return err.empty();   // absent is normal (GDN against QSA layers)
        if (!get(pfx + ".lora_b", B, &sb) || sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > kLoopMaxRank) {
            if (err.empty()) err = "loop adapter: bad LoRA pair " + pfx;
            return false;
        }
        const int rank = (int) sa[0];
        if (std::all_of(B.begin(), B.end(), [](float v) { return v == 0.0f; })) { ++L.zero_loras; return true; }   // a zero delta: nothing to run
        std::vector<float> gate((size_t) rank, 1.0f);
        if (p_idx >= 0) fold_pass(pfx + ".pass_delta", pfx + ".rem_delta", gate, p_idx, rem_idx);
        const float scale = L.alpha > 0.0f ? L.alpha / (float) rank : 1.0f;
        for (int64_t o = 0; o < sb[0]; ++o)
            for (int r = 0; r < rank; ++r) B[(size_t) o * rank + r] *= gate[(size_t) r] * scale;
        // GDN value heads: HF's grouped order into the GGUF's tiled one (loop_vhead.h): the rows of qkv's V block, of z, a
        // and b, and the input columns of out
        if (t == kGdnQkv || t == kGdnZ || t == kGdnA || t == kGdnB || t == kGdnOut) {
            const int64_t dv = t == kGdnA || t == kGdnB ? 1 : G_ZV / G_HV;
            const bool ok = t == kGdnOut ? loop_vhead_tile(A, sa[0], sa[1], false, 0, G_HK, G_HV, dv)
                                         : loop_vhead_tile(B, sb[0], sb[1], true, t == kGdnQkv ? G_CONV - G_ZV : 0, G_HK, G_HV, dv);
            if (!ok) { err = "loop adapter: " + pfx + " does not match the model's GDN value heads"; return false; }
        }
        LoopA::Lora x;
        x.a = put(A); x.b = put(B);
        x.in = (uint32_t) sa[1]; x.out = (uint32_t) sb[0]; x.rank = (uint32_t) rank;
        L.lora[LoopA::key(pass, l, t)] = x;
        ++L.hooks;
        return true;
    };
    for (int p = 1; p < L.T; ++p)
        for (int i = 0; i < L.core_end - L.core_start; ++i)
            for (int t = 0; t < kLoopT; ++t)
                if (!add_lora("core_steps." + std::to_string(i) + ".layer." + kLoopSuffix[t], p, L.core_start + i, t, p - 1, L.T - 1 - p)) return false;
    for (int j = 0; j < L.coda; ++j)
        for (int t = 0; t < kLoopT; ++t)
            if (!add_lora("coda." + std::to_string(j) + "." + kLoopSuffix[t], 0, L.core_end + j, t, -1, -1)) return false;
    }   // (not the dual-coda file)
    // the LoRA shapes against this model's projections (a different model's adapter stops here, not in a kernel)
    const uint32_t want_out[kLoopT] = {(uint32_t) G_CONV, (uint32_t) G_ZV, (uint32_t) G_HV, (uint32_t) G_HV, (uint32_t) N,
                                       (uint32_t) G_QFULL, (uint32_t) G_KV, (uint32_t) G_KV, (uint32_t) N, (uint32_t) nexp_,
                                       (uint32_t) NFF, (uint32_t) NFF, (uint32_t) N, (uint32_t) N, (uint32_t) N};
    const uint32_t want_in[kLoopT] = {(uint32_t) N, (uint32_t) N, (uint32_t) N, (uint32_t) N, (uint32_t) G_ZV, (uint32_t) N,
                                      (uint32_t) N, (uint32_t) N, (uint32_t) G_QOUT, (uint32_t) N, (uint32_t) N, (uint32_t) N,
                                      (uint32_t) NFF, (uint32_t) N, (uint32_t) N};
    for (const auto& [k, x] : L.lora) {
        const int t = (int) (k % kLoopT);
        if (x.in != want_in[t] || x.out != want_out[t]) {
            err = std::string("loop adapter: a ") + kLoopSuffix[t] + " LoRA is " + std::to_string(x.in) + " -> " + std::to_string(x.out) +
                  ", this model's projection " + std::to_string(want_in[t]) + " -> " + std::to_string(want_out[t]);
            return false;
        }
    }
    L.W = cx_->alloc(blob.size() * 4);
    std::memcpy(L.W.ptr, blob.data(), blob.size() * 4);
    const size_t rows = (size_t) MAXT * HD * 4;
    L.anchor = cx_->alloc(rows); L.mprev = cx_->alloc(rows); L.ns = cx_->alloc(rows); L.na = cx_->alloc(rows);
    L.rms = cx_->alloc((size_t) 4 * MAXT * HC); L.tmp = cx_->alloc((size_t) 4 * MAXT * kLoopMaxRank);
    L.flag = cx_->alloc((size_t) 4 * MAXT);
    std::memset(L.flag.ptr, 0, (size_t) 4 * MAXT);
    L.lib = cx_->compile(strata_metal::lib_loop(engine_msl_dir()).files, strata_metal::lib_loop(engine_msl_dir()).prelude);
    if (L.lib < 0) { err = "loop adapter: loop.metal did not compile"; return false; }
    const int n_mix = (int) std::count_if(L.mix.begin(), L.mix.end(), [](const LoopA::Mix& m) { return m.on; });
    std::fprintf(stderr, "strata metal: loop adapter %s: T=%d core=[%d,%d) coda=%d hooks=%d (zero LoRAs skipped %d) mixers %d entry rank %d mixer rank %d "
                 "delta_rms_match=%d pullback=%s (%.1f MB)\n",
                 g_loop_path.c_str(), L.T, L.core_start, L.core_end, L.coda, L.hooks, L.zero_loras, n_mix, L.entry_rank, L.mixer_rank,
                 (int) L.drm, L.pull ? g_loop_pullback.c_str() : "off", (double) blob.size() * 4 / 1e6);
    lp_ = lp.release();
    return true;
}

// the GDN / QSA state index of layer l on pass pass_ (extra passes: the slots after the model's own)
int Window::loop_gi(int l) const {
    const int base = l - l / G_QI;
    if (!lp_ || pass_ == 0) return base;
    int r = 0;
    for (int k = lp_->core_start; k < l; ++k) r += k % G_QI != G_QI - 1;
    return G_NGDN + (pass_ - 1) * lp_->ngc + r;
}
int Window::loop_qi(int l) const {
    const int base = l / G_QI;
    if (!lp_ || pass_ == 0) return base;
    int r = 0;
    for (int k = lp_->core_start; k < l; ++k) r += k % G_QI == G_QI - 1;
    return G_NL / G_QI + (pass_ - 1) * lp_->nqc + r;
}
bool Window::loop_tap_here(int l) const { return !lp_ || (lp_->core(l) ? pass_ == lp_->T - 1 : pass_ == 0); }
int Window::loop_extra_qsa() const { return lp_ ? (lp_->T - 1) * lp_->nqc : 0; }
// every GDN state slot with the physical layer whose weights it runs (fold, the slot lists)
std::vector<std::pair<int, int>> Window::gdn_slots() const {
    std::vector<std::pair<int, int>> v;
    for (int l = 0; l < G_NL; ++l)
        if (l % G_QI != G_QI - 1) v.push_back({l - l / G_QI, l});
    if (lp_)
        for (int p = 1; p < lp_->T; ++p) {
            int r = 0;
            for (int l = lp_->core_start; l < lp_->core_end; ++l)
                if (l % G_QI != G_QI - 1) v.push_back({G_NGDN + (p - 1) * lp_->ngc + r++, l});
        }
    return v;
}

// y[t] += B_eff (A x[t]) for the (pass_, l, target) LoRA, when there is one.  x / y: FP32 rows (x_stride, y_stride floats).
void Window::loop_lora(std::vector<mtl::Dispatch>& ds, int l, int t, const mtl::Buffer& x, uint32_t xs, const mtl::Buffer& y,
                       size_t y_off, uint32_t ys, int ntok) {
    if (!lp_) return;
    const LoopA::Lora* q = lp_->find(pass_, l, t);
    if (!q) return;
    struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } a{q->in, q->out, q->rank, xs, ys};
    mtl::Dispatch d1, d2;
    d1.p = P(lp_->lib, "loop_lora_a", {}, "loop_lora_a");
    d1.args = {mtl::Arg::B(x), mtl::Arg::B(lp_->W, q->a), mtl::Arg::B(lp_->tmp), mtl::Arg::V(a)};
    d1.grid[0] = q->rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
    nb_ = false;   // after the projection that wrote y (and whatever wrote x)
    push(ds, d1);
    if (lp_->dual && l >= lp_->core_end && (size_t) (l - lp_->core_end) < lp_->cd.size()) {   // the coda: the delta times cd_omega after </think>
        const float cd = lp_->cd[(size_t) (l - lp_->core_end)];
        d2.p = P(lp_->lib, "loop_lora_b_gated", {}, "loop_lora_b_gated");
        d2.args = {mtl::Arg::B(lp_->tmp), mtl::Arg::B(lp_->W, q->b), mtl::Arg::B(y, y_off), mtl::Arg::V(a), mtl::Arg::B(lp_->flag), mtl::Arg::V(cd)};
    } else {
        d2.p = P(lp_->lib, "loop_lora_b", {}, "loop_lora_b");
        d2.args = {mtl::Arg::B(lp_->tmp), mtl::Arg::B(lp_->W, q->b), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
    }
    d2.grid[0] = (q->out + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);
}
// the window rows' after-</think> flags (strata_dual_coda_loop_v1): row t is 1 from the first </think> token of the sequence on.  The sequence's
// first </think> position is kept across windows; a window starting at or before it (a rewind, a new prompt) forgets it first.
void Window::loop_flags(const int32_t* tokens, int Tn, int64_t pos0) {
    if (!lp_ || !lp_->dual) return;
    LoopA& L = *lp_;
    constexpr int32_t kThinkEnd = 248069;
    if (pos0 == 0 || pos0 <= L.close_pos) L.close_pos = INT64_MAX;
    float* f = L.flag.as<float>();
    for (int t = 0; t < Tn; ++t) {
        if (L.close_pos == INT64_MAX && tokens[t] == kThinkEnd) L.close_pos = pos0 + t;
        f[t] = pos0 + t >= L.close_pos ? 1.0f : 0.0f;
    }
}
bool Window::loop_has(int l, int t) const { return lp_ && lp_->find(pass_, l, t) != nullptr; }

// R_ with the last sublayer's pending write applied (gr_norm with apply; its xn_ output unused), as the PLE block does;
// the next layer's first read then must not apply it again (r_live_)
void Window::loop_materialize(std::vector<mtl::Dispatch>& ds, int l, int ntok) {
    const gguf::Tensor& tn = T("blk." + std::to_string(l) + ".hc_attn_norm.weight");
    GrArgs a{N, HC, LR, (uint32_t) ntok, 1u, eps_};
    mtl::Dispatch d;
    d.p = P(lib_, k_norm(), {}, k_norm());
    d.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_), mtl::Arg::V(a)};
    d.grid[0] = HC; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
    r_live_ = true;
}
void Window::loop_copy(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, const mtl::Buffer& dst, int ntok) {
    const uint32_t n = (uint32_t) ntok * HC * N;
    mtl::Dispatch d;
    d.p = P(lp_->lib, "loop_copy", {}, "loop_copy");
    d.args = {mtl::Arg::B(src), mtl::Arg::B(dst), mtl::Arg::V(n)};
    d.grid[0] = (n + 255) / 256; d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}
void Window::loop_gnorm(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, size_t w_off, const mtl::Buffer& out, bool rms, int ntok) {
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), 0, eps_};
    const uint32_t has = rms ? 1u : 0u;
    mtl::Dispatch d;
    d.p = P(lp_->lib, "loop_gnorm", {}, "loop_gnorm");
    d.args = {mtl::Arg::B(x), mtl::Arg::B(lp_->W, w_off), mtl::Arg::B(out), mtl::Arg::B(lp_->rms), mtl::Arg::V(a), mtl::Arg::V(has)};
    d.grid[0] = HC; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
}
// R_ = WorkspaceEntry(anchor, m_prev) for extra pass p (1..T-1)
void Window::loop_entry(std::vector<mtl::Dispatch>& ds, int p, int ntok) {
    LoopA& L = *lp_;
    if (L.dual) {   // every extra pass restarts from the core's input state (the trainer's R_entries[12])
        loop_copy(ds, L.anchor, R_, ntok);
        return;
    }
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), (uint32_t) L.entry_rank, eps_};
    nb_ = false;
    loop_gnorm(ds, L.mprev, L.we_ns, L.ns, false, ntok);
    nb_ = true;   // beside: the two norms are independent
    loop_gnorm(ds, L.anchor, L.we_na, L.na, true, ntok);
    mtl::Dispatch d1, d2;
    d1.p = P(L.lib, "loop_ws_a", {}, "loop_ws_a");
    d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.na), mtl::Arg::B(L.W, L.we_a), mtl::Arg::B(L.tmp), mtl::Arg::V(a)};
    d1.grid[0] = (uint32_t) L.entry_rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
    push(ds, d1);
    if (L.drm) {   // acc = tmp . B into na (free after loop_ws_a), RMS-matched to the anchor's stream RMS (L.rms), then combined
        loop_proj_b(ds, L.we_b, L.entry_rank, L.na, ntok);
        loop_rm_comb(ds, 0, L.anchor, L.ns, L.we_gs[(size_t) p - 1], L.we_gm[(size_t) p - 1], ntok);
        return;
    }
    d2.p = P(L.lib, "loop_ws_comb", {}, "loop_ws_comb");
    d2.args = {mtl::Arg::B(L.anchor), mtl::Arg::B(L.ns), mtl::Arg::B(L.rms), mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, L.we_b),
               mtl::Arg::B(L.W, L.we_gs[(size_t) p - 1]), mtl::Arg::B(L.W, L.we_gm[(size_t) p - 1]), mtl::Arg::B(R_), mtl::Arg::V(a)};
    d2.grid[0] = (uint32_t) (HC * N + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);
}
// R_ = CrossPassMixer_step(R_, m_prev) for extra pass p
void Window::loop_mixer(std::vector<mtl::Dispatch>& ds, int p, int step, int ntok) {
    LoopA& L = *lp_;
    const LoopA::Mix& m = L.mix[(size_t) step];
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), (uint32_t) L.mixer_rank, eps_};
    if (L.dual) {   // R = x + sigmoid(gate) * up(silu(down(rms(m_prev - x) * (1 + norm)))), eps 1e-6
        struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } da{N, HC, (uint32_t) (HC * N), (uint32_t) L.mixer_rank, 1e-6f};
        nb_ = false;
        mtl::Dispatch n1;
        n1.p = P(L.lib, "loop_dual_norm", {}, "loop_dual_norm");
        n1.args = {mtl::Arg::B(R_), mtl::Arg::B(L.mprev), mtl::Arg::B(L.W, m.norm), mtl::Arg::B(L.ns), mtl::Arg::V(da)};
        n1.grid[0] = 1; n1.grid[1] = (uint32_t) ntok; n1.tg[0] = 256;
        push(ds, n1);
        mtl::Dispatch d1, ds1, d2;
        struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } la{(uint32_t) (HC * N), 0, (uint32_t) L.mixer_rank, (uint32_t) (HC * N), 0};
        d1.p = P(L.lib, "loop_lora_a", {}, "loop_lora_a");
        d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.W, m.a), mtl::Arg::B(L.tmp), mtl::Arg::V(la)};
        d1.grid[0] = (uint32_t) L.mixer_rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
        push(ds, d1);
        const uint32_t nsil = (uint32_t) (ntok * L.mixer_rank);
        ds1.p = P(L.lib, "loop_silu", {}, "loop_silu");
        ds1.args = {mtl::Arg::B(L.tmp), mtl::Arg::V(nsil)};
        ds1.grid[0] = (nsil + 255) / 256; ds1.tg[0] = 256;
        push(ds, ds1);
        d2.p = P(L.lib, "loop_mix_comb", {}, "loop_mix_comb");
        d2.args = {mtl::Arg::B(R_), mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, m.b), mtl::Arg::B(L.W, m.g[(size_t) p - 1]),
                   mtl::Arg::B(L.W, m.dk[(size_t) p - 1]), mtl::Arg::B(R_), mtl::Arg::V(a)};
        d2.grid[0] = (uint32_t) (HC * N + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
        push(ds, d2);
        return;
    }
    if (!m.on) return;
    nb_ = false;
    loop_gnorm(ds, L.mprev, m.norm, L.ns, false, ntok);
    mtl::Dispatch d1, d2;
    struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } la{(uint32_t) (HC * N), 0, (uint32_t) L.mixer_rank, (uint32_t) (HC * N), 0};
    d1.p = P(L.lib, "loop_lora_a", {}, "loop_lora_a");
    d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.W, m.a), mtl::Arg::B(L.tmp), mtl::Arg::V(la)};
    d1.grid[0] = (uint32_t) L.mixer_rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
    push(ds, d1);
    if (L.drm) {   // acc RMS-matched to R's own stream RMS
        loop_proj_b(ds, m.b, L.mixer_rank, L.na, ntok);
        loop_rm_comb(ds, 1, R_, L.ns, m.g[(size_t) p - 1], m.dk[(size_t) p - 1], ntok);
        return;
    }
    d2.p = P(L.lib, "loop_mix_comb", {}, "loop_mix_comb");
    d2.args = {mtl::Arg::B(R_), mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, m.b), mtl::Arg::B(L.W, m.g[(size_t) p - 1]),
               mtl::Arg::B(L.W, m.dk[(size_t) p - 1]), mtl::Arg::B(R_), mtl::Arg::V(a)};
    d2.grid[0] = (uint32_t) (HC * N + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);
}
// acc[t, j] = tmp[t] . B[j] (rank r) into out                    (delta_rms_match)
void Window::loop_proj_b(std::vector<mtl::Dispatch>& ds, size_t b_off, int rank, const mtl::Buffer& out, int ntok) {
    LoopA& L = *lp_;
    struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } a{0, (uint32_t) (HC * N), (uint32_t) rank, 0, (uint32_t) (HC * N)};
    mtl::Dispatch d;
    d.p = P(L.lib, "loop_proj_b", {}, "loop_proj_b");
    d.args = {mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, b_off), mtl::Arg::B(out), mtl::Arg::V(a)};
    d.grid[0] = (uint32_t) (HC * N + 255) / 256; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
}
// one threadgroup per (stream, token): acc (in L.na) scaled by rms_target / rms(acc), then
//   mode 0 (entry):  R = base + g1 * (ns * rms_base - base) + g2 * acc      (base: the anchor, rms_base: L.rms)
//   mode 1 (mixer):  R = base + g2 * base + g1 * acc                        (base: R itself, its RMS computed here)
void Window::loop_rm_comb(std::vector<mtl::Dispatch>& ds, uint32_t mode, const mtl::Buffer& base, const mtl::Buffer& ns, size_t g1, size_t g2, int ntok) {
    LoopA& L = *lp_;
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), 0, eps_};
    mtl::Dispatch d;
    d.p = P(L.lib, "loop_rm_comb", {}, "loop_rm_comb");
    d.args = {mtl::Arg::B(base), mtl::Arg::B(ns), mtl::Arg::B(L.rms), mtl::Arg::B(L.na), mtl::Arg::B(L.W, g1), mtl::Arg::B(L.W, g2),
              mtl::Arg::B(R_), mtl::Arg::V(a), mtl::Arg::V(mode)};
    d.grid[0] = HC; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
}
// --loop-pullback at the coda's entry: R += c_s * (R - m_prev), m_prev the previous pass's core exit
void Window::loop_pullback(std::vector<mtl::Dispatch>& ds, int ntok) {
    LoopA& L = *lp_;
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), 0, eps_};
    struct { float c[4]; } c{{L.pull_c[0], L.pull_c[1], L.pull_c[2], L.pull_c[3]}};
    mtl::Dispatch d;
    d.p = P(L.lib, "loop_pullback", {}, "loop_pullback");
    d.args = {mtl::Arg::B(R_), mtl::Arg::B(L.mprev), mtl::Arg::V(a), mtl::Arg::V(c)};
    d.grid[0] = (uint32_t) (HC * N + 255) / 256; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}

// layers 1..NL-1 of a window, looped: prelude and core pass 0, the extra core passes, the coda
void Window::loop_layers(std::vector<mtl::Dispatch>& ds, int Tn, int64_t pos0) {
    if (!lp_) {
        for (int l = 1; l < G_NL; ++l) layer(ds, l, Tn, pos0);
        return;
    }
    LoopA& L = *lp_;
    pass_ = 0;
    for (int l = 1; l < L.core_end; ++l) {
        layer(ds, l, Tn, pos0);
        if (l == L.core_start - 1) { loop_materialize(ds, l, Tn); loop_copy(ds, R_, L.anchor, Tn); }
    }
    loop_materialize(ds, L.core_end - 1, Tn);
    for (int p = 1; p < L.T; ++p) {
        loop_copy(ds, R_, L.mprev, Tn);
        pass_ = p;
        for (int l = L.core_start; l < L.core_end; ++l) {
            if (l == L.core_start) loop_entry(ds, p, Tn);
            loop_mixer(ds, p, l - L.core_start, Tn);
            r_live_ = true;   // R_ is whole (the mixer wrote it): the layer's first read applies nothing
            layer(ds, l, Tn, pos0);
            loop_materialize(ds, l, Tn);
        }
    }
    if (L.pull) loop_pullback(ds, Tn);
    pass_ = 0;
    for (int l = L.core_end; l < G_NL; ++l) layer(ds, l, Tn, pos0);
}

