// Exercise the real serve scheduler with recurrent state and append-only global KV, without a GPU.
#include "ink_serve.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
void require(bool ok) { if (!ok) std::abort(); }
class MockBackend final : public ink2::InkBackend {
    struct Checkpoint { std::vector<int64_t> prefix; uint64_t recurrent = 0; };
    std::vector<int64_t> global[2];   // a token id, or for a picture row 1<<40 | a hash of its embedding row (so a restore after a DIFFERENT picture is caught)
    int hidden = 8;
    uint64_t recurrent[2] = {};
    int position[2] = {};
    Checkpoint prompt[2], shared[2];
    bool save(int s, int n, Checkpoint& ck) {
        require(position[s] == n);
        if (std::getenv("INK_TEST_NO_CHECKPOINT")) return false;
        ck.prefix.assign(global[s].begin(), global[s].begin() + n);
        ck.recurrent = recurrent[s];
        return true;
    }
    bool restore(int s, int n, const Checkpoint& ck) {
        if (ck.prefix.empty() || static_cast<int>(ck.prefix.size()) != n) return false;
        // A snapshot of recurrent state alone cannot repair overwritten global KV.
        require(global[s].size() >= ck.prefix.size());
        require(std::equal(ck.prefix.begin(), ck.prefix.end(), global[s].begin()));
        position[s] = n;
        recurrent[s] = ck.recurrent;
        return true;
    }
    // what a real backend's teardown does to the stack below main (CUDA / driver calls, free lists): it reuses the frames the serve loop had
#if defined(_MSC_VER)
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
    static void scribble_stack(int depth) {
        volatile unsigned char buf[16384];
        for (size_t i = 0; i < sizeof buf; ++i) buf[i] = 0xA5;
        if (depth > 0) scribble_stack(depth - 1);
        buf[0] = buf[sizeof buf - 1];
    }
public:
    // INK_TEST_SLOW_TEARDOWN_MS: the real backends take seconds to free a model after the serve loop returns (QUIT); the shutdown test uses this
    // to hold that window open while the client has already closed stdin, and the stack below main is overwritten as a real teardown does.
    ~MockBackend() override {
        if (const char* ms = std::getenv("INK_TEST_SLOW_TEARDOWN_MS")) {
            scribble_stack(16);
            std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(ms)));
        }
    }
    // with a Vision folder the backend answers to a GPU name, or the picture-reader rule would send pictures to the CPU encoder (which needs real weights)
    const char* backend_name() const noexcept override { return std::getenv("INK_TEST_VISION") ? "cuda-mock" : "prefix-test"; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile& m, const ink2::BackendOpts&, std::string&) override { hidden = m.m.c.hidden; return true; }
    bool alloc_slot(int s, int, ink2::KvDtype, std::string&) override { reset_slot(s); return true; }
    void free_slot(int s) override { reset_slot(s); }
    void reset_slot(int s) override { global[s].clear(); recurrent[s] = 0; position[s] = 0; prompt[s] = {}; shared[s] = {}; }
    void snapshot_slot(int) override {}
    void rollback_slot(int s, int keep_len) override { position[s] = keep_len; }
    bool selfcheck(std::string&) override { return true; }
    bool save_prompt_checkpoint(int s, int n) override { return save(s, n, prompt[s]); }
    bool restore_prompt_checkpoint(int s, int n) override { return restore(s, n, prompt[s]); }
    bool supports_shared_checkpoint() const override { return !std::getenv("INK_TEST_NO_CHECKPOINT"); }
    bool save_shared_checkpoint(int s, int n) override { return save(s, n, shared[s]); }
    bool restore_shared_checkpoint(int s, int n) override { return restore(s, n, shared[s]); }
    // the picture reader of the test: rows = the grid, every value a function of the pixels (so two pictures differ, the same picture gives the same rows);
    // one line per call into INK_TEST_ENCODE_LOG (the test counts them: a picture served from the cache does not come here)
    bool encode_image(const ink2::ImageRec& img, std::vector<float>& out, std::string&) override {
        uint64_t h = 1469598103934665603ull;
        for (float f : img.pixel_values) { uint32_t u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
        const int rows = img.num_lm_tokens();
        out.resize(static_cast<size_t>(rows) * hidden);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < hidden; ++c) out[static_cast<size_t>(r) * hidden + c] = static_cast<float>((h >> ((r + c) % 40)) & 0xff) / 255.0f + r;
        if (const char* lf = std::getenv("INK_TEST_ENCODE_LOG")) { if (FILE* f = std::fopen(lf, "a")) { std::fprintf(f, "encode %dx%d\n", img.grid_h, img.grid_w); std::fclose(f); } }
        return true;
    }
    // #7620: a parked conversation = the slot's global K/V up to n and its prompt-end checkpoint; putting it back rewrites the K/V (the restore above then finds it intact)
    struct MockParked final : ink2::InkBackend::ParkedState {
        std::vector<int64_t> global;     // (int64: a picture row is 1<<40 | a hash of its embedding row)
        Checkpoint ck;
        size_t bytes() const override { return (global.size() + ck.prefix.size()) * sizeof(int64_t) + 64; }
        // 0.2.25 item 1: "MKP1", n_global, n_prefix (uint64), recurrent (uint64), then the two arrays
        bool serialize(std::vector<uint8_t>& out) const override {
            if (std::getenv("INK_TEST_NO_SERIALIZE")) return false;
            out.clear();
            auto put = [&](const void* p, size_t n) { const uint8_t* b = static_cast<const uint8_t*>(p); out.insert(out.end(), b, b + n); };
            const uint32_t magic = 0x31504B4Du;
            const uint64_t ng = global.size(), np = ck.prefix.size(), rec = ck.recurrent;
            put(&magic, 4); put(&ng, 8); put(&np, 8); put(&rec, 8);
            put(global.data(), global.size() * 8); put(ck.prefix.data(), ck.prefix.size() * 8);
            return true;
        }
    };
    std::unique_ptr<ink2::InkBackend::ParkedState> parked_from_bytes(const uint8_t* b, size_t n) override {
        if (n < 28) return nullptr;
        uint32_t magic; uint64_t ng, np, rec;
        std::memcpy(&magic, b, 4); std::memcpy(&ng, b + 4, 8); std::memcpy(&np, b + 12, 8); std::memcpy(&rec, b + 20, 8);
        if (magic != 0x31504B4Du || ng > (n - 28) / 8 || np > (n - 28) / 8 - ng || 28 + (ng + np) * 8 != n) return nullptr;
        auto p = std::make_unique<MockParked>();
        p->global.resize(ng); p->ck.prefix.resize(np); p->ck.recurrent = rec;
        std::memcpy(p->global.data(), b + 28, ng * 8); std::memcpy(p->ck.prefix.data(), b + 28 + ng * 8, np * 8);
        return p;
    }
    // INK_TEST_IDENTITY changes what a file is bound to (a file of another identity must be refused); INK_TEST_NO_IDENTITY: this load cannot export a conversation
    std::string conversation_identity() const override {
        if (std::getenv("INK_TEST_NO_IDENTITY")) return std::string();
        const char* id = std::getenv("INK_TEST_IDENTITY");
        return std::string("mock;") + (id ? id : "v1");
    }
    bool can_park() const override { return !std::getenv("INK_TEST_NO_PARK"); }
    std::unique_ptr<ink2::InkBackend::ParkedState> park_slot(int s, int n) override {
        if (std::getenv("INK_TEST_NO_PARK") || n <= 0 || static_cast<int>(prompt[s].prefix.size()) != n || static_cast<int>(global[s].size()) < n) return nullptr;
        auto p = std::make_unique<MockParked>();
        p->global.assign(global[s].begin(), global[s].begin() + n);
        p->ck = std::move(prompt[s]);
        prompt[s] = {};
        return p;
    }
    bool unpark_slot(int s, int n, ink2::InkBackend::ParkedState& st) override {
        auto* p = dynamic_cast<MockParked*>(&st);
        if (std::getenv("INK_TEST_UNPARK_FAILS") || !p || static_cast<int>(p->ck.prefix.size()) != n || static_cast<int>(p->global.size()) != n) return false;
        global[s] = p->global;
        prompt[s] = p->ck;
        position[s] = n;
        recurrent[s] = p->ck.recurrent;
        return true;
    // INK_TEST_DSPARK=1: a deterministic drafter that predicts the mock model's own argmax chain —
    // every draft is accepted, which exercises the speculative paths without a GPU. Needed by the
    // logprobs/draft-mutex regression: the serve loop only reaches the spec paths when use_dspark is on.
    bool dspark_enabled() const { return std::getenv("INK_TEST_DSPARK") != nullptr; }
    bool dspark_ready() const override { return dspark_enabled(); }
    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft,
                     int32_t* out, std::string&) override {
        (void)anchor_pos;
        if (!dspark_enabled()) return 0;
        uint64_t r = recurrent[slot];
        for (int i = 0; i < max_draft; ++i) {
            r = r * 131 + (i == 0 ? anchor_tok : out[i - 1]);
            out[i] = 1 + static_cast<int32_t>(r % 62);
        }
        return max_draft;
    }
    bool forward_batch(const ink2::StepBatch& b, float* logits, ink2::TapCapture*, std::string&) override {
        int row = 0;
        for (int i = 0; i < b.n_tokens; ++i) {
            int s = b.slot_ids[i], p = b.pos[i];
            require(position[s] == p);
            int64_t v = b.token_ids[i];
            if (b.img_embed_idx[i] >= 0) {      // a picture row: its embedding stands for the token, as in a real backend
                const float* row = b.img_embeds + static_cast<size_t>(b.img_embed_idx[i]) * hidden;
                uint64_t h = 1469598103934665603ull;
                for (size_t k = 0; k < static_cast<size_t>(hidden) * sizeof(float); ++k) h = (h ^ reinterpret_cast<const unsigned char*>(row)[k]) * 1099511628211ull;
                v = (1ll << 40) | static_cast<int64_t>(h & 0xffffffffffull);
            }
            global[s].resize(p + 1);
            global[s][p] = v;
            recurrent[s] = recurrent[s] * 131 + static_cast<uint64_t>(v);
            ++position[s];
            if (b.want_logits[i]) {
                std::fill(logits + row * 64, logits + (row + 1) * 64, -10.0f);
                logits[row * 64 + 1 + recurrent[s] % 62] = 10.0f;
                ++row;
            }
        }
        return true;
    }
};
}
int main() {
    ink2::InkModelFile model;
    model.m.c.vocab_unpadded = 64;
    model.m.c.eos_token_id = 63;
    model.m.c.eot_token_id = 63;
    ink2::ServeConfig cfg;
    cfg.bopts.parallel = 2;
    cfg.bopts.chunk = 64;
    cfg.bopts.max_ctx = 32768;
    cfg.draft_mode = std::getenv("INK_TEST_DSPARK") ? "auto" : "off";
    if (const char* t = std::getenv("INK_TEST_TAIL_ROLE")) cfg.tail_role_token = std::atoll(t);   // --tail-role-token
    if (const char* v = std::getenv("INK_TEST_VISION")) {   // a folder with config.json + a tiny safetensors of the required tensor names (the test writes it)
        cfg.vision_path = v;
        cfg.bopts.vision_reader = "gpu";                     // read pictures through MockBackend::encode_image
        model.m.c.hidden = 8;
        model.m.c.image_token_id = 60;
    }
    if (const char* t = std::getenv("INK_TEST_SLOT_CACHE_MIB")) cfg.slot_cache_bytes = std::atoll(t) * 1048576LL;   // --slot-cache-mib
    if (const char* t = std::getenv("INK_TEST_SLOT_CACHE_BYTES")) cfg.slot_cache_bytes = std::atoll(t);   // the same in bytes (a budget the toy states fill)
    cfg.park_min_tokens = 8;            // the test prompts are 24 tokens long
    if (const char* d = std::getenv("INK_TEST_CONV_DIR")) {   // --conversation-cache-dir
        cfg.conv_cache_dir = d;
        cfg.conv_cache_bytes = std::getenv("INK_TEST_CONV_BYTES") ? std::atoll(std::getenv("INK_TEST_CONV_BYTES")) : (64ll << 20);
    }
    int rc;
    {
        MockBackend backend;
        rc = ink2::run_serve_loop(cfg, model, backend);
    }                                   // the backend is torn down here, as in ink_main.cpp
    ink2::leave_after_quit(rc);
}
