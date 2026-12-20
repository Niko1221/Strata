// ncx_gguf_serve.cpp - route a community GGUF to the native reader (see ncx_gguf_serve.hpp, issue #10327).
#include "ncx_gguf_serve.hpp"

#include "nc_engine.hpp"
#include "nc_http_server.hpp"
#include "nc_serve.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace ncx {

using namespace strata::nemochonk;

bool gguf_model_detected(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto magic_ok = [](const std::string& f) {
        std::ifstream in(f, std::ios::binary);
        char m[4] = {0, 0, 0, 0};
        return static_cast<bool>(in.read(m, 4)) && std::memcmp(m, "GGUF", 4) == 0;
    };
    if (fs::is_regular_file(path, ec)) return magic_ok(path);
    if (fs::is_directory(path, ec)) {
        // the first .gguf shard in sorted order carries the metadata header (shards are named ...-00001-of-0000N)
        std::vector<std::string> parts;
        for (const auto& e : fs::directory_iterator(path, ec)) {
            const std::string fn = e.path().filename().string();
            if (e.is_regular_file(ec) && fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0)
                parts.push_back(e.path().string());
        }
        std::sort(parts.begin(), parts.end());
        for (const auto& p : parts) if (magic_ok(p)) return true;
    }
    return false;
}

int gguf_serve_main(int argc, char** argv) {
    NcEngineOpts opts;
    NcHttpServerConfig http;
    int http_port = 0;
    int gpus = 0;
    int gen_n = 128;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string reasoning = "low";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "serve" || a == "--serve" || a == "--info") continue;  // the command was resolved by ncx_main
        else if (a == "--model") opts.model_dir = nx("--model");
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx("--ctx").c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx("--chunk").c_str()));
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx("--promote").c_str());
        else if (a == "--elastic") { const std::string v = nx("--elastic"); opts.elastic = (v == "1" || v == "on" || v == "true"); }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx("--kv-init").c_str()));
        else if (a == "--kv") {
            std::string v = nx("--kv");
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = NcKvType::Q8_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = NcKvType::Q4_0;
            else { std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, or q4_0)\n", v.c_str()); return 2; }
        }
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx("--lookup").c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx("--lookup-max-t").c_str());
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx("--cpu-threads").c_str());
        else if (a == "--gpus") gpus = std::atoi(nx("--gpus").c_str());
        else if (a == "--gpu-ids") opts.gpu_ids = parse_csv_ints(nx("--gpu-ids"));
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx("--peer-device").c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx("--peer-direct").c_str());
        else if (a == "--peer-auto") { nx("--peer-auto"); std::fprintf(stderr, "[ncx-gguf] --peer-auto (the host-link GPU swap) is not applied on the GGUF route; the card order is kept\n"); }
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx("--vram-experts-gb").c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx("--vram-reserve-gb").c_str());
        else if (a == "--vram-reserve-mib") opts.vram_reserve_gib = std::atof(nx("--vram-reserve-mib").c_str()) / 1024.0;
        else if (a == "--expert-profile") opts.expert_profile = nx("--expert-profile");
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx("--overlap").c_str()) != 0);
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx("--mtp").c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(a.c_str()); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx("--mtp-depth").c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx("--mtp-adaptive").c_str()) != 0);
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx("--mtp-sample").c_str()) != 0);
        else if (a == "--cuda-graph") opts.cuda_graph = (std::atoi(nx("--cuda-graph").c_str()) != 0) ? 1 : 0;
        else if (a == "--mmproj") opts.mmproj_path = nx("--mmproj");
        else if (a == "--port") http_port = std::atoi(nx("--port").c_str());
        else if (a == "--host") http.host = nx("--host");
        else if (a == "--served-model-name") http.served_model_name = nx("--served-model-name");
        else if (a == "--reasoning") reasoning = nx("--reasoning");
        else if (a == "--gen") gen_n = std::atoi(nx("--gen").c_str());
        else if (a == "--temp") temp = std::strtof(nx("--temp").c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx("--top-p").c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx("--min-p").c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx("--top-k").c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx("--seed"), uv)) seed = uv; }
        else std::fprintf(stderr, "[ncx-gguf] ignoring argument %s (not part of the GGUF serve flag set)\n", a.c_str());
    }

    if (opts.model_dir.empty()) { std::fprintf(stderr, "ERROR: --model DIR is required\n"); return 2; }
    if (gpus > 0) {
        opts.gpu_ids.clear();
        for (int g = 0; g < gpus; ++g) opts.gpu_ids.push_back(g);
    }

    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    TekkenTokenizer tok;
    if (!tok.load_auto(opts.model_dir, err)) {
        std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (http_port > 0) {
        http.port = http_port;
        http.default_reasoning_effort = reasoning;
        http.default_temp = temp;
        http.default_top_p = top_p;
        http.default_min_p = min_p;
        http.default_top_k = top_k;
        http.default_seed = seed;
        http.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http,
                                      [](const std::vector<float>& lg, float t, float tp, float mp, int tk, std::mt19937_64& rng) {
                                          return sample_logits(lg, t, tp, mp, tk, rng);
                                      });
    }
    return run_serve(eng, opts);
}

}  // namespace ncx
