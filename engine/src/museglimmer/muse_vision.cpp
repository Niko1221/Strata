// CPU-only Muse 1.5 reader for serve.Vision. Build against llama.cpp cd2112d.
// Only model metadata and the projector are resident. The server supplies bounded
// RGB pixels in a private directory. No network access or media demuxing.
#include <mtmd.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

static int encode(mtmd_context *ctx, int width, int limit, const std::string &src, const std::string &dst) {
    std::ifstream in(src, std::ios::binary);
    uint32_t size[2];
    if (!in.read((char *)size, sizeof(size)) || !size[0] || !size[1] ||
        size[0] > 8192 || size[1] > 8192 || size[0]*size[1] > 16000000) return 0;
    std::vector<unsigned char> rgb(3*size[0]*size[1]);
    if (!in.read((char *)rgb.data(), rgb.size()) || in.peek() != EOF) return 0;
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
        mtmd_bitmap_init(size[0], size[1], rgb.data()), mtmd_bitmap_free);
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const mtmd_bitmap *images[] = {bitmap.get()};
    const char *marker = mtmd_default_marker();
    mtmd_input_text text{marker, std::strlen(marker), false, true};
    if (!bitmap || !chunks || mtmd_tokenize(ctx, chunks.get(), &text, images, 1) ||
        mtmd_input_chunks_size(chunks.get()) != 3) return 0;
    auto chunk = mtmd_input_chunks_get(chunks.get(), 1);
    int n = (int)mtmd_input_chunk_get_n_tokens(chunk);
    if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE ||
        n < 1 || n > limit || mtmd_input_chunk_get_n_pos(chunk) != n ||
        mtmd_decode_use_non_causal(ctx, chunk) || mtmd_encode_chunk(ctx, chunk)) return 0;
    const float *rows = mtmd_get_output_embd(ctx);
    if (!rows) return 0;
    for (int i = 0; i < n*width; ++i) if (!std::isfinite(rows[i])) return 0;
    int32_t header[] = {0x31455653, n, n, 1, width}; // SVE1, linear positions
    std::ofstream out(dst, std::ios::binary);
    out.write((char *)header, sizeof(header));
    out.write((const char *)rows, n*width*sizeof(float));
    out.close();
    return out ? n : 0;
}

int main(int argc, char **argv) {
    const char *model = nullptr, *proj = nullptr;
    auto params = mtmd_context_params_default();
    params.use_gpu = params.warmup = false;
    params.n_threads = 8;
    params.image_max_tokens = 1024;
    for (int i = 1; i < argc; i += 2) {
        if (i+1 == argc) return 2;
        std::string key(argv[i]);
        if (key == "--model") model = argv[i+1];
        else if (key == "--mmproj") proj = argv[i+1];
        else if (key == "--threads") params.n_threads = std::atoi(argv[i+1]);
        else if (key == "--max-tokens") params.image_max_tokens = std::atoi(argv[i+1]);
        else return 2;
    }
    if (!model || !proj || params.image_max_tokens < 1 || params.image_max_tokens > 1024 ||
        params.n_threads < 1) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.no_alloc = true; // vocab_only omits the model width
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    auto vocab = llama_model_load_from_file(model, mp);
    if (!vocab) return 1;
    int width = llama_model_n_embd_inp(vocab);
    auto ctx = mtmd_init_from_file(proj, vocab, params);
    if (!ctx || !mtmd_support_vision(ctx) || width <= 0 || width > 16384) return 1;
    std::cout << "READY " << width << " mtmd" << std::endl;
    std::string line;
    while (std::getline(std::cin, line) && line != "QUIT") {
        std::istringstream is(line);
        std::string cmd, src, dst;
        int n = 0;
        if (is >> cmd >> src >> dst && cmd == "ENC")
            n = encode(ctx, width, params.image_max_tokens, src, dst);
        if (n) std::cout << "OK " << n << std::endl;
        else std::cout << "ERR invalid Muse image or projection" << std::endl;
    }
    mtmd_free(ctx);
    llama_model_free(vocab);
    llama_backend_free();
}
