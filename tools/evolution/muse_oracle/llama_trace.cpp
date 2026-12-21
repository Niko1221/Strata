#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cmath>
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>
static int step;
static FILE *out;
static bool cb(ggml_tensor *t, bool ask, void *) {
  if (ask)
    return strstr(t->name, "l_out-") == t->name ||
           !strcmp(t->name, "embd_norm");
  if (t->type != GGML_TYPE_F32 || t->ne[1] != 1)
    abort();
  fprintf(stderr, "%d %s %lld\n", step, t->name, (long long)t->ne[0]);
  if (fwrite(t->data, 4, t->ne[0], out) != (size_t)t->ne[0])
    abort();
  return true;
}
#define FN(lib, f)                                                             \
  auto f = (decltype(&::f))GetProcAddress(lib, #f);                            \
  if (!f) {                                                                    \
    fprintf(stderr, "missing %s\n", #f);                                       \
    return 3;                                                                  \
  }
int main(int argc, char **argv) {
  if (argc < 4)
    return 1;
  // --continue N feeds back N greedy predictions. The first N top tokens
  // form the target continuation. The final row predicts one extra token.
  int first = 3, extra = 0;
  if (!strcmp(argv[3], "--continue")) {
    if (argc < 6)
      return 1;
    first = 5;
    extra = atoi(argv[4]);
    if (extra < 1 || extra > 255)
      return 1;
  }
  if (argc - first + extra > 256)
    return 1;
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
  auto dll = LoadLibraryA("llama.dll");
  auto gg = LoadLibraryA("ggml.dll");
  FN(gg, ggml_backend_load_all_from_path)
  FN(dll, llama_backend_init)
  FN(dll, llama_model_get_vocab)
  FN(dll, llama_vocab_n_tokens)
  FN(dll, llama_model_default_params)
  FN(dll, llama_context_default_params)
  FN(dll, llama_model_load_from_file)
  FN(dll, llama_init_from_model)
  FN(dll, llama_batch_get_one)
  FN(dll, llama_decode)
  FN(dll, llama_get_logits_ith)
  FN(dll, llama_free)
  FN(dll, llama_model_free)
  ggml_backend_load_all_from_path("llama");
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  auto m = llama_model_load_from_file(argv[1], mp);
  if (!m)
    return 4;
  auto cp = llama_context_default_params();
  cp.n_ctx = 256;
  cp.n_batch = 1;
  cp.n_ubatch = 1;
  cp.n_threads = 1;
  cp.n_threads_batch = 1;
  cp.type_k = cp.type_v = GGML_TYPE_F32;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  cp.cb_eval = cb;
  auto ctx = llama_init_from_model(m, cp);
  if (!ctx)
    return 5;
  out = fopen(argv[2], "wbx");
  if (!out)
    return 6;
  llama_token greedy = 0;
  for (step = 0; step < argc - first + extra; step++) {
    llama_token tok = step < argc - first ? atoi(argv[step + first]) : greedy;
    if (tok < 0 || tok >= llama_vocab_n_tokens(llama_model_get_vocab(m)))
      return 1;
    auto batch = llama_batch_get_one(&tok, 1);
    if (llama_decode(ctx, batch))
      return 7;
    auto logits = llama_get_logits_ith(ctx, -1);
    if (!logits)
      return 8;
    const size_t n = llama_vocab_n_tokens(llama_model_get_vocab(m));
    if (!n || !std::all_of(logits, logits + n, [](float x) { return std::isfinite(x); }))
      return 10;
    greedy = (llama_token)(std::max_element(logits, logits + n) - logits);
    if (fwrite(logits, sizeof(float), n, out) != n)
      return 9;
  }
  if (fclose(out))
    return 10;
  llama_free(ctx);
  llama_model_free(m);
}
