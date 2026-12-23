#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"

#include <cstdlib>
#include <cstring>

namespace strata::kernels {

static bool hakua_native_qsa_indexer_env_on() {
    const char* env = std::getenv("STRATA_NATIVE_QSA_INDEXER");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

void hakua_apply_native_qsa_indexer_defaults() {
    if (!hakua_native_qsa_indexer_env_on()) return;
    native_qsa_indexer_set_enabled(true);
    native_qsa_set_enabled(true);
    native_rope_set_enabled(true);
}

void hakua_apply_native_qsa_indexer_generate_defaults(bool& native_qsa_indexer, bool& native_qsa, bool& native_rope,
                                                      bool cli_native_qsa_indexer, bool cli_native_qsa,
                                                      bool cli_native_rope) {
    if (!hakua_native_qsa_indexer_env_on()) return;
    if (!cli_native_qsa_indexer) native_qsa_indexer = true;
    if (!cli_native_qsa) native_qsa = true;
    if (!cli_native_rope) native_rope = true;
}

}  // namespace strata::kernels