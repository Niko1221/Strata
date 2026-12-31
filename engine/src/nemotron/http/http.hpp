// http: a minimal OpenAI-compatible HTTP server for the Nemotron 3.5 Lightning CUDA path.
// src/nemotron/nemotron_http.hpp - a minimal OpenAI-compatible HTTP server for the Nemotron 3.5 Lightning CUDA path.
// GET /health, GET /v1/models, POST /v1/chat/completions (greedy decode; stream and non-stream).
#pragma once

#include <cstdint>
#include <string>

namespace strata::nemotron {

/// Loads the model, binds the weights, starts the CUDA decode path and serves on 127.0.0.1:port until killed.
/// thinking_budget_default: --thinking-budget N, the default reasoning-token cap for requests that name none (0 = off).
int run_http(const std::string& model_path, int port, int64_t max_ctx, double vram_frac, int thinking_budget_default = 0);

}  // namespace strata::nemotron
