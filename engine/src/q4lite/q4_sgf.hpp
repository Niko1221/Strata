#pragma once

#include "q4_attn.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

struct SgfConfig {
    bool enabled = false;
    int anchor_cap = 64;
    int gist_cap = 768;
    int recall_cap = 256;
    int bridge_cap = 64;
    int window_cap = 384;
    int frame_span = 1536;
    float mass_alpha = 1.0f;
    float lambda_mass = 0.08f;
    float lambda_read = 0.20f;
    float read_decay = 0.985f;
    bool filter_sinks = true;

    int br_buf_cap() const { return (gist_cap > 0) ? (bridge_cap > 256 ? bridge_cap : 256) : (bridge_cap > 0 ? bridge_cap : 0); }
    int gist_buf_cap() const { return (gist_cap > 0) ? (gist_cap + br_buf_cap()) : 0; }
    int total_buf_slots() const { return anchor_cap + gist_buf_cap() + recall_cap + br_buf_cap() + window_cap; }
};

struct SgfStats {
    int64_t true_len = 0;
    int n_anchor = 0;
    int n_gist = 0;
    int n_recall = 0;
    int n_bridge = 0;
    int n_window = 0;
    int64_t total_merges = 0;
    int64_t sinks_filtered = 0;
    size_t resident_bytes = 0;
};

struct SgfDecodeStepDev {
    int32_t to_anc;
    int32_t dst_slot;
    int32_t overflow;
    int32_t old_win_head;
    int32_t win_head;
    int32_t br_start;
    int32_t n_anc;
    int32_t n_rec;
    int32_t n_br;
    int32_t n_win;
    float pos0;
    int64_t true_len;
};

struct SgfLayerState {
    SgfConfig cfg;
    int nkv = 2, nh = 16, hd = 256, n_rot = 64;
    double rope_theta = 1.0e7;

    uint16_t *anc_k = nullptr, *anc_v = nullptr;
    float *anc_pos = nullptr;

    uint16_t *gist_k = nullptr, *gist_v = nullptr;
    float *gist_mass = nullptr, *gist_pos = nullptr, *gist_read = nullptr;

    uint16_t *rec_k = nullptr, *rec_v = nullptr;
    float *rec_pos = nullptr;

    uint16_t *br_k = nullptr, *br_v = nullptr;
    float *br_pos = nullptr;
    uint8_t *br_sink = nullptr;

    uint16_t *win_k = nullptr, *win_v = nullptr;
    float *win_pos = nullptr;
    uint8_t *win_sink = nullptr;

    float *merge_cost = nullptr;
    float *frame_pos = nullptr;
    float *frame_mass = nullptr;
    int32_t *frame_tier = nullptr;
    uint16_t *act_k = nullptr;
    uint16_t *act_v = nullptr;
    int32_t *d_gist_cnt = nullptr;
    int64_t *d_counters = nullptr;

    float *q_normed = nullptr;
    float *k_normed = nullptr;
    float *attn_out = nullptr;
    uint8_t *d_sink_in = nullptr;
    float *d_inv_freq = nullptr;
    SgfDecodeStepDev *d_dec_step = nullptr;
    float *d_split_part = nullptr;

    void* arena = nullptr;
    size_t arena_bytes = 0;

    int64_t true_len = 0;
    int n_anchor = 0;
    mutable int n_gist[8] = {0};
    int n_recall = 0;
    int n_bridge = 0;
    int n_window = 0;
    int win_head = 0;
    mutable int64_t total_merges = 0;
    mutable int64_t sinks_filtered = 0;
    SgfDecodeStepDev h_dec_step{};
    uint8_t h_dec_sink = 0;
};

bool sgf_layer_init(SgfLayerState& st, const AttnShape& s, const SgfConfig& cfg, double rope_theta, cudaStream_t stream, std::string& err);
void sgf_layer_free(SgfLayerState& st);
void sgf_layer_reset(SgfLayerState& st, cudaStream_t stream);
void sgf_layer_clear_recall(SgfLayerState& st);

bool sgf_attn_run(SgfLayerState& st, const AttnWeights& w, const float* q_proj, const float* k_proj, const float* v_proj,
                  int N, const uint8_t* sink_flags, float* out, cudaStream_t stream, std::string& err);

bool sgf_prepare_decode_step(SgfLayerState& st, uint8_t sink_flag, cudaStream_t stream, std::string& err);
bool sgf_attn_decode_dev(SgfLayerState& st, const AttnWeights& w, const float* q_proj, const float* k_proj, const float* v_proj,
                         float* out, cudaStream_t stream, std::string& err);

bool sgf_capture_to_recall(SgfLayerState& dst_slot0, const AttnWeights& w, const float* k_proj, const float* v_proj,
                           int total_N, int rec_offset, int rec_len, float orig_true_pos, cudaStream_t stream, std::string& err);

SgfStats sgf_layer_stats(const SgfLayerState& st);

}
