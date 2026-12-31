// gpu: multi-sequence decode batching (STRATA_NEMOTRON_SEQS)

#include "internal.hpp"
#include "kernels_moe.cuh"

namespace strata::nemotron {

void GpuForward::Impl::set_seq(int s) {
    cur_seq = s;
    for (auto& L : layers) {
        if (L.mamba_slot >= 0) {
            const size_t idx = (size_t)s * (size_t)mamba_slots + (size_t)L.mamba_slot;
            L.conv_st = d_conv_st + idx * (size_t)conv_state_per;
            L.ssm_st = d_ssm_st + idx * (size_t)ssm_state_per;
        }
    }
}

// One decode step over n independent sequences: row i feeds token tokens[i] into slot slots[i] (its position in
// seq_pos[slot]), the row's residual goes through d_xb row i.  Every layer runs the solo decode kernels per row
// (mamba_row/attn_row/moe_row with the native_quantize_q8_1 quantizer of step()), so a row's arithmetic is
// bit-identical to the solo path at any batch size.  Row logits land in batch_logits [n x n_vocab].
void GpuForward::Impl::decode_rows(const int32_t* tokens, const int* slots, int n) {
    const Geometry& g = *this->g;
    const Weights& w = *this->w;
    const int64_t e = (int64_t)g.n_embd;
    for (int i = 0; i < n; ++i) {
        dequant_row_to(embed_cpu, tokens[i], x_.data());
        cu(cudaMemcpyAsync(d_xb + (size_t)i * (size_t)e, x_.data(), (size_t)e * sizeof(float), cudaMemcpyHostToDevice, st),
           "batch emb h2d");
    }
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        const LayerWeights& lw = w.layers[(size_t)il];
        k_rmsnorm_rows<<<(unsigned)n, 256, 0, st>>>(d_xb, layers[(size_t)il].norm, d_xnb, (int)e, (float)g.eps);
        if (lw.is_mamba) {
            for (int i = 0; i < n; ++i) {
                strata::kernels::native_quantize_q8_1(d_xnb + (size_t)i * (size_t)e, d_xq, (int)e, 1, st);
                set_seq(slots[i]);
                pos = seq_pos[(size_t)slots[i]];
                mamba_row(il, (const uint8_t*)d_xq, d_xb + (size_t)i * (size_t)e);
            }
        } else if (lw.is_attn) {
            for (int i = 0; i < n; ++i) {
                strata::kernels::native_quantize_q8_1(d_xnb + (size_t)i * (size_t)e, d_xq, (int)e, 1, st);
                set_seq(slots[i]);
                pos = seq_pos[(size_t)slots[i]];
                attn_row(il, (const uint8_t*)d_xq, d_xb + (size_t)i * (size_t)e);
            }
        } else {
            ++slot_epoch;   // one epoch for the whole layer: every row's slots stay protected until the layer drains
            for (int i = 0; i < n; ++i) {
                strata::kernels::native_quantize_q8_1(d_xnb + (size_t)i * (size_t)e, d_xq, (int)e, 1, st);
                moe_row(il, d_xnb + (size_t)i * (size_t)e, (const uint8_t*)d_xq, d_xb + (size_t)i * (size_t)e);
            }
        }
        cu(cudaEventRecord(slots_free_ev, st), "slots free");
    }
    k_rmsnorm_rows<<<(unsigned)n, 256, 0, st>>>(d_xb, d_outnorm, d_xnb, (int)e, (float)g.eps);
    batch_logits.assign((size_t)n * (size_t)g.n_vocab, 0.0f);
    for (int i = 0; i < n; ++i) {
        strata::kernels::native_quantize_q8_1(d_xnb + (size_t)i * (size_t)e, d_xq, (int)e, 1, st);
        strata::kernels::native_mmvq(head.type, head.w, d_xq, d_y, (int)head.n_in, (int)head.n_out, 1, st);
        d2h(batch_logits.data() + (size_t)i * (size_t)g.n_vocab, d_y, (int)g.n_vocab);
    }
    sync();
}

void GpuForward::prefill_seq(int s, const int32_t* tokens, int64_t n) {
    Impl& I = *impl_;
    I.set_seq(s);
    // the slot's sequence state starts clean: its conv/ssm rows are zeroed, its KV rows are written from pos 0
    for (auto& L : I.layers) {
        if (L.mamba_slot >= 0) {
            cu(cudaMemsetAsync(L.conv_st, 0, (size_t)I.conv_state_per * sizeof(float), I.st), "zero conv_st");
            cu(cudaMemsetAsync(L.ssm_st, 0, (size_t)I.ssm_state_per * sizeof(float), I.st), "zero ssm st");
        }
    }
    pos_ = 0;
    I.seq_pos[(size_t)s] = 0;
    prefill(tokens, n, false);
    I.seq_pos[(size_t)s] = pos_;
}

void GpuForward::step_batch(const int32_t* tokens, const int* slots, int n) {
    if (!impl_ || n <= 0) return;
    Impl& I = *impl_;
    I.decode_rows(tokens, slots, n);
    for (int i = 0; i < n; ++i) I.seq_pos[(size_t)slots[i]] += 1;
}

const std::vector<float>& GpuForward::batch_logits() const {
    static const std::vector<float> empty;
    return impl_ ? impl_->batch_logits : empty;
}

int GpuForward::n_seqs() const { return impl_ ? (int)impl_->n_seqs : 1; }

}  // namespace strata::nemotron
