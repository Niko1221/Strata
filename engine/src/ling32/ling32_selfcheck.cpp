// src/ling32/ling32_selfcheck.cpp - see include/strata/ling32/ling32_selfcheck.hpp
#include "strata/ling32/ling32_selfcheck.hpp"

#include "strata/ling32/ling32_json.hpp"
#include "strata/ling32/ling32_sk.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::ling32 {

SelfcheckResult verify_section5_selfcheck(const std::vector<uint8_t>& s5, double tol) {
    SelfcheckResult res;
    try {
        if (s5.size() < 4) { res.error = "Section 5 is empty"; return res; }
        uint32_t jl;
        std::memcpy(&jl, s5.data(), 4);
        if (4ull + jl > s5.size()) { res.error = "Section 5 header runs past the section"; return res; }
        const json::JVal hdr = json::json_parse(std::string(reinterpret_cast<const char*>(s5.data()) + 4, jl));
        const uint8_t* blob = s5.data() + 4 + jl;
        const size_t blob_len = s5.size() - 4 - jl;
        const size_t x_off = static_cast<size_t>(hdr.at("x_offset").i());
        const json::JVal& recs = hdr.at("records");
        if (recs.a.empty()) { res.error = "Section 5 has no records"; return res; }
        const size_t n0 = static_cast<size_t>(recs.a[0].at("n_elems").i());
        if (x_off + n0 * 4 > blob_len) { res.error = "Section 5 x vector runs past the section"; return res; }
        std::vector<float> x(n0);
        std::memcpy(x.data(), blob + x_off, n0 * 4);
        std::vector<float> xh(n0);
        fwht128_f32(x.data(), xh.data(), n0);
        std::vector<quant::sk::BlockQ8_1_G64> xq(n0 / 64), xhq(n0 / 64);
        quant::sk::quantize_q8_1_g64(x.data(), xq.data(), n0);
        quant::sk::quantize_q8_1_g64(xh.data(), xhq.data(), n0);
        res.ok = true;
        for (const auto& r : recs.a) {
            SelfcheckRecord rec;
            rec.code_id = static_cast<int>(r.at("code_id").i());
            rec.n = static_cast<size_t>(r.at("n_elems").i());
            const size_t eo = static_cast<size_t>(r.at("enc_offset").i()), eb = static_cast<size_t>(r.at("enc_bytes").i());
            const size_t dof = static_cast<size_t>(r.at("dec_f16_offset").i());
            // the real file also holds records of codecs its expert slabs do not use (S1.5, S2_E8P ...): Strata's decoders check the ones it has,
            // S2_E8P (code 7: a codebook codec, not part of this engine) is reported as skipped
            const int sb = static_cast<int>(quant::sk::superblock_bytes(static_cast<quant::sk::SkCode>(rec.code_id)));
            if (!sb) {
                rec.skipped = true;
                res.records.push_back(rec);
                continue;
            }
            if (rec.n != n0 || rec.n % 256 || eb != rec.n / 256 * sb || eo + eb > blob_len || dof + rec.n * 2 > blob_len) {
                res.ok = false;
                res.error = "Section 5 record for code " + std::to_string(rec.code_id) + " is malformed";
                return res;
            }
            const auto code = static_cast<quant::sk::SkCode>(rec.code_id);
            std::vector<float> w(rec.n);
            quant::sk::dequant_sk_row(blob + eo, code, w.data(), rec.n);
            double dot = 0, dot_h = 0, mag = 0, mag_h = 0;
            for (size_t i = 0; i < rec.n; ++i) {
                uint16_t fh;
                std::memcpy(&fh, blob + dof + 2 * i, 2);
                // the file's fp16 `dec` was rounded from a GPU decode: a weight on a rounding boundary may land one fp16 step away (real file: 2 of 2560
                // for S6_K, 4 for S3_K); our float32 decode itself is bit-identical to the pack's CPU codec (ling32_codec_test).  Only a gap of 2+ steps counts.
                const int d = std::abs(static_cast<int>(f32_to_f16_bits(w[i])) - static_cast<int>(fh));
                if (d > 1) ++rec.dec_mismatch;
                else if (d == 1) ++rec.dec_ulp1;
                dot += static_cast<double>(w[i]) * x[i];
                dot_h += static_cast<double>(w[i]) * xh[i];
                mag += std::fabs(static_cast<double>(w[i]) * x[i]);
                mag_h += std::fabs(static_cast<double>(w[i]) * xh[i]);
            }
            rec.err_dot = std::fabs(dot - r.at("dot_f32").f()) / (mag + 1e-30);
            rec.err_dot_fwht = std::fabs(dot_h - r.at("dot_fwht128").f()) / (mag_h + 1e-30);
            rec.err_q8_dot = std::fabs(quant::sk::dot_sk_q8_1_row(blob + eo, code, xq.data(), rec.n) - dot) / (mag + 1e-30);
            rec.err_q8_fwht = std::fabs(quant::sk::dot_sk_q8_1_row(blob + eo, code, xhq.data(), rec.n) - dot_h) / (mag_h + 1e-30);
            const double e = std::fmax(rec.err_dot, rec.err_dot_fwht);
            if (e > res.max_rel_err) res.max_rel_err = e;
            if (rec.dec_mismatch || e > tol) res.ok = false;
            res.records.push_back(rec);
        }
        if (!res.ok && res.error.empty()) res.error = "Section 5 self-check: the codecs or the FWHT-128 disagree with the file's golden vectors";
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = std::string("Section 5: ") + e.what();
    }
    return res;
}

SelfcheckResult verify_section5_selfcheck(const Ling32File& f, double tol) {
    std::vector<uint8_t> s5;
    std::string err;
    if (!f.reader().read_section(5, s5, err)) {
        SelfcheckResult r;
        r.error = err;
        return r;
    }
    return verify_section5_selfcheck(s5, tol);
}

}  // namespace strata::ling32
