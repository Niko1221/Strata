// Host-only regression coverage for legacy NemoChonk GGUF IQ formats.
#include "nc_cpu_mxfp4.hpp"
#include "nc_test_checks.hpp"
#include "ncx/ncx_iq_codec.cuh"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

using namespace strata::nemochonk;

namespace {
struct Case { uint32_t gid; NcQuantType qt; int codec; const char* name; size_t bytes; };
constexpr std::array<Case, 5> kCases{{
    {16, NcQuantType::IQ2_XXS, ncx::DC_IQ2_XXS, "IQ2_XXS", 66},
    {17, NcQuantType::IQ2_XS,  ncx::DC_IQ2_XS,  "IQ2_XS",  74},
    {19, NcQuantType::IQ1_S,   ncx::DC_IQ1_S,   "IQ1_S",   50},
    {22, NcQuantType::IQ2_S,   ncx::DC_IQ2_S,   "IQ2_S",   82},
    {23, NcQuantType::IQ4_XS,  ncx::DC_IQ4_XS,  "IQ4_XS", 136},
}};

bool test_metadata() {
    bool ok = true;
    for (const auto& c : kCases) {
        NcQuantType got = NcQuantType::UNKNOWN;
        ok &= nc_qtype_from_gguf(c.gid, got) && got == c.qt;
        ok &= std::string_view(nc_qtype_name(c.qt)) == c.name;
        ok &= nc_qtype_block_elems(c.qt) == 256 && nc_qtype_block_bytes(c.qt) == c.bytes;
        ok &= nc_qtype_row_bytes(c.qt, 512) == 2 * c.bytes && nc_qtype_is_kquant(c.qt);
        ok &= static_cast<int>(c.qt) == c.codec;
        ok &= nc_test::run_dense_m(c.qt, 16);
    }
    std::printf("[%s] five IQ mappings and M=16 dense-prefill policy\n", ok ? "PASS" : "FAIL");
    return ok;
}

template <size_t N>
bool expect_prefix(NcQuantType qt, const uint8_t* block, const std::array<float, N>& want) {
    std::array<float, 256> got{};
    if (!nc_dq::dequant_row_f32(qt, block, got.data(), 256)) return false;
    for (size_t i = 0; i < N; ++i) if (got[i] != want[i]) return false;
    return true;
}

template <size_t B, size_t N>
bool expect_mutation(NcQuantType qt, std::array<uint8_t, B> block, size_t off, uint8_t value,
                     const std::array<float, N>& want) {
    block[off] = value;
    return expect_prefix(qt, block.data(), want);
}

bool test_known_answers() {
    const uint16_t one = 0x3c00u;
    bool ok = true;
    {
        std::array<uint8_t, 66> b{}; std::memcpy(b.data(), &one, 2);
        b[2]=1; b[3]=2; b[4]=3; b[5]=4;
        const uint32_t aux=(5u<<28)|1u|(2u<<7)|(4u<<14)|(8u<<21); std::memcpy(b.data()+6,&aux,4);
        ok &= expect_prefix(NcQuantType::IQ2_XXS,b.data(),std::array<float,8>{-59.125f,11,11,11,11,11,11,-11});
        ok &= expect_mutation(NcQuantType::IQ2_XXS,b,9,0x20,std::array<float,8>{-26.875f,5,5,5,5,5,5,-5});
        auto sign=b; uint32_t a=(aux&~127u)|3u; std::memcpy(sign.data()+6,&a,4);
        ok &= expect_prefix(NcQuantType::IQ2_XXS,sign.data(),std::array<float,8>{-59.125f,-11,11,11,11,11,11,11});
    }
    {
        std::array<uint8_t,74> b{}; std::memcpy(b.data(),&one,2); uint16_t qw=300u|(37u<<9); std::memcpy(b.data()+2,&qw,2); b[66]=3;
        ok &= expect_prefix(NcQuantType::IQ2_XS,b.data(),std::array<float,8>{-7,21.875f,-21.875f,7,7,-21.875f,7,-21.875f});
        ok &= expect_mutation(NcQuantType::IQ2_XS,b,66,6,std::array<float,8>{-13,40.625f,-40.625f,13,13,-40.625f,13,-40.625f});
        qw=300u|(12u<<9); std::memcpy(b.data()+2,&qw,2);
        ok &= expect_prefix(NcQuantType::IQ2_XS,b.data(),std::array<float,8>{7,21.875f,-21.875f,-7,7,21.875f,7,21.875f});
    }
    {
        std::array<uint8_t,50> b{}; std::memcpy(b.data(),&one,2); b[2]=0x5a; uint16_t h=0xb005; std::memcpy(b.data()+34,&h,2);
        ok &= expect_prefix(NcQuantType::IQ1_S,b.data(),std::array<float,8>{-.875f,-.875f,6.125f,-7.875f,-7.875f,6.125f,6.125f,-.875f});
        h^=0x8000; std::memcpy(b.data()+34,&h,2);
        ok &= expect_prefix(NcQuantType::IQ1_S,b.data(),std::array<float,8>{.875f,.875f,7.875f,-6.125f,-6.125f,7.875f,7.875f,.875f});
        h=0x9005; std::memcpy(b.data()+34,&h,2);
        ok &= expect_prefix(NcQuantType::IQ1_S,b.data(),std::array<float,8>{-.375f,-.375f,2.625f,-3.375f,-3.375f,2.625f,2.625f,-.375f});
    }
    {
        std::array<uint8_t,82> b{}; std::memcpy(b.data(),&one,2); b[2]=0xa5; b[34]=0xa5; b[66]=2; b[74]=4;
        ok &= expect_prefix(NcQuantType::IQ2_S,b.data(),std::array<float,8>{-9,48.375f,-28.125f,9,28.125f,-9,28.125f,-28.125f});
        ok &= expect_mutation(NcQuantType::IQ2_S,b,34,0x25,std::array<float,8>{-9,48.375f,-28.125f,9,28.125f,-9,28.125f,28.125f});
        ok &= expect_mutation(NcQuantType::IQ2_S,b,74,1,std::array<float,8>{-3,16.125f,-9.375f,3,9.375f,-3,9.375f,-9.375f});
    }
    {
        std::array<uint8_t,136> b{}; std::memcpy(b.data(),&one,2); const uint16_t sh=2; std::memcpy(b.data()+2,&sh,2); b[4]=3;
        for(int i=0;i<16;++i)b[8+i]=static_cast<uint8_t>((15-i)<<4|i);
        const std::array<float,32> want={-381,-312,-249,-195,-147,-105,-66,-30,3,39,75,114,159,207,267,339,
                                         339,267,207,159,114,75,39,3,-30,-66,-105,-147,-195,-249,-312,-381};
        ok &= expect_prefix(NcQuantType::IQ4_XS,b.data(),want);
        ok &= expect_mutation(NcQuantType::IQ4_XS,b,2,1,std::array<float,8>{1651,1352,1079,845,637,455,286,130});
        std::array<float,256> x{}; x[0]=1; x[17]=2; x[31]=-3;
        ok &= ncx::iq_dot_sb_host(ncx::DC_IQ4_XS,b.data(),x.data()) == 1296.0f;
    }
    std::printf("[%s] independent asymmetric IQ known-answer decodes and mutations\n",ok?"PASS":"FAIL");
    return ok;
}

bool test_finite_guard() {
    const double nan=std::numeric_limits<double>::quiet_NaN(), inf=std::numeric_limits<double>::infinity();
    const bool ok=nc_test::finite_cosine(1,1,1,1,.9) && !nc_test::finite_cosine(nan,1,1,1,.9) &&
                  !nc_test::finite_cosine(1,inf,1,1,.9) && !nc_test::finite_cosine(1,1,0,1,.9);
    std::printf("[%s] parity metric rejects NaN, Inf, and zero norm\n",ok?"PASS":"FAIL"); return ok;
}

bool test_cpu_q8_dot() {
    std::mt19937 rng(0x49513135u); std::uniform_int_distribution<int> bd(0,255); std::uniform_real_distribution<float> xd(-1,1); bool ok=true;
    for(const auto& c:kCases){ std::vector<uint8_t> row(c.bytes*2); for(auto&v:row)v=static_cast<uint8_t>(bd(rng)); const uint16_t one=0x3c00u;
        for(int sb=0;sb<2;++sb)std::memcpy(row.data()+sb*c.bytes,&one,2); std::array<float,512>x{},w{}; for(float&v:x)v=xd(rng);
        std::array<NcCpuActQ8_1,16>q8{}; nc_quant_f32_to_q8_1_cpu(x.data(),q8.data(),512); ok&=nc_dq::dequant_row_f32(c.qt,row.data(),w.data(),512);
        double ref=0; for(int b=0;b<16;++b)for(int j=0;j<32;++j)ref+=static_cast<double>(w[b*32+j])*q8[b].d*q8[b].qs[j];
        const float got=nc_kquant_dot_q8_1_cpu(c.qt,row.data(),q8.data(),512); ok&=std::isfinite(got)&&std::fabs(got-ref)<=3e-5*std::max(1.,std::fabs(ref)); }
    std::printf("[%s] five IQ CPU Q8_1 dot parity\n",ok?"PASS":"FAIL"); return ok;
}
} // namespace

int main(){ const bool ok=test_metadata()&&test_known_answers()&&test_finite_guard()&&test_cpu_q8_dot(); return ok?0:1; }
