#pragma once
#include "strata/execution/numerical_contract.hpp"
#include <vector>
#include "strata/memory/kv_format.hpp"
#include <cstdint>
#include <string_view>
namespace strata::operations {
struct DenseRoles {
    enum : unsigned { state_out=1, shared_gate=2, shared_up=4, mixer_qkv=8, mixer_gate=16, qsa=32, all=63 };
    unsigned mask=all;
    constexpr bool includes(std::string_view name) const noexcept {
        const auto dot=name.find('.',4);
        if(name.substr(0,4)!="blk." || dot==name.npos || dot==4)return false;
        const auto role=name.substr(dot+1);
        const unsigned bit=role=="ssm_out.weight"?state_out:
            role=="ffn_gate_shexp.weight"?shared_gate:role=="ffn_up_shexp.weight"?shared_up:
            role=="attn_qkv.weight"?mixer_qkv:role=="attn_gate.weight"?mixer_gate:
            (role=="attn_q.weight" || role=="attn_k.weight" || role=="attn_v.weight" ||
             role=="attn_output.weight")?qsa:0u;
        return (mask&bit)!=0;
    }
};
struct LayerScales {float gate, down;};
enum class ExpertPrecision { Exact, W4A8, W4A4, W4A4Down8 };
enum class Projection { Original, Shared, All, Row8, Wide8, Prior8 };
enum class LayerRange { All, Interior, Middle, Sparse, Limited, Upper };
enum class PromptMath { Ozaki, Single };
enum class KvRounding { Storage, KeysOnly, ValuesOnly };
struct PreparedPrefill {
    memory::KvFormat kv=memory::KvFormat::Fp16;
    ExpertPrecision experts=ExpertPrecision::Exact;
    Projection projection=Projection::Original;
    LayerRange range=LayerRange::All;
    PromptMath prompt=PromptMath::Ozaki;
    KvRounding rounding=KvRounding::Storage;
    DenseRoles roles;
    bool calibrated=false;
    int64_t protect=0;
    int first=0, end=0;
    execution::BoundedDrift contract{};
    std::vector<LayerScales> scales;
    bool exact() const noexcept {return experts==ExpertPrecision::Exact;}
    bool down8() const noexcept {return experts==ExpertPrecision::W4A4Down8;}
    bool fp4() const noexcept {return experts==ExpertPrecision::W4A4 || down8();}
    Projection for_chunk(int64_t remaining) const noexcept {
        if (projection!=Projection::Prior8) return projection;
        return remaining>=protect ? Projection::Row8 : Projection::Original;
    }
    int layers() const noexcept {return static_cast<int>(scales.size());}
    bool valid() const noexcept {
        if(!memory::valid_format(kv) || !roles.mask || (roles.mask & ~DenseRoles::all) ||
           protect<0 || rounding!=KvRounding::Storage) return false;
        if(exact()) return projection==Projection::Original && range==LayerRange::All &&
            roles.mask==DenseRoles::all && !calibrated && prompt==PromptMath::Ozaki &&
            !first && !end && !protect && scales.empty() && !contract.max_kld && !contract.needle_recall;
        return contract.valid() && kv!=memory::KvFormat::Fp16 && layers()>0 && first>=0 &&
            end<=layers() && (fp4() ? first<end : experts==ExpertPrecision::W4A8 && !first && !end);
    }
    bool use_fp4(int layer,int64_t rows,int64_t remaining) const noexcept {
        return fp4() && rows>=64 && remaining>=protect && layer>=first && layer<end;
    }
};
}
