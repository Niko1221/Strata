#pragma once
// Development-only, single-producer, bounded host recorder.
// Route selections are NOT cache accesses. No device sync or file I/O in append().
#include <cstdint>
#include <cstddef>
#include <vector>
#include <ostream>
#include <stdexcept>
namespace research {
struct RouteEvent {
    uint32_t forward, row, layer, rank, expert;
};
class RouteRecorder {
    std::vector<RouteEvent> data_;
    size_t cap_;
    uint32_t layers_, experts_, topk_;
    uint64_t dropped_ = 0;
    bool invalid_ = false;
    static void u32(std::ostream& out, uint32_t x) {
        for (int i=0;i<4;++i) out.put(static_cast<char>(x>>(8*i)));
    }
    static void u64(std::ostream& out, uint64_t x) {
        for (int i=0;i<8;++i) out.put(static_cast<char>(x>>(8*i)));
    }
public:
    RouteRecorder(size_t cap,uint32_t layers,uint32_t experts,uint32_t topk)
      : cap_(cap),layers_(layers),experts_(experts),topk_(topk) {
        if (!cap || cap>2000000 || !layers || layers>256 || !experts || experts>1024 || !topk || topk>experts)
            throw std::invalid_argument("trace bounds");
        data_.reserve(cap);
    }
    // Caller provides host-visible ids, after successful device synchronization.
    // Rows are forward-local. No request identity or token position is inferred.
    bool append(uint32_t forward,uint32_t layer,uint32_t rows,const int* ids,size_t count) {
        if (!ids || layer>=layers_ || !rows || rows>65536 || count!=size_t(rows)*topk_) {
            invalid_=true;return false;
        }
        for(size_t i=0;i<count;++i)
            if(ids[i]<0 || uint32_t(ids[i])>=experts_) {invalid_=true;return false;}
        if(count>cap_-data_.size()) {dropped_+=count;return false;}
        for(uint32_t r=0;r<rows;++r)
            for(uint32_t k=0;k<topk_;++k)
                data_.push_back({forward,r,layer,k,uint32_t(ids[size_t(r)*topk_+k])});
        return true;
    }
    size_t size() const {return data_.size();}
    bool complete() const {return !invalid_ && dropped_==0;}
    // Finalize outside inference; explicit little-endian portable wire encoding.
    bool write(std::ostream& out) const {
        out.write("SRTE",4);u32(out,1);u32(out,layers_);u32(out,experts_);u32(out,topk_);
        u64(out,data_.size());u64(out,dropped_);u32(out,invalid_?1:0);
        for(const auto& e:data_) {
            u32(out,e.forward);u32(out,e.row);u32(out,e.layer);u32(out,e.rank);u32(out,e.expert);
        }
        return bool(out);
    }
};
}
