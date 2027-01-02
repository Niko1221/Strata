#pragma once

#include <map>
#include <mutex>
#include <utility>

namespace strata::prefill {
// Results and their addresses remain stable for the lifetime of the cache. A device's factory runs once.
template<class T> class PerDeviceCache {
public:
    template<class F> const T& get(int device, F&& factory) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = values_.find(device);
        if (it != values_.end()) return it->second;
        return values_.emplace(device, std::forward<F>(factory)()).first->second;
    }
private:
    std::mutex mu_;
    std::map<int, T> values_;
};
} // namespace strata::prefill
