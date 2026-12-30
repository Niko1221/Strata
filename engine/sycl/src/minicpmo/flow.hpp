#pragma once

#include <sycl/sycl.hpp>
#include <memory>
#include <string>
#include <vector>

namespace strata::minicpmo {

// The guidance lanes have independent convolution and attention histories
// at each solver step. They stay in the speech worker across audio units.
class Flow {
    struct Network;
    std::unique_ptr<Network> net;

public:
    Flow(sycl::queue& queue, const std::string& speech_file);
    ~Flow();
    void prime(int codes);
    std::vector<float> generate(int codes, bool first, bool final);
};

class Vocoder {
    struct Network;
    std::unique_ptr<Network> net;

public:
    Vocoder(sycl::queue& queue, const std::string& speech_file);
    ~Vocoder();
    std::vector<float> generate(const std::vector<float>& mel, bool first, bool final);
};

} // namespace strata::minicpmo
