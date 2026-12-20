#pragma once
#include <string>
#include <vector>

namespace glimmer {
struct Control {
    std::vector<float> directions;
    int first=1, last=51;
    float scale=1;
    void load(const std::string& path,const std::string& strength,const std::string& range);
};
}
