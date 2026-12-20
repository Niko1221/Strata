#include "request.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace glimmer {
bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options) {
    using json=nlohmann::json;
    if(line.size()>size_t(capacity)*16+256) return false;
    auto j=json::parse(line,nullptr,false);
    if(!j.is_object() || (!options && j.size()!=2) || !j.contains("ids") || !j.contains("max_tokens"))
        return false;
    if(options){
        *options=Options{};
        auto& o=*options;
        for(auto& [key,v]:j.items()){
            if(key=="ids" || key=="max_tokens")continue;
            if(key=="stream" && v.is_boolean())o.stream=v;
            else if(key=="feedback" && v.is_boolean())o.feedback=v;
            else if(key=="reuse" && v.is_boolean())o.reuse=v;
            else if(key=="image_rows" && v.is_number_unsigned() && v.get<uint64_t>()<=8192)o.image_rows=v;
            else if(key=="temperature" && v.is_number() && v>=0 && v<=2)o.temperature=v;
            else if(key=="top_p" && v.is_number() && v>0 && v<=1)o.top_p=v;
            else if(key=="min_p" && v.is_number() && v>=0 && v<=1)o.min_p=v;
            else if(key=="top_k" && v.is_number_unsigned() && v.get<uint64_t>()<=uint64_t(vocab))o.top_k=v;
            else if(key=="seed" && v.is_number_integer())o.rng.seed(v.get<uint64_t>());
            else return false;
        }
        if(o.feedback && !o.stream)return false;
        if(o.temperature>0 && !j.contains("seed"))o.rng.seed(std::random_device{}());
    }
    auto& input=j.at("ids");
    auto& limit=j.at("max_tokens");
    if(!input.is_array() || input.empty() || !limit.is_number_unsigned() ||
       limit.get<uint64_t>()<1 || limit.get<uint64_t>()>16384) return false;
    tokens=limit.get<int>();
    if(input.size()+tokens+16>size_t(capacity)) return false;
    ids.clear();
    for(auto& id:input){
        if(!id.is_number_unsigned() || id.get<uint64_t>()>=uint64_t(vocab)) return false;
        ids.push_back(id.get<int>());
    }
    if(options && options->image_rows){
        // Negative IDs never arrive from the wire. They index normalized BF16
        // rows for prefill only, and cannot match a text-only cache entry.
        int rows=0;
        for(auto& id:ids)if(id==200092)id=-(++rows);
        if(rows!=options->image_rows)return false;
    }
    return true;
}

// Input scores have already been rounded and soft-capped by the target.
int Options::sample(const std::vector<float>& logits){
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(),ids.end(),0);
    auto better=[&](int a,int b){
        return logits[a]==logits[b]?a<b:logits[a]>logits[b];
    };
    if(top_k && size_t(top_k)<ids.size()){
        std::nth_element(ids.begin(),ids.begin()+top_k,ids.end(),better);
        ids.resize(top_k);
    }
    double peak=logits[*std::min_element(ids.begin(),ids.end(),better)];
    if(min_p>0){
        double cutoff=peak+temperature*std::log(min_p);
        ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int i){return logits[i]<cutoff;}),ids.end());
    }
    if(top_p<1)std::sort(ids.begin(),ids.end(),better);
    std::vector<double> cdf;
    cdf.reserve(ids.size());
    double total=0;
    for(int i:ids){
        total+=std::exp((logits[i]-peak)/temperature);
        cdf.push_back(total);
    }
    auto end=std::lower_bound(cdf.begin(),cdf.end(),total*top_p);
    double draw=std::uniform_real_distribution<double>(0,*end)(rng);
    return ids[std::upper_bound(cdf.begin(),end,draw)-cdf.begin()];
}
}
