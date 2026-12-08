#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <vector>
namespace carrier::optimization {
struct SplitAddress {
    std::vector<std::size_t> low,high,masks;
    std::size_t at(std::size_t key) const {
        if(!low.empty()) return low[key&2047]|high[key>>11];
        std::size_t result=0;
        while(key) {result|=masks[std::countr_zero(key)];key&=key-1;}
        return result;
    }
};
struct SplitRequest {const std::vector<Integer>& domain;const std::vector<Integer>& target;};
using SplitStrategy=Strategy<Semantic::deferred,Engine::contraction,SplitRequest,SplitAddress>;
inline std::vector<std::size_t> projection_masks(SplitRequest r) {
    if(r.domain.size()>24 || r.target.size()>=std::numeric_limits<std::size_t>::digits)
        throw std::invalid_argument("split projection local address bound exceeded");
    std::vector<std::size_t> masks(r.domain.size());
    for(std::size_t bit=0;bit<r.domain.size();++bit) {
        auto it=std::lower_bound(r.target.begin(),r.target.end(),r.domain[bit]);
        if(it!=r.target.end() && *it==r.domain[bit]) masks[bit]=std::size_t(1)<<(it-r.target.begin());
    }
    return masks;
}
class DirectProjection final : public SplitStrategy {
public: SplitAddress execute(SplitRequest r) const override {return {{},{},projection_masks(r)};}
};
class SplitProjection final : public SplitStrategy {
public: SplitAddress execute(SplitRequest r) const override {
    const auto masks=projection_masks(r);
    auto table=[&](std::size_t begin,std::size_t length) {
        std::vector<std::size_t> values(std::size_t(1)<<length);
        for(std::size_t key=1;key<values.size();++key)
            values[key]=values[key&(key-1)]|masks[begin+std::countr_zero(key)];
        return values;
    };
    const auto cut=std::min<std::size_t>(11,r.domain.size());
    return {table(0,cut),table(cut,r.domain.size()-cut),{}};
}
};
inline const SplitStrategy& split_projection(const Policy& policy) {
    static const SplitProjection split;static const DirectProjection direct;
    return policy.enabled("0171")?static_cast<const SplitStrategy&>(split):direct;
}
}
