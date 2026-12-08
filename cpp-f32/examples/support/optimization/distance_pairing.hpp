#pragma once
#include <cstddef>
#include <vector>
namespace optimization {
// Slots are already shuffled. The first eligible slot is the random proposal;
// a bounded tournament biases some proposals toward geographic proximity.
// No distance cutoff is imposed and eligibility is never relaxed.
template<class Eligible,class Distance,class Draw>
std::size_t distance_partner(const std::vector<std::size_t>& slots,std::size_t begin,
                             std::size_t end,std::size_t anchor,std::size_t near_percent,
                             Eligible eligible,Distance distance,Draw draw) {
    auto chosen=begin;
    while(chosen<end && !eligible(anchor,slots[chosen]))++chosen;
    if(chosen==end || near_percent==0 || (near_percent<100 && draw(100)>=near_percent))return chosen;
    auto best=distance(anchor,slots[chosen]);std::size_t candidates=1;
    for(auto j=chosen+1;j<end && candidates<4;++j) {
        if(!eligible(anchor,slots[j]))continue;
        ++candidates;const auto value=distance(anchor,slots[j]);
        if(value<best){best=value;chosen=j;}
    }
    return chosen;
}
}
