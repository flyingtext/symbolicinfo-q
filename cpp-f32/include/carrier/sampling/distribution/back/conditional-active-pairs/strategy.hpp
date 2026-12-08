#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/exact_complex.hpp"
#include <algorithm>
#include <array>
#include <vector>
namespace carrier::optimization {
struct InterferencePair {std::size_t left,right;std::array<Rational,2> bounds;};
struct PairRequest {const std::vector<std::array<Rational,2>>& diagonal;std::size_t* candidates=nullptr;};
struct PairPlan {std::vector<InterferencePair> pairs;std::array<Rational,2> remaining{};};
using PairStrategy=Strategy<Semantic::distribution,Engine::sampling,PairRequest,PairPlan>;
template<bool Active> class InterferencePairs final : public PairStrategy {
public: PairPlan execute(PairRequest r) const override {
    if(r.candidates)*r.candidates=0;
    std::vector<std::size_t> indices;
    for(std::size_t i=0;i<r.diagonal.size();++i)
        if(!Active || r.diagonal[i][0]!=0 || r.diagonal[i][1]!=0)indices.push_back(i);
    PairPlan result;
    for(std::size_t a=0;a<indices.size();++a)for(std::size_t b=a+1;b<indices.size();++b) {
        if(r.candidates)++*r.candidates;
        const auto i=indices[a],j=indices[b];InterferencePair pair{i,j,{}};
        for(std::size_t high=0;high<2;++high) {
            pair.bounds[high]=2*sqrt_upper(r.diagonal[i][high]*r.diagonal[j][high]);
            result.remaining[high]+=pair.bounds[high];
        }
        if(pair.bounds[0]!=0 || pair.bounds[1]!=0)result.pairs.push_back(std::move(pair));
    }
    std::stable_sort(result.pairs.begin(),result.pairs.end(),[](const auto& a,const auto& b){return a.bounds[0]+a.bounds[1]>b.bounds[0]+b.bounds[1];});
    return result;
}
};
inline const PairStrategy& interference_pairs(const Policy& policy) {
    static const InterferencePairs<true> active;static const InterferencePairs<false> all;
    return policy.enabled("0039")?static_cast<const PairStrategy&>(active):all;
}
}
