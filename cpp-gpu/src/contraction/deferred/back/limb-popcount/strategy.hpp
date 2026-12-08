#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <bit>
namespace carrier::optimization {
using PopulationStrategy=Strategy<Semantic::deferred,Engine::contraction,const Integer&,std::size_t>;
class LimbPopulation final : public PopulationStrategy {
public: std::size_t execute(const Integer& value) const override {
    if(value<0)throw std::invalid_argument("population count requires a nonnegative mask");
    std::size_t count=0;const auto& bits=value.backend();
    for(unsigned limb=0;limb<bits.size();++limb)count+=std::popcount(bits.limbs()[limb]);
    return count;
}};
class BitPopulation final : public PopulationStrategy {
public: std::size_t execute(const Integer& value) const override {
    if(value<0)throw std::invalid_argument("population count requires a nonnegative mask");
    Integer remaining=value;std::size_t count=0;while(remaining!=0){remaining&=remaining-1;++count;}return count;
}};
inline const PopulationStrategy& population(const Policy& policy) {
    static const LimbPopulation limb;static const BitPopulation bits;
    return policy.enabled("0136")?static_cast<const PopulationStrategy&>(limb):bits;
}
}
