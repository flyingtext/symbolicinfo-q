#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <algorithm>
#include <cstddef>
namespace carrier::optimization {
using GatherStorageStrategy=Strategy<Semantic::individual,Engine::contraction,unsigned,std::size_t>;
class ExactGatherStorage final:public GatherStorageStrategy {public:std::size_t execute(unsigned axes) const override{return std::size_t(1)<<axes;}};
class GeneralGatherStorage final:public GatherStorageStrategy {public:std::size_t execute(unsigned axes) const override{return std::max(std::size_t(128),std::size_t(1)<<axes);}};
inline const GatherStorageStrategy& gather_storage(const Policy& policy){static const ExactGatherStorage exact;static const GeneralGatherStorage general;return policy.enabled("0124")?static_cast<const GatherStorageStrategy&>(exact):general;}
}
