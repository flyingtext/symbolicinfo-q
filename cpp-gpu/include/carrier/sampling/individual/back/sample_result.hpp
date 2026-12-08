#pragma once
#include "carrier/common/numeric/number.hpp"
#include <map>

namespace carrier {
struct SampleResult {
    std::map<Integer, Integer> counts;
    Integer shots = 0;
    Integer probability_queries = 0; // Paired interval queries performed by this call (cache misses).
};
} // namespace carrier
