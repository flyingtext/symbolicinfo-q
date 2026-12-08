#include "contraction/deferred/back/gray-worker-workspace/strategy.hpp"
#include "carrier/contraction/deferred/back/float_conditioning_memo.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>
namespace carrier {
std::size_t FloatConditioningMemo::Table::index(const Integer& assignment) const {
    if(!complete) return 0;
    const optimization::NumericBitOperations key_bits(direct_bits);
    std::size_t key=0;
    for(std::size_t i=0;i<bits.size();++i)
        if(key_bits.test(assignment,bits[i])) key|=std::size_t(1)<<i;
    return key;
}
Integer FloatConditioningMemo::assignment(const Integer& ordinal) const {
    return optimization::ConditioningSchedule(optimizations_).assignment(ordinal,order_);
}
}
