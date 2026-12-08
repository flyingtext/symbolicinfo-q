#pragma once
#include "carrier/representation/deferred/middle/carrier_slice.hpp"
namespace carrier {
struct SliceEvaluationBudget {
    std::size_t work = 1000000;
    std::size_t cells = 65536;
    std::size_t depth = 64;
};
// Bounded CPU reference evaluator for open operator IR, not a state-vector
// fallback selected by the production compiler. Exhaustion throws length_error.
class SliceReferenceEvaluator final {
public:
    static Number value(const CarrierSlice&, const Integer& input, const Integer& output,
        const Integer& parameters = 0, SliceEvaluationBudget = {});
};
}
