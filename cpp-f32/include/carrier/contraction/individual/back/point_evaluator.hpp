#pragma once
#include "carrier/representation/deferred/front/operations.hpp"

namespace carrier {
// A query for one key is evaluated without materializing the whole map.
class PointEvaluator {
public:
    struct Resolution { Integer key; Number scale = 1, offset = 0; };
    static Resolution resolve(const std::vector<Operation>& operations, Integer key, optimization::Policy policy = {});
    static std::pair<Integer, Number> forward(const std::vector<Operation>& operations,
                                              Integer key, Number value, optimization::Policy policy = {});
};
} // namespace carrier
