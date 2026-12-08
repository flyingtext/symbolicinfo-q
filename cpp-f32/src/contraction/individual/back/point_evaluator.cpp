#include "contraction/individual/back/owned-key-maps/strategy.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "carrier/contraction/individual/back/point_evaluator.hpp"

namespace carrier {
PointEvaluator::Resolution PointEvaluator::resolve(const std::vector<Operation>& operations, Integer key, optimization::Policy policy) {
    const optimization::NumberProduct product(policy);
    const optimization::OwnedKeyMap mapping(policy);
    Resolution result{std::move(key)};
    for (auto it = operations.rbegin(); it != operations.rend(); ++it) {
        if (const auto* v = std::get_if<ValueTransform>(&*it)) {
            if (v->where.matches(result.key,policy)) {
                result.offset = product(result.scale,v->offset) + result.offset;
                result.scale = product(result.scale,v->scale);
            }
        } else mapping.apply(*it, result.key, true);
    }
    return result;
}
std::pair<Integer, Number> PointEvaluator::forward(const std::vector<Operation>& operations, Integer key, Number value, optimization::Policy policy) {
    const optimization::NumberProduct product(policy);
    const optimization::OwnedKeyMap mapping(policy);
    for (const auto& op : operations) {
        if (const auto* v = std::get_if<ValueTransform>(&op)) {
            if (v->where.matches(key,policy)) value = product(v->scale,value) + v->offset;
        } else mapping.apply(op, key);
    }
    return {std::move(key), std::move(value)};
}
} // namespace carrier
