#include "../../test_support.hpp"
#include "carrier/contraction/individual/back/point_evaluator.hpp"
#include "carrier/contraction/deferred/middle/operation_compiler.hpp"

void test_evaluator() {
    using namespace carrier;
    std::vector<Operation> ops{
        detail::modulation(Predicate::parity(3), 7, Arithmetic::add),
        detail::flip(2, 3), detail::swap(0, 1, 4),
        detail::modulation(Predicate::subcube(3, 2), -2, Arithmetic::multiply),
        detail::flip(1, 1)};
    auto compact = OperationCompiler::compile(ops);
    for (Integer key = -16; key < 32; ++key) {
        auto visible = PointEvaluator::forward(ops, key, Number(Integer(key + 20)));
        auto resolved = PointEvaluator::resolve(compact, visible.first);
        CHECK(resolved.key == key);
        CHECK(resolved.scale * Number(Integer(key + 20)) + resolved.offset == visible.second);
    }
}
