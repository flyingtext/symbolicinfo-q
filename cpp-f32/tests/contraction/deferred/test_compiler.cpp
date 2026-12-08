#include "../../test_support.hpp"
#include "carrier/contraction/deferred/middle/operation_compiler.hpp"
#include "carrier/contraction/individual/back/point_evaluator.hpp"
#include "carrier/dynamics/deferred/front/carrier_map_compilation.hpp"
#include <future>

void test_compiler() {
    using namespace carrier;
    std::vector<Operation> raw{detail::flip(0, 2), detail::flip(1, 1)};
    auto block = OperationCompiler::compile(raw);
    CHECK(block.size() == 1);
    // This affine block has order three, not two: identical blocks cannot be
    // cancelled by the self-inverse primitive optimization.
    auto twice = OperationCompiler::compile({block.front(), block.front()});
    CHECK(!twice.empty());
    auto thrice = OperationCompiler::compile({block.front(), block.front(), block.front()});
    CHECK(thrice.empty());
    for (Integer key = -8; key < 16; ++key) {
        auto once = PointEvaluator::forward(raw, key, Number(7));
        auto expected = PointEvaluator::forward(raw, once.first, once.second);
        CHECK(PointEvaluator::forward(twice, key, Number(7)) == expected);
    }
    std::vector<Operation> separated{
        detail::flip(0, 0), detail::modulation(Predicate::every(), 2, Arithmetic::multiply),
        detail::flip(0, 0), detail::modulation(Predicate::every(), Number::decimal("0.5"), Arithmetic::multiply)};
    auto compiled = OperationCompiler::compile(separated);
    CHECK(compiled.empty());
    CHECK(OperationCompiler::compile(compiled) == compiled);
    auto scaled_identity = OperationCompiler::compile({detail::flip(0, 0),
        detail::modulation(Predicate::every(), 2, Arithmetic::multiply), detail::flip(0, 0)});
    CHECK(scaled_identity.size() == 1);
    CHECK(PointEvaluator::forward(scaled_identity, Integer(5), Number(3)) ==
          std::make_pair(Integer(5), Number(6)));

    // Every checkpoint must represent the entire original computation.
    auto checkpoint = OperationCompiler::start(separated);
    CHECK(checkpoint.advance(0).expression() == separated);
    throws<std::invalid_argument>([&] { checkpoint.advance(-1); });
    auto original = checkpoint;
    while (!checkpoint.complete()) {
        auto before = checkpoint.work();
        checkpoint = checkpoint.advance(1);
        CHECK(checkpoint.work() == before + 1);
        CHECK(checkpoint.work() < 200);
        for (Integer key = -4; key < 8; ++key)
            CHECK(PointEvaluator::forward(checkpoint.expression(), key, Number(3)) ==
                  PointEvaluator::forward(separated, key, Number(3)));
    }
    CHECK(original.work() == 0);
    CHECK(checkpoint.expression() == compiled);
    CHECK(checkpoint.advance(100).work() == checkpoint.work());
    // A same-length rewrite (Flip -> Affine) needs another pass to certify stability.
    auto single = OperationCompiler::start({detail::flip(0, 0)}).advance(100);
    CHECK(single.complete());
    CHECK(single.passes() == 2);
    for (unsigned seed = 0; seed < 20; ++seed) {
        std::vector<Operation> mixed;
        for (unsigned i = 0; i < 12; ++i) {
            const auto bit = (seed + i) % 3;
            if ((seed + i) % 3 == 0) mixed.push_back(detail::flip(bit, 0));
            else mixed.push_back(detail::modulation(Predicate::every(),
                (i % 2) ? Number(2) : Number(-2), Arithmetic::add));
        }
        auto sliced = OperationCompiler::start(mixed);
        while (!sliced.complete()) {
            sliced = sliced.advance(3);
            CHECK(sliced.work() < 1000);
            for (Integer key = 0; key < 8; ++key)
                CHECK(PointEvaluator::forward(sliced.expression(), key, Number(5)) ==
                      PointEvaluator::forward(mixed, key, Number(5)));
        }
        CHECK(sliced.expression() == OperationCompiler::compile(mixed));
        CHECK(OperationCompiler::compile(sliced.expression()) == sliced.expression());
    }

    CarrierMap map(Layout::automatic());
    map.set(0, 7).set(1, 11).flip(0).modulate(Predicate::every(), 2, Arithmetic::multiply).flip(0);
    const auto job = map.compilation();
    const auto expected = map.items();
    map.set(0, 99); // The compilation owns its original snapshot.
    auto run = [&] {
        auto cursor = job;
        while (!cursor.complete()) {
            cursor = cursor.advance(2);
            CHECK(cursor.snapshot().items() == expected);
        }
        return cursor.snapshot().operations();
    };
    auto worker = std::async(std::launch::async, run);
    CHECK(run() == worker.get());
    CHECK(job.work() == 0);
}
