#include "../../test_support.hpp"
#include "carrier/dynamics/deferred/front/carrier_map_session.hpp"
#include <barrier>
#include <future>
#include <limits>

void test_session() {
    using namespace carrier;
    CarrierMap source(Layout{8, 64, 1, 0});
    source.update({{0, 2}, {1, 3}});
    auto s = source.session();
    s.flip(0).modulate(Predicate::every(), 2, Arithmetic::multiply);
    CHECK(s.pending().size() == 2);
    CHECK(source.at(0) == Number(2));
    auto first = s.compile();
    CHECK(first.at(0) == Number(6)); CHECK(s.pending().empty());
    s.flip(0); auto second = s.commit();
    CHECK(second.at(0) == Number(4)); CHECK(first.at(0) == Number(6));
    s.flip(1).rollback(); CHECK(s.compile().at(0) == Number(4));
    source.clear(); first.clear();
    CHECK(s.compile().at(0) == Number(4));
    s.flip(1);
    auto pending = s.pending();
    throws<std::domain_error>([&] { s.modulate(Predicate::every(), 0, Arithmetic::divide); });
    CHECK(s.pending() == pending);

    auto failed = CarrierMap(Layout{}, Number(1)).session();
    auto large = Number::decimal("1e" + std::to_string(std::numeric_limits<Real>::max_exponent10 / 2 + 10));
    failed.modulate(Predicate::every(), large, Arithmetic::multiply);
    failed.modulate(Predicate::every(), large, Arithmetic::multiply);
    throws<std::domain_error>([&] { (void)failed.compile(); });
    CHECK(failed.pending().size() == 2);
    failed.rollback();
    CHECK(failed.compile().at(0) == Number(1));

    CarrierMap counter(Layout{8, 64, 1, 0}, Number(0));
    auto shared = counter.session();
    std::barrier start(5);
    std::vector<std::future<void>> futures;
    for (std::size_t worker = 0; worker < 4; ++worker) futures.push_back(std::async(std::launch::async, [&] {
        start.arrive_and_wait();
        for (std::size_t i = 0; i < 100; ++i) shared.modulate(Predicate::every(), 1);
    }));
    futures.push_back(std::async(std::launch::async, [&] {
        start.arrive_and_wait();
        for (std::size_t i = 0; i < 100; ++i) (void)shared.compile();
    }));
    for (auto& f : futures) f.get();
    CHECK(shared.compile().at(0) == Number(400));
    CHECK(counter.at(0) == Number(0));

    auto original = counter.compile();
    futures.clear();
    for (std::size_t worker = 0; worker < 4; ++worker) futures.push_back(std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < 100; ++i) {
            counter.modulate(Predicate::every(), 1);
            auto snapshot = counter.compile();
            CHECK(snapshot.at(0) == snapshot.at(1));
        }
    }));
    for (auto& f : futures) f.get();
    CHECK(counter.at(0) == Number(400)); CHECK(original.at(0) == Number(0));
    CarrierMap a, b; a.set(0, 1); b.set(1, 2);
    auto f = std::async(std::launch::async, [&] { for (std::size_t i = 0; i < 100; ++i) a.update(b); });
    auto g = std::async(std::launch::async, [&] { for (std::size_t i = 0; i < 100; ++i) b.update(a); });
    f.get(); g.get(); CHECK(a.size() == 2); CHECK(b.size() == 2);
}
