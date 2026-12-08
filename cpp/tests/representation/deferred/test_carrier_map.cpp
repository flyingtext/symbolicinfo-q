#include "../../test_support.hpp"
#include "carrier/representation/deferred/middle/carrier_map.hpp"
#include <limits>

void test_carrier_map() {
    using namespace carrier;
    for (auto width : {std::size_t(0), std::size_t(8)}) {
        CarrierMap map(Layout{width, 512, 2, -2});
        Integer huge = (Integer(1) << 300) + 1;
        Number decimal = Number::decimal("0.123456789012345678901234567890123456789");
        Number complex(Complex{Real("1e-70"), Real("3.141592653589793238462643383279")});
        map.update({{-2, huge}, {-1, -7}, {0, 0}, {3, decimal}, {5, complex}});
        CHECK(map.size() == 5);
        CHECK(map.at(-2) == Number(huge));
        CHECK(map.at(-1) == Number(-7));
        CHECK(map.at(0) == Number(0));
        CHECK(map.at(3) == decimal);
        CHECK(map.at(5) == complex);
        CHECK(!map.contains(1));
        CHECK(map.scalar_count() == 3);
        auto copy = map;
        map.index();
        CHECK(map.indexed());
        CHECK(map.at(5) == complex);
        map.set(3, 9).erase(-1);
        CHECK(copy.at(3) == decimal);
        CHECK(copy.at(-1) == Number(-7));
        CHECK(map.at(3) == Number(9));
        CHECK(!map.contains(-1));
        map.compact(); CHECK(!map.indexed());
        auto before = map.items();
        throws<std::overflow_error>([&] { map.update({{2, 10}, {4, Integer(Integer(1) << 600)}}); });
        CHECK(map.items() == before);
        CHECK(!map.contains(-3));
        map.clear(); CHECK(map.size() == 0); CHECK(map.scalar_count() == 0);
    }
    CarrierMap large_keys(Layout{400, 512, 1, 0});
    Integer key = (Integer(1) << 300) + 4;
    large_keys.set(key, 9).flip(300);
    CHECK(large_keys.at(4) == Number(9));
    large_keys.flip(300);
    CHECK(large_keys.operations().empty());
    CHECK(large_keys.at(key) == Number(9));

    CarrierMap map(Layout{8, 64, 1, 0});
    for (Integer key = 0; key < 16; ++key) map.set(key, Number(Integer(key + 1)));
    auto payload = map.payload();
    map.flip(0).flip(1, 1).swap(0, 2).swap(0, 2).flip(1, 1).flip(0);
    CHECK(map.operations().empty());
    map.flip(3, 3).flip(3, 3);
    CHECK(map.operations().empty());
    map.swap(2, 3, 3).swap(2, 3, 3);
    CHECK(map.operations().empty());
    map.modulate(Predicate::parity(1), 3).flip(0).modulate(Predicate::parity(1), 2, Arithmetic::multiply);
    CHECK(map.at(0) == Number(5));
    CHECK(map.at(1) == Number(2));
    CHECK(map.payload() == payload);
    for (const auto& [key, value] : map.items()) CHECK(map.at(key) == value);
    map.set(1, 10);
    CHECK(map.at(1) == Number(10));
    auto before = map.items();
    auto explicit_map = map.materialize();
    CHECK(explicit_map.operations().empty());
    for (const auto& [key, value] : before) CHECK(explicit_map.at(key) == value);
    map.index().flush();
    CHECK(map.indexed()); CHECK(map.operations().empty());
    for (const auto& [key, value] : before) CHECK(map.at(key) == value);
    throws<std::invalid_argument>([&] { map.flip(0, 1); });
    throws<std::invalid_argument>([&] { map.swap(0, 1, 2); });
    throws<std::out_of_range>([&] { map.flip(-1); });
    throws<std::invalid_argument>([] { (void)Predicate::parity(-1); });
    throws<std::invalid_argument>([] { (void)Predicate::modulo(0); });
    CHECK(Predicate::modulo(3, 2).matches(-1));
    CHECK(Predicate::modulo(-3, -1).matches(2));
    CHECK(Predicate::subcube(3, 1).matches(5));
    CHECK(!Predicate::subcube(3, 4).matches(5));
    CHECK(Predicate::between(-2, 2).matches(-1));
    CHECK(!Predicate::between(-2, 2).matches(2));
    map.modulate(Predicate::every(), 0, Arithmetic::multiply);
    CHECK(map.at(0) == Number(0));
    auto zero_payload = map.payload();
    throws<std::domain_error>([&] { map.set(0, 1); });
    CHECK(map.payload() == zero_payload);

    CarrierMap base(Layout{8, 64, 1, 0}, Number(1));
    base.modulate(Predicate::between(2, 4), 9);
    CHECK(base.at(2) == Number(10)); CHECK(base.at(1) == Number(1));
    CHECK(base.size() == 0); CHECK(base.items().empty());
    CHECK(!base.contains(255)); CHECK(!base.get(255));
    throws<std::domain_error>([&] { base.flush(); });
    CHECK(base.at(2) == Number(10));
    base.clear_operations().modulate(Predicate::parity(0, true), 9);
    CHECK(base.operations().empty());
    base.modulate(Predicate::every(), 2).modulate(Predicate::parity(1), 3).modulate(Predicate::every(), -2);
    CHECK(base.operations().size() == 1);
    base.clear_operations().flip(0).modulate(Predicate::every(), 2, Arithmetic::multiply)
        .swap(1, 2).modulate(Predicate::every(), Number::decimal("0.5"), Arithmetic::multiply);
    CHECK(base.operations().size() == 1); // Removed scalar exposes another affine contraction.
    CHECK(base.at(0) == Number(1));

    CarrierMap narrow(Layout{2, 3, 1, 0});
    narrow.set(0, 3).set(1, -4);
    throws<std::overflow_error>([&] { narrow.set(2, 4); });
    throws<std::out_of_range>([&] { narrow.set(3, 0); });
    throws<std::invalid_argument>([&] { narrow.set(2, Number(Complex{Real(1), Real(2)})); });
    narrow.flip(8);
    CHECK(narrow.at(256) == Number(3));
    auto ops = narrow.operations();
    throws<std::out_of_range>([&] { narrow.flush(); });
    CHECK(narrow.operations() == ops);
    throws<std::invalid_argument>([] { CarrierMap invalid(Layout{1, 0, 1, 0}); });
    throws<std::length_error>([] { CarrierMap invalid(Layout{1, std::numeric_limits<std::size_t>::max(), 2, 0}); });
    CarrierMap dense(Layout{0, 8, 1, 0});
    CHECK(!dense.get(Integer(1) << 300));
    throws<std::out_of_range>([&] { dense.set(Integer(1) << 300, 1); });
}
