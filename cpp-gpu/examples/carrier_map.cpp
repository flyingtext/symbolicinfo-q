#include "carrier/dynamics/deferred/front/carrier_map_session.hpp"
#include <iostream>

int main() {
    using namespace carrier;
    CarrierMap map(Layout{8, 512, 2, 0});
    map.update({{0, Integer(Integer(1) << 300)}, {1, Number::decimal("0.12345678901234567890123456789")}});
    auto session = map.session();
    session.flip(0).modulate(Predicate::every(), 2, Arithmetic::multiply);
    auto first = session.compile();
    session.flip(0);
    auto second = session.commit();
    std::cout << "source[1] = " << map.at(1).str() << '\n';
    std::cout << "first[0] = " << first.at(0).str() << '\n';
    std::cout << "second[1] = " << second.at(1).str() << '\n';
    std::cout << "deferred operations = " << second.operations().size() << '\n';
}
