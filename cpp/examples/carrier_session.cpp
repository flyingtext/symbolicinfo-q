#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <iostream>

int main() {
    using namespace carrier;
    Carrier carrier;
    auto session = carrier.session();
    auto batch = session.batch();
    batch.update({{0, 1}, {3, 1}}).evolve(16).modulate_phase();
    batch.observe(Predicate::parity(1)).publish();
    auto first = session.compile();
    session.evolve(16).flip(0).modulate(Predicate::subcube(3, 2), 2, Arithmetic::multiply);
    auto next = session.commit();
    std::cout << "source cycles: " << carrier.dynamics().cycles() << '\n';
    std::cout << "first cycles: " << first.dynamics().cycles() << '\n';
    std::cout << "next cycles: " << next.dynamics().cycles() << '\n';
    std::cout << "observed P(bit0=1): " << first.sampling().observations().front().probability << '\n';
    auto distribution = next.distribution();
    std::cout << "next P(bit0=0): " << distribution.marginal(1, 0) << '\n';
}
