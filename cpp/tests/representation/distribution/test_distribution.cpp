#include "../../test_support.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"

void test_distribution() {
    using namespace carrier;
    auto session = Carrier().session();
    session.update({{0, 1}, {3, 1}}).step(8).observe(Predicate::parity(1));
    session.flip(0).modulate(Predicate::subcube(3, 2), 2, Arithmetic::multiply);
    session.step(8).observe(Predicate::parity(1));
    auto plan = session.compile();
    CHECK(plan.sampling().observations().size() == 2);
    const auto& before = plan.sampling().observations()[0];
    const auto& after = plan.sampling().observations()[1];
    CHECK(before.cycles == 8); CHECK(before.probability == Real("0.5"));
    CHECK(after.cycles == 16); CHECK(after.probability == Real("0.2"));
    auto distribution = plan.distribution();
    CHECK(distribution.total_mass() == 5);
    CHECK(distribution.marginal(1, 0) == Real("0.8"));
    CHECK(distribution.conditioned(Predicate::parity(1)).marginal(2, 0) == 1);
    CHECK(distribution.expectation([](const Integer& key) { return Number(key); }) == Number::decimal("1.8"));
    CHECK(plan.contract() == Number(3));
    CHECK(plan.distribution(WeightSemantics::nonnegative_weights).total_mass() == 3);
    CHECK(!plan.representation().operations().empty());
    session.clear().set(0, 9).clear_operations(); (void)session.compile();
    CHECK(distribution.marginal(1, 0) == Real("0.8"));
    throws<std::domain_error>([&] { (void)distribution.conditioned(Predicate::between(100, 200)); });
    throws<std::domain_error>([] { (void)Carrier().distribution(); });
    auto zero = Carrier().session(); zero.set(0, 0).observe(Predicate::every());
    throws<std::domain_error>([&] { (void)zero.compile(); });
    CHECK(zero.pending().size() == 2); CHECK(zero.snapshot().sampling().observations().empty());
    auto invalid = Carrier().session(); invalid.set(0, -1); auto negative = invalid.compile();
    throws<std::domain_error>([&] { (void)negative.distribution(WeightSemantics::nonnegative_weights); });
    CHECK(negative.distribution().total_mass() == 1);
    auto base = Carrier().session(); base.base(Number(0)).set(0, 1);
    throws<std::domain_error>([&] { (void)base.compile().distribution(); });
    auto complex = Carrier().session(); complex.set(0, Number(Complex{Real(0), Real(2)})).set(1, 1);
    CHECK(complex.compile().distribution().marginal(1, 0) == Real("0.8"));
}
