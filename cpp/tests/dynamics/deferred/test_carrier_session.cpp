#include "../../test_support.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include <barrier>
#include <future>

void test_carrier_session() {
    using namespace carrier;
    Carrier source;
    auto session = source.session();
    Integer huge = (Integer(1) << 300)+1;
    session.set(-huge, Number(huge)).set(0, 1).evolve(16).write_register(huge);
    session.modulate_phase(Predicate::subcube(1, 0));
    CHECK(session.snapshot().dynamics().cycles() == 0);
    auto first = session.compile();
    CHECK(first.dynamics().cycles() == 16);
    CHECK(first.dynamics().tag() == Number(huge));
    CHECK(abs(first.at(0).complex().real) < Real("1e-90"));
    CHECK(abs(first.at(0).complex().imag-1) < Real("1e-90"));
    CHECK(first.at(-huge) == Number(huge));
    CHECK(source.representation().size() == 0);
    CHECK(!first.representation().operations().empty());
    session.evolve(16).modulate_phase(Predicate::subcube(1, 0));
    auto second = session.commit();
    CHECK(abs(second.at(0).complex().imag+1) < Real("1e-90"));
    CHECK(abs(first.at(0).complex().imag-1) < Real("1e-90"));
    CHECK(session.compile().dynamics().cycles() == 32);
    // Source and storage register never alias each other.
    CHECK(second.dynamics().tag() == Number(huge));
    auto fork = session.fork(); fork.clear().tag(0).set(9, 4);
    CHECK(fork.compile().at(9) == Number(4));
    CHECK(session.snapshot().representation().size() == 2);
    session.evolve(3).erase(12345);
    auto pending = session.pending().size();
    throws<std::out_of_range>([&] { (void)session.compile(); });
    CHECK(session.pending().size() == pending);
    CHECK(session.snapshot().dynamics().cycles() == 32);
    session.rollback();

    auto batches = Carrier().session();
    batches.set(0, 0).compile();
    std::barrier barrier(2);
    std::vector<std::future<void>> jobs;
    for (Integer value : {Integer(1), Integer(2)}) jobs.push_back(std::async(std::launch::async, [&, value] {
        auto batch = batches.batch();
        batch.modulate(Predicate::every(), Number(value));
        barrier.arrive_and_wait();
        batch.modulate(Predicate::every(), 10, Arithmetic::multiply).evolve(1);
        batch.publish();
        throws<std::logic_error>([&] { batch.step(); });
    }));
    for (auto& job : jobs) job.get();
    auto combined = batches.compile();
    CHECK(combined.at(0) == Number(120) || combined.at(0) == Number(210));
    CHECK(combined.dynamics().cycles() == 2);
    { auto discarded = batches.batch(); discarded.evolve(100); }
    CHECK(batches.pending().empty());
    batches.evolve(4);
    auto own = batches.batch(); own.evolve(3);
    CHECK(own.commit().dynamics().cycles() == 5);
    CHECK(batches.pending().size() == 1);
    CHECK(batches.commit().dynamics().cycles() == 9);
    own.evolve(7).erase(9876);
    throws<std::out_of_range>([&] { (void)own.compile(); });
    CHECK(own.pending().size() == 2); CHECK(batches.snapshot().dynamics().cycles() == 9);
    own.rollback();

    auto shared = Carrier().session();
    jobs.clear();
    for (std::size_t t = 0; t < 4; ++t) jobs.push_back(std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < 30; ++i) { shared.step(); (void)shared.compile(); }
    }));
    for (auto& job : jobs) job.get();
    CHECK(shared.compile().dynamics().cycles() == 120);
    auto closing = source.session();
    closing.set(0, 1).close().step();
    throws<std::logic_error>([&] { (void)closing.compile(); });
    CHECK(!closing.snapshot().deleted());
    closing.rollback().close();
    auto dead = closing.compile(); CHECK(dead.deleted()); CHECK(closing.compile().deleted());
    throws<std::logic_error>([&] { (void)dead.session(); });
    throws<std::logic_error>([&] { (void)dead.at(0); });
}
