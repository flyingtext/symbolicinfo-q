#include "../../test_support.hpp"
#include "carrier/dynamics/dynamics/front/dynamics_engine.hpp"
#include <boost/math/constants/constants.hpp>
#include <future>
#include "carrier/carrier.hpp"

void test_dynamics() {
    using namespace carrier;
    const Real tolerance("1e-65");
    auto near = [&](const Real& a, const Real& b) { CHECK(abs(a-b) < tolerance); };
    DynamicsEngine initial({}, Real("0.25"), Number(Integer((Integer(1) << 600)+1)));
    auto closed = initial.evolved(64);
    near(closed.phase_raw(), initial.phase_raw());
    near(closed.read(), initial.read());
    CHECK(closed.cycles() == 64); CHECK(initial.cycles() == 0);
    CHECK(closed.tag() == initial.tag());
    Integer huge = (Integer(1) << 1200)+7;
    auto huge_step = initial.evolved(huge);
    near(huge_step.phase_raw(), initial.evolved(7).phase_raw());
    near(huge_step.read(), initial.read());
    CHECK(huge_step.cycles() == huge);
    DynamicsParameters fractional; fractional.period = Real("64.5");
    DynamicsEngine decimal_period(fractional);
    near(decimal_period.evolved(huge).phase_raw(), decimal_period.evolved(Integer(huge % 129)).phase_raw());
    auto written = huge_step.written(Real("1.25"));
    near(written.read(), Real("1.25"));
    CHECK(written.register_added(3).tag() == initial.tag()+Number(3));
    auto iterated = initial.evolved(3, true);
    CHECK(abs(iterated.phase_raw()-initial.evolved(3).phase_raw()) < Real("1e-18"));
    CHECK(iterated.tag() == initial.tag());
    auto matrix = initial.design().matrix();
    near(matrix[0][0]*matrix[1][1]-matrix[0][1]*matrix[1][0], Real(1));
    near(matrix[0][0]+matrix[1][1], Real(2*cos(initial.design().theta())));
    auto inv = initial.invariants();
    CHECK(abs(inv.first) < Real("1e-18")); CHECK(abs(inv.second) < Real("1e-18"));
    auto state = initial.tagged(2).state();
    near((state[2]-state[3]).real(), Real(2));
    DynamicsParameters damping; damping.gamma = Real("0.9");
    DynamicsEngine damped(damping, Real("0.2"), 9);
    near(damped.evolved(4).phase_raw(), damped.evolved(4, true).phase_raw());
    DynamicsParameters asymmetric; asymmetric.gain = {Real(1), Real(0), Real(1), Real(0)};
    DynamicsEngine coupled(asymmetric, Real("0.2"));
    CHECK(coupled.evolved(3).tag() != Number(0));
    near(coupled.evolved(3).phase_raw(), coupled.evolved(3, true).phase_raw());
    auto cache = design_cache_info(); CHECK(cache.designs >= 3);
    for(bool reuse:{true,false,true}) {
        auto policy=optimization::Policy{}.with("0011",reuse);
        const auto before=design_cache_info();
        DynamicsEngine first({},0,0,policy),second({},0,0,policy);
        CHECK((&first.design()==&second.design())==reuse);
        CHECK((&first.design().family()==&second.design().family())==reuse);
        near(first.design().theta(),initial.design().theta());
        near(first.design().rho(),initial.design().rho());
        near(first.evolved(7).read(),second.evolved(7).read());
        if(!reuse) {
            CHECK(design_cache_info().designs==before.designs);
            CHECK(design_cache_info().families==before.families);
        }
    }
    {
        Carrier owner;
        auto baseline=owner.dynamics().evolved(7).tagged(9);
        for(bool reuse:{true,false,true}) {
            auto policy=optimization::Policy{}.with("0011",reuse);
            auto first=owner.with_optimizations(policy),second=owner.with_optimizations(policy);
            CHECK((&first.dynamics().design()==&second.dynamics().design())==reuse);
            auto changed=baseline.with_optimizations(policy);
            CHECK(changed.cycles()==baseline.cycles());CHECK(changed.tag()==baseline.tag());
            near(changed.phase_raw(),baseline.phase_raw());near(changed.read(),baseline.read());
            CHECK(baseline.closed().with_optimizations(policy).deleted());
        }
    }
    DynamicsEngine shared;
    CHECK(&shared.design() == &initial.design());
    clear_design_cache();
    near(initial.read(), Real("0.25"));
    CHECK(design_cache_info().designs == 0);
    auto copy = initial.closed(); CHECK(copy.deleted()); CHECK(!initial.deleted());
    throws<std::logic_error>([&] { (void)copy.read(); });
    CloseOptions options; options.graceful = true; options.floor = Real("0.9"); options.max_cycles = 100;
    auto graceful = initial.closed(options);
    CHECK(graceful.deleted()); CHECK(graceful.close_cycles() > 0); CHECK(graceful.close_cycles() <= 100);
    throws<std::invalid_argument>([&] { (void)initial.evolved(-1); });
    throws<std::domain_error>([&] { (void)initial.tagged(Number(Complex{Real(1), Real(1)})); });
    DynamicsParameters invalid; invalid.period = 2;
    throws<std::invalid_argument>([&] { DynamicsEngine rejected(invalid); });
    invalid.period = 64; invalid.gamma = 0;
    throws<std::invalid_argument>([&] { DynamicsEngine rejected(invalid); });
    std::vector<std::future<void>> workers;
    for (std::size_t t = 0; t < 4; ++t) workers.push_back(std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < 20; ++i) {
            auto policy=optimization::Policy{}.with("0011",i%2==0);
            DynamicsEngine engine({},0,0,policy); CHECK(engine.evolved(64).cycles() == 64);
            auto changed=engine.with_optimizations(policy);
            if(i%2)CHECK(&engine.design()!=&changed.design());
            near(engine.read(),changed.read());
            clear_design_cache();
        }
    }));
    for (auto& worker : workers) worker.get();
}
