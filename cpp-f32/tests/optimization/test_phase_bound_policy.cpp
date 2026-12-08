#include "../test_support.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/contraction/distribution/back/phase_bound_plan.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <cstdlib>
#include <iostream>
using namespace carrier;
Real real(const char* s){return Number::decimal(s).real();}
void bounded_choices(bool direct) {
    auto policy=optimization::Policy{}.with("0024",direct).with("0106",true).with("0105",false);
    auto source=QuantumCircuit(6);for(int q=0;q<6;++q)source=source.appended(Gate::h(q));
    PhasePolynomial phases;
    for(int q=0;q<6;++q)for(int r=q+1;r<6;++r)phases.angles[(Integer(1)<<q)|(Integer(1)<<r)]=real("0.00001");
    source=source.appended(phases);
    for(int q=0;q<6;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.63")}));
    auto trace=PhaseTracePlan::compile(source,policy);CHECK(trace);
    auto bounds=PhaseBoundPlan::compile(*trace);CHECK(bounds);
    {
        auto temporary=PhaseTracePlan::compile(source,policy);
        auto detached=PhaseBoundPlan::compile(*temporary);CHECK(detached);
        temporary.reset();
        CHECK(detached->mass_bounds(3,1)==bounds->mass_bounds(3,1));
    }
    for(Integer mask:{Integer(0),Integer(3),Integer(31)}) {
        const std::size_t bit=mask==0?0:mask==3?2:5;
        for(Integer pattern=0;pattern<=mask;++pattern) {
            const auto left=bounds->mass_bounds(mask|(Integer(1)<<bit),pattern);
            const auto right=bounds->mass_bounds(mask|(Integer(1)<<bit),pattern|(Integer(1)<<bit));
            CHECK(left[0]>0 && right[0]>0);
            const auto mass=trace->split(mask,pattern,bit,true);
            const Real probability=mass[0]/(mass[0]+mass[1]);
            const Real low=decimal_value(Rational(left[0]/(left[0]+right[1])));
            const Real high=decimal_value(Rational(left[1]/(left[1]+right[0])));
            CHECK(probability>=low && probability<=high);
            for(const Real draw:{real("0.1"),real("0.9")}) {
                int calls=0;auto choice=trace->choose(mask,pattern,bit,[&]{++calls;return draw;});
                CHECK(choice && *choice==(draw>=probability));CHECK(calls==1);
            }
        }
    }
    const auto before=trace->bound_stats();int calls=0;
    const auto choice=trace->choose(0,0,0,[&]{++calls;return real("0.5");});
    const auto mass=trace->split(0,0,0,true);
    CHECK(choice && *choice==(real("0.5")>=Real(mass[0]/(mass[0]+mass[1]))));
    CHECK(calls==1);CHECK(trace->bound_stats()[2]==before[2]+1);
    CHECK(trace->bound_stats()[1]>0);
    CHECK(!trace->choose(1,0,0,[&]{++calls;return real("0.5");}));CHECK(calls==1);
    throws<std::invalid_argument>([&]{trace->choose(0,0,0,[]{return Real(-1);});});
    // A wide enclosure must not consume a random number.
    auto strong=QuantumCircuit(6);for(int q=0;q<6;++q)strong=strong.appended(Gate::h(q));
    for(auto& [mask,angle]:phases.angles)angle=real("0.3");
    auto unsupported=PhaseTracePlan::compile(strong.appended(phases),policy);CHECK(unsupported);
    CHECK(!unsupported->choose(0,0,0,[&]{++calls;return real("0.5");}));CHECK(calls==1);
    PhasePolynomial near_pauli{{{1,real("0.37")},{3,real("1.5707")}}};
    auto pauli=strong.appended(near_pauli);
    for(int q=0;q<6;++q)pauli=pauli.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.63")}));
    const auto pauli_trace=PhaseTracePlan::compile(pauli,policy);CHECK(pauli_trace);
    const auto pauli_mass=pauli_trace->split(0,0,0,true);
    const auto pauli_choice=pauli_trace->choose(0,0,0,[]{return real("0.5");});
    CHECK(pauli_choice && *pauli_choice==(real("0.5")>=Real(pauli_mass[0]/(pauli_mass[0]+pauli_mass[1]))));
    CHECK(pauli_trace->bound_stats()[1]==1);
}
int main(){try{
 setenv("CARRIER_PHASE_BOUNDS","0",1);for(bool direct:{true,false,true})bounded_choices(direct);
 auto circuit=QuantumCircuit(3);for(unsigned q=0;q<3;++q)circuit=circuit.appended(Gate::h(q));circuit=circuit.appended(PhasePolynomial{{{3,real("0.00001")}}});
 setenv("CARRIER_PHASE_BOUNDS","1",1);auto off=PhaseTracePlan::compile(circuit,optimization::Policy{}.with("0106",false));CHECK(off);CHECK(!PhaseBoundPlan::compile(*off));unsigned draws=0;CHECK(!off->choose(0,0,0,[&]{++draws;return real("0.5");}));CHECK(draws==0);CHECK(off->bound_stats()==(std::array<Integer,3>{0,0,0}));auto mass=off->split(0,0,0);CHECK(mass[0]>0 && mass[1]>0);
 setenv("CARRIER_PHASE_BOUNDS","0",1);auto inherited=PhaseTracePlan::compile(circuit);CHECK(!PhaseBoundPlan::compile(*inherited));unsetenv("CARRIER_PHASE_BOUNDS");
 std::cout<<checks<<" phase bound policy checks passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
