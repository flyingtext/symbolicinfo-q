#include "../../test_support.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/contraction/distribution/back/phase_bound_plan.hpp"
#include "carrier/contraction/distribution/back/phase_mass_plan.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <iostream>
#include <numeric>
#include <random>
#include <set>
using namespace carrier;
namespace {
Real real(const char* s){return Number::decimal(s).real();}
void near(Real a,Real b){CHECK(abs(a-b)<Real(4096)*std::numeric_limits<Real>::epsilon()*(1+abs(b)));}
void verify(const QuantumCircuit& source) {
    auto plan=PhaseTracePlan::compile(source);CHECK(plan);
    const auto fully_observed=plan->graph(63);
    const std::set<Integer> outputs(fully_observed.outputs().begin(),fully_observed.outputs().end());
    for(const auto& factor:fully_observed.factors()) {
        bool ket=false,bra=false;
        for(const auto& variable:factor.variables)if(!outputs.contains(variable)) {
            if(variable<6)ket=true;else bra=true;
        }
        CHECK(!(ket && bra));
    }
    for(Integer mask:{Integer(0),Integer(1),Integer(10),Integer(21),Integer(63)}) {
        Real total=0;
        for(Integer pattern=0;pattern<64;++pattern) {
            if((pattern&mask)!=pattern)continue;
            const Real mass=plan->mass(mask,pattern);total+=mass;
            for(std::size_t bit:{std::size_t(0),std::size_t(3),std::size_t(5)}) {
                const auto split=plan->split(mask,pattern,bit);
                const auto scaled=plan->split(mask,pattern,bit,true);
                near(Real(split[0]+split[1]),mass);
                if(mass>0)near(Real(scaled[0]/(scaled[0]+scaled[1])),Real(split[0]/mass));
            }
        }
        near(total,1);
    }
    CHECK(plan->mass(1,2)==0);CHECK(plan->mass(127,64)==0);
    const auto impossible=plan->split(1,2,3,true);CHECK(impossible[0]==0 && impossible[1]==0);
    throws<std::invalid_argument>([&]{plan->mass(-1,0);});
    throws<std::out_of_range>([&]{plan->split(0,0,6);});
}
void probabilities() {
    for(bool hyper:{false,true}) {
        auto source=QuantumCircuit(6,Integer(19));
        for(int q=0;q<6;++q)source=source.appended(GateLibrary::make("ry",{Integer(q)},{real("0.47")*Real(q+1)}))
            .appended(Gate::phase(q,real("0.19")));
        PhasePolynomial p;
        for(int q=0;q<6;++q) {
            p.angles[Integer(1)<<q]=real("0.11")*Real(q+1);
            for(int r=q+1;r<6;++r)p.angles[(Integer(1)<<q)|(Integer(1)<<r)]=real("-0.037")*Real(q+r+1);
        }
        p.angles[0]=real("0.7");
        if(hyper){p.angles[21]=real("0.17");p.angles[63]=real("-0.23");}
        source=source.appended(p);
        for(int q=0;q<6;++q)source=source.appended(GateLibrary::make(q%2?"rx":"ry",{Integer(q)},{real("-0.63")}))
            .appended(Gate::phase(q,real("0.31")));
        verify(source);
        CHECK(!PhaseTracePlan::compile(source.appended(Gate::cx(0,1))));
        CHECK(!PhaseTracePlan::compile(source.appended(p)));
        CHECK(!PhaseTracePlan::compile(source.appended(QuantumFilter{Predicate::subcube(1,0)})));
    }
    auto deterministic=QuantumCircuit(6,Integer(5)).appended(PhasePolynomial{{{3,real("0.17")},{48,real("-0.2")}}});
    auto plan=PhaseTracePlan::compile(deterministic);CHECK(plan);
    near(plan->mass(63,5),1);near(plan->mass(63,4),0);
    const auto split=plan->split(0,0,2,true);near(split[0],0);CHECK(split[1]>0);
}

void bounded_choices() {
    auto source=QuantumCircuit(6);for(int q=0;q<6;++q)source=source.appended(Gate::h(q));
    PhasePolynomial phases;
    for(int q=0;q<6;++q)for(int r=q+1;r<6;++r)phases.angles[(Integer(1)<<q)|(Integer(1)<<r)]=real("0.00001");
    source=source.appended(phases);
    for(int q=0;q<6;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.63")}));
    auto trace=PhaseTracePlan::compile(source);CHECK(trace);
    auto bounds=PhaseBoundPlan::compile(*trace);CHECK(bounds);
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
    auto unsupported=PhaseTracePlan::compile(strong.appended(phases));CHECK(unsupported);
    CHECK(!unsupported->choose(0,0,0,[&]{++calls;return real("0.5");}));CHECK(calls==1);
    PhasePolynomial near_pauli{{{1,real("0.37")},{3,real("1.5707")}}};
    auto pauli=strong.appended(near_pauli);
    for(int q=0;q<6;++q)pauli=pauli.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.63")}));
    const auto pauli_trace=PhaseTracePlan::compile(pauli);CHECK(pauli_trace);
    const auto pauli_mass=pauli_trace->split(0,0,0,true);
    const auto pauli_choice=pauli_trace->choose(0,0,0,[]{return real("0.5");});
    CHECK(pauli_choice && *pauli_choice==(real("0.5")>=Real(pauli_mass[0]/(pauli_mass[0]+pauli_mass[1]))));
    CHECK(pauli_trace->bound_stats()[1]==1);
}
void bounded_sampling() {
    auto source=QuantumCircuit(18);for(int q=0;q<18;++q)source=source.appended(Gate::h(q));
    PhasePolynomial phases;
    for(int q=0;q<18;++q)for(int r=q+1;r<18;++r)phases.angles[(Integer(1)<<q)|(Integer(1)<<r)]=real("0.000000000001");
    source=source.appended(phases);
    for(int q=0;q<18;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.63")}));
    auto distribution=ContractionEngine().distribution(source);
    CHECK(!distribution.chain_sampling_plan());
    ConditionalSampler whole(distribution,Integer(17)),chunked(distribution,Integer(17));
    const auto first=whole.sample(2).counts;
    auto second=chunked.sample(1).counts;
    for(const auto& [key,count]:chunked.sample(1).counts)second[key]+=count;
    CHECK(first==second);
    const auto stats=distribution.contraction_statistics();
    CHECK(stats.at("phase_bound_decisions")==72);CHECK(stats.at("phase_bound_fallbacks")==0);
}
void tiny_prefix() {
    // The fixed prefix has mass far below float's range; its conditional
    // last-bit probabilities remain ordinary representable numbers.
    auto source=QuantumCircuit(18);
    for(int q=0;q<17;++q)source=source.appended(GateLibrary::make("ry",{Integer(q)},{real("0.00002")}));
    source=source.appended(Gate::h(17));
    PhasePolynomial phases;
    for(int q=0;q<17;++q)phases.angles[(Integer(1)<<q)|(Integer(1)<<17)]=real("0.13");
    auto plan=PhaseTracePlan::compile(source.appended(phases));CHECK(plan);
    const Integer mask=(Integer(1)<<17)-1;
    const auto pair=plan->split(mask,mask,17,true);
    CHECK(pair[0]>0 && pair[1]>0);
    near(Real(pair[0]/(pair[0]+pair[1])),real("0.5"));
}
void sampling() {
    auto source=QuantumCircuit(18);for(int q=0;q<18;++q)source=source.appended(Gate::h(q));
    PhasePolynomial p;
    for(int q=0;q<18;++q) {
        p.angles[Integer(1)<<q]=real("0.11");
        for(int r=q+1;r<18;++r)if(q/6==r/6)p.angles[(Integer(1)<<q)|(Integer(1)<<r)]=real("0.07");
    }
    source=source.appended(p);
    for(int q=0;q<18;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.53")}));
    auto distribution=ContractionEngine().distribution(source);
    CHECK(!distribution.chain_sampling_plan());
    CHECK(!PhaseMassPlan::compile(source,{}));
    ConditionalSampler all(distribution,Integer(12)),chunked(distribution,Integer(12));
    const auto expected=all.sample(4).counts;
    auto actual=chunked.sample(1).counts;for(const auto& [key,count]:chunked.sample(3).counts)actual[key]+=count;
    CHECK(actual==expected);
    for(const auto& [key,count]:expected) {
        CHECK(count>0);CHECK(key>=0 && key<(Integer(1)<<18));
        CHECK(distribution.marginal((Integer(1)<<18)-1,key)>0);
    }
    auto conditioned=distribution.conditioned(Predicate::subcube(1,0));
    near(conditioned.marginal(1,1),0);near(conditioned.marginal(1,0),1);
    near(conditioned.marginal(3,2),Real(distribution.marginal(3,2)/distribution.marginal(1,0)));
}
void wide_trace() {
    // Dense long-range graph; the query width, not register size, controls tracing.
    auto source=QuantumCircuit(83);for(int q=0;q<83;++q)source=source.appended(Gate::h(q));
    PhasePolynomial phase;
    for(int q=0;q<83;++q)for(int r=q+1;r<83;++r)phase.angles[(Integer(1)<<q)|(Integer(1)<<r)]=real("0.003");
    source=source.appended(phase);
    for(int q=0;q<83;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("0.41")}));
    auto plan=PhaseTracePlan::compile(source);CHECK(plan);
    const Integer mask=Integer(1)<<80;
    const auto graph=plan->graph(mask);CHECK(graph.outputs().size()==1);
    CHECK(graph.factors().size()==84+2*82);
    near(plan->mass(mask,0),real("0.5"));
    const auto split=plan->split(0,0,80,true);near(Real(split[0]/(split[0]+split[1])),real("0.5"));
    // Normal compilation must preserve the usable phase representation.
    auto compiled=source.compile();CHECK(PhaseTracePlan::compile(compiled));
    auto distribution=ContractionEngine().distribution(compiled);
    near(distribution.marginal(mask,0),real("0.5"));
}
}
int main(int argc,char**){try{std::cout.precision(17);if(argc>1){sampling();bounded_sampling();}else{probabilities();wide_trace();tiny_prefix();bounded_choices();}std::cout<<checks<<" phase trace checks passed\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
