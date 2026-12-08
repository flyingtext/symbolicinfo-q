#include "../test_support.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <iostream>
#include <numeric>
#include <random>
using namespace carrier;
namespace {
Real real(const char* s){return Number::decimal(s).real();}
void near(Real a,Real b){CHECK(abs(a-b)<Real(4096)*std::numeric_limits<Real>::epsilon()*(1+abs(b)));}
std::vector<Complex> dense(const QuantumCircuit& circuit) {
    const auto size=std::size_t(1)<<detail::index(circuit.qubits());
    std::vector<Complex> state(size);state[detail::index(circuit.basis())]={1,0};
    auto multiply=[](Complex a,Complex b){return Complex{Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};};
    for(const auto& op:circuit.operations()) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            CHECK(gate->targets().size()==1);const auto bit=std::size_t(1)<<detail::index(gate->targets()[0]);
            for(std::size_t key=0;key<size;++key)if(!(key&bit)) {
                const auto a=state[key],b=state[key|bit];
                for(std::size_t out=0;out<2;++out) {
                    const auto x=multiply(gate->matrix()[out*2].complex(),a),y=multiply(gate->matrix()[out*2+1].complex(),b);
                    state[out?key|bit:key]={Real(x.real+y.real),Real(x.imag+y.imag)};
                }
            }
        } else {
            const auto& phase=std::get<PhasePolynomial>(op);
            for(std::size_t key=0;key<size;++key) {
                Real angle=0;
                for(const auto& [mask,a]:phase.angles){Integer x=Integer(key)&mask;bool odd=false;while(x!=0){odd=!odd;x&=x-1;}angle+=odd?Real(-a):a;}
                state[key]=multiply(state[key],{Real(cos(angle)),Real(sin(angle))});
            }
        }
    }
    return state;
}
QuantumCircuit circuit(std::size_t n,const std::vector<std::size_t>& mapping,bool hyper=false) {
    auto result=QuantumCircuit(Integer(n));
    for(auto q:mapping)result=result.appended(Gate::h(Integer(q))).appended(Gate::phase(Integer(q),real("0.13")));
    PhasePolynomial p;
    for(std::size_t i=0;i<n;++i) {
        p.angles[Integer(1)<<mapping[i]]=real("0.17")*Real(i+1);
        if(i+1<n)p.angles[(Integer(1)<<mapping[i])|(Integer(1)<<mapping[i+1])]=real("0.21");
    }
    if(hyper)p.angles[(Integer(1)<<mapping[0])|(Integer(1)<<mapping[1])|(Integer(1)<<mapping[2])]=real("-0.37");
    result=result.appended(p);
    for(std::size_t i=0;i<n;++i)result=result.appended(GateLibrary::make(i%2?"rx":"ry",{Integer(mapping[i])},{real("0.63")}));
    return result;
}
void probabilities(bool owner,bool numeric_bits) {
    auto policy=optimization::Policy{}.with("0024",numeric_bits).with("0104",true).with("0168",owner);
    for(bool hyper:{false,true}) {
        auto source=circuit(6,{4,0,5,2,1,3},hyper);auto plan=ChainPhasePlan::compile(source,policy);CHECK(plan);
        CHECK(!ChainPhasePlan::compile(source,policy.with("0104",false)));
        auto general=ContractionEngine(policy.with("0104",false)).distribution(source);
        const auto reference=dense(source);Real total=0;
        for(std::size_t key=0;key<reference.size();++key) {
            Real probability=1;
            const auto selected=plan->sample([&](std::size_t bit,const Real& zero) {bool high=(key>>bit)&1;probability*=high?Real(1-zero):zero;return high;});
            CHECK(selected==Integer(key));const auto z=reference[key];near(probability,Real(z.real*z.real+z.imag*z.imag));total+=probability;if(key<8)near(general.marginal(63,Integer(key)),probability);
        }
        near(total,1);
        CHECK(!ChainPhasePlan::compile(source.appended(Gate::cx(0,1))));
        CHECK(!ChainPhasePlan::compile(source.appended(PhasePolynomial{{{1,real("0.2")}}})));
    }
    // Disconnected components, isolated qubits, and unequal block widths.
    auto source=QuantumCircuit(5);for(int q=0;q<5;++q)source=source.appended(Gate::h(q));
    source=source.appended(PhasePolynomial{{{3,real("0.2")},{24,real("0.4")}}});
    for(int q=0;q<5;++q)source=source.appended(GateLibrary::make("ry",{Integer(q)},{real("0.42")}));
    auto plan=ChainPhasePlan::compile(source,policy);CHECK(plan);CHECK(plan->blocks()>1);
    const auto reference=dense(source);
    for(std::size_t key=0;key<reference.size();++key) {
        Real probability=1;
        CHECK(plan->sample([&](std::size_t bit,const Real& zero){const bool high=(key>>bit)&1;probability*=high?Real(1-zero):zero;return high;})==Integer(key));
        const auto z=reference[key];near(probability,Real(z.real*z.real+z.imag*z.imag));
    }
    PhasePolynomial dense_phase;
    for(int a=0;a<40;++a)for(int b=a+1;b<40;++b)dense_phase.angles[(Integer(1)<<a)|(Integer(1)<<b)]=real("0.01");
    CHECK(!ChainPhasePlan::compile(QuantumCircuit(40).appended(dense_phase)));
    CHECK(!ChainPhasePlan::compile(QuantumCircuit(20)));
}
}
int main(){try{
 setenv("CARRIER_CHAIN_PHASE","0",1);for(bool numeric_bits:{true,false,true})for(bool owner:{false,true})probabilities(owner,numeric_bits);
 auto source=QuantumCircuit(18).appended(Gate::h(0)).appended(Gate::h(1)).appended(PhasePolynomial{{{3,real("0.2")}}});
 for(bool enabled:{false,true}){setenv("CARRIER_CHAIN_PHASE",enabled?"0":"1",1);auto policy=optimization::Policy{}.with("0104",enabled);auto distribution=ContractionEngine(policy).distribution(source);CHECK(bool(distribution.chain_sampling_plan())==enabled);}
 setenv("CARRIER_CHAIN_PHASE","0",1);CHECK(!ChainPhasePlan::compile(source));setenv("CARRIER_CHAIN_PHASE","bad",1);throws<std::invalid_argument>([&]{ChainPhasePlan::compile(source);});unsetenv("CARRIER_CHAIN_PHASE");
 std::cout<<checks<<" phase chain policy checks passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
