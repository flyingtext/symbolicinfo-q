#include "../../src/contraction/deferred/back/budget/proxy.hpp"
#include "carrier/common/execution/workspace_budget.hpp"
#include "../../src/contraction/deferred/back/budget/strategy.hpp"
#include "carrier/carrier.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "../../src/contraction/individual/back/rx-distance/strategy.hpp"
#include "../../src/contraction/individual/back/cpu-mode/strategy.hpp"
#include "../../src/contraction/deferred/back/uniform-input/strategy.hpp"
#include "../../src/contraction/individual/back/phase-release/strategy.hpp"
#include "../../src/contraction/deferred/back/cpu-axis-tile/strategy.hpp"
#include <future>
#include <bit>
#include <iostream>
#include <stdexcept>
using namespace carrier;
using optimization::Policy;
void require(bool condition) {if(!condition) throw std::runtime_error("optimization module assertion failed");}
Complex mul(Complex a,Complex b) {return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex add(Complex a,Complex b) {return {Real(a.real+b.real),Real(a.imag+b.imag)};}
void near(Complex a,Complex b) {
#ifdef CARRIER_FLOAT32
    const Real tolerance=Real(0.00003);
#else
    const Real tolerance=Number::decimal("1e-60").real();
#endif
    using std::abs;
    // Backend headers need not export their build macro; precision is authoritative.
    const Real bound=std::max(tolerance,Real(Real(256)*std::numeric_limits<Real>::epsilon()));
    require(abs(a.real-b.real)<bound && abs(a.imag-b.imag)<bound);
}
int main() {
    {
        using Budget=optimization::WorkspaceAllowance;
        const std::size_t mib=std::size_t(1)<<20;
        auto require=[](bool ok){if(!ok)throw std::runtime_error("workspace budget selection check");};
        optimization::BudgetOwners<std::size_t> owners;
        unsigned calls=0;
        const auto& on=owners.get(true,[&]{++calls;return std::make_unique<std::size_t>(32);});
        const auto& off=owners.get(false,[&]{++calls;return std::make_unique<std::size_t>(8);});
        const auto& again=owners.get(true,[&]{++calls;return std::make_unique<std::size_t>(99);});
        require(calls==2 && &again==&on && &off!=&on && off==8 && on==32);
        using Owners=optimization::BudgetOwners<std::size_t>;
        require(Owners::exceeds(32,1,8));require(!Owners::exceeds(7,1,8));
        require(Owners::exceeds(std::numeric_limits<std::size_t>::max(),1,8));
        const auto fixed=optimization::Policy{}.with("0099",false);
        require(WorkspaceBudget::automatic(fixed)==Budget::choose(std::getenv("CARRIER_WORKSPACE_MIB"),std::nullopt,false));
        for(bool adaptive:{true,false,true}) {
            require(Budget::choose(nullptr,128*mib,adaptive)==(adaptive?64*mib:768*mib));
            require(Budget::choose(nullptr,std::nullopt,adaptive)==768*mib);
            require(Budget::choose("32",0,adaptive)==32*mib);
            require(Budget::choose(nullptr,0,adaptive)==(adaptive?0u:768*mib));
            require(Budget::choose(nullptr,std::numeric_limits<std::size_t>::max(),adaptive)==(adaptive?std::numeric_limits<std::size_t>::max()/2:768*mib));
            for(const char* invalid:{"","0","-1","1x","18446744073709551615"}) {
                bool rejected=false;try{(void)Budget::choose(invalid,128*mib,adaptive);}catch(const std::exception&){rejected=true;}
                require(rejected);
            }
        }
    }

    try {
        const Policy on=Policy{}.with("0120",true).with("0143",true).with("0121",true).with("0153",true).with("0119",true);
        const auto off=on.with("0120",false).with("0143",false).with("0121",false).with("0153",false).with("0119",false);
        require(on.enabled("0120") && !off.enabled("0120"));
        const auto independent=on.with("0002",false);
        require(!independent.enabled("0002") && on.enabled("0002"));
        bool rejected=false;try {(void)on.with("9999",false);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected);rejected=false;try {(void)on.with("0149",true);}catch(const std::invalid_argument&){rejected=true;}require(rejected);
        std::vector<std::array<Complex,2>> wires(3,{Complex{Real(0.5),0},Complex{Real(0.5),0}});
        const auto uniform=optimization::uniform_input(wires,on);
        require(bool(uniform));near(*uniform,{Real(0.125),0});
        require(!optimization::uniform_input(wires,off));
        wires.back()[1].imag=1;require(!optimization::uniform_input(wires,on));
        std::vector<Complex> retained;int preparations=0,creations=0;
        const auto prepare=[&]{++preparations;retained={{2,0}};};
        const auto create=[&]{++creations;return std::vector<Complex>{{2,0}};};
        auto transient=optimization::initial_output(false,retained,prepare,create,on);
        require(preparations==0 && creations==1 && retained.empty());
        auto copied=optimization::initial_output(false,retained,prepare,create,off);
        require(preparations==1 && creations==1 && copied==transient && !retained.empty());
        require(optimization::initial_output(true,retained,prepare,create,on)==copied);
        require(preparations==1 && creations==1);
        const auto matrix=GateLibrary::make("rx",{0},{Real(0.31)}).matrix();
        std::array<Complex,4> m;for(std::size_t j=0;j<4;++j)m[j]=matrix[j].complex();
        std::vector<std::array<Complex,4>> matrices(7,m);
        require(optimization::full_phase_transform({matrices,128,true},on));
        require(!optimization::full_phase_transform({matrices,128,true},off));
        require(!optimization::full_phase_transform({matrices,1,true},on));
        const auto weights=optimization::distance_weights(matrices,on);
        require(weights.size()==8 && optimization::distance_weights(matrices,off).empty());
        matrices.back()[0].real+=1;
        require(optimization::distance_weights(matrices,on).empty());
        for(std::size_t width:{0u,4u,11u}) {
            std::vector<Complex> a(std::size_t(1)<<width),b;
            for(std::size_t k=0;k<a.size();++k)a[k]={Real(k%13)/17,Real(k%5)/11};b=a;
            const auto butterfly=[](std::size_t,Complex& x,Complex& y) {const auto a=x,b=y;x=add(a,b);y={Real(a.real-b.real),Real(a.imag-b.imag)};};
            optimization::transform_axes(a,width,butterfly,on);optimization::transform_axes(b,width,butterfly,off);
            require(a==b);
        }
        QuantumCircuit circuit(7);
        for(int q=0;q<7;++q)circuit=circuit.appended(Gate::h(q));
        PhasePolynomial phase;
        for(int mask=1;mask<=40;++mask)phase.angles[Integer(mask)]=Real(mask)/Real(1900);
        circuit=circuit.appended(phase);
        for(int q=0;q<7;++q)circuit=circuit.appended(GateLibrary::make("rx",{q},{Real(0.31)}));
        // Independent dense oracle: evaluate the original polynomial, then
        // apply each original RX matrix. No DiagonalMixerKernel/Walsh transform.
        std::vector<Complex> oracle(128);
        Real amplitude=1;for(int q=0;q<7;++q)amplitude*=Gate::h(q).matrix()[0].real();
        for(unsigned key=0;key<128;++key) {
            Real angle=0;for(unsigned mask=1;mask<=40;++mask)
                angle+=(std::popcount(key&mask)%2?Real(-1):Real(1))*Real(mask)/Real(1900);
            oracle[key]={Real(amplitude*cos(angle)),Real(amplitude*sin(angle))};
        }
        for(unsigned q=0;q<7;++q)for(unsigned key=0;key<128;++key)if(!(key&(1u<<q))) {
            const auto a=oracle[key],b=oracle[key|(1u<<q)];
            oracle[key]=add(mul(m[0],a),mul(m[1],b));oracle[key|(1u<<q)]=add(mul(m[2],a),mul(m[3],b));
        }
        std::vector<Integer> keys;for(int k=0;k<128;++k)keys.emplace_back(k);
        for(bool distance:{false,true})for(bool tile:{false,true})for(bool uniform:{false,true})for(bool release:{false,true})for(bool cost:{false,true}) {
            const auto policy=on.with("0120",distance).with("0143",tile).with("0121",uniform).with("0153",release).with("0119",cost);
#ifdef CARRIER_OPT_GPU_BUILD
            auto plan=compile_slice_execution(circuit,0,false,policy);
#else
            auto plan=compile_slice_execution(circuit,0,policy);
#endif
            require(bool(plan));near(plan->evaluate(3).complex(),oracle[3]);
#ifdef CARRIER_OPT_GPU_BUILD
            auto cold=compile_slice_execution(circuit,0,false,policy);
#else
            auto cold=compile_slice_execution(circuit,0,policy);
#endif
            require(bool(cold));const auto& all=cold->amplitudes();
            for(std::size_t k=0;k<all.size();++k)near(all[k],oracle[k]);
            const auto values=plan->evaluate_many(keys);
            for(std::size_t k=0;k<values.size();++k)near(values[k].complex(),oracle[k]);
        }
        auto source=Carrier::quantum(7).with_optimizations(off);
        auto session=source.session();for(const auto& op:circuit.operations()) {
            if(const auto* gate=std::get_if<Gate>(&op))session.gate(*gate);
            else if(const auto* p=std::get_if<PhasePolynomial>(&op))session.walsh_phase(p->angles);
        }
        session.compile();
        auto state=session.snapshot();
        require(!state.optimizations().enabled("0120") && !state.optimizations().enabled("0143"));
        auto enabled=state.with_optimizations(on);
        auto left=std::async(std::launch::async,[&]{return state.amplitudes(keys);});
        auto right=std::async(std::launch::async,[&]{return enabled.amplitudes(keys);});
        const auto a=left.get(),b=right.get();for(unsigned k=0;k<128;++k){near(a[k].complex(),oracle[k]);near(b[k].complex(),oracle[k]);}
        const auto distribution=state.distribution();
        const auto optimized_distribution=enabled.distribution();
        Real total=0;for(const auto& value:oracle)total+=value.real*value.real+value.imag*value.imag;
        near({distribution.total_mass(),0},{total,0});
        for(unsigned k=0;k<128;++k) {
            const auto expected=(oracle[k].real*oracle[k].real+oracle[k].imag*oracle[k].imag)/total;
            near({distribution.marginal(127,k),0},{expected,0});
            near({optimized_distribution.marginal(127,k),0},{expected,0});
        }
        const auto conditioned=distribution.conditioned(Predicate::subcube(1,0));
        require(conditioned.marginal(1,0)>Real(0.999));
        const auto sampled=state.sample(32,Integer(17));
        Integer count=0;for(const auto& [key,n]:sampled.counts){require(key>=0 && key<128);count+=n;}require(count==32);
        std::cout<<"optimization modules: policy isolation, mixed switches, independent oracle passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
