#include "carrier/contraction/deferred/middle/lowering/structured-control/command.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/representation/deferred/middle/decision_diagram.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool ok,std::source_location at=std::source_location::current()) {
    if(!ok)throw std::runtime_error("three optimizations check "+std::to_string(at.line()));
}
void near(const Number& a,const Number& b) {
    auto z=(a-b).complex();check(abs(z.real)<Real(0.00003) && abs(z.imag)<Real(0.00003));
}
SliceBoundary boundary(unsigned n) {
    SliceBoundary b;for(unsigned q=0;q<n;++q){b.inputs.push_back({q,q});b.outputs.push_back({q+n,q});}return b;
}
int main(){try {
    for(const auto policy:{optimization::Policy{},optimization::Policy{}.with("0179",false)}) {
        for(const auto kernel:{Gate::x(2),Gate::h(2),Gate::phase(2,SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/4)),Gate::swap(1,2),Gate({}, {Number(Complex{0,1})})}) {
            ControlledGate g({0},kernel,Integer(0));
            auto s=CarrierSlice::operations(boundary(3),{g},{policy},Number(Complex{0,1}),{},SliceOrigin{13,{4},2});
            auto lowered=optimization::LowerControlled::execute(s);
            check(lowered.boundary()==s.boundary());check(lowered.origin().revision==13);
            for(unsigned x=0;x<8;++x)for(unsigned y=0;y<8;++y)
                near(SliceReferenceEvaluator::value(s,x,y),SliceReferenceEvaluator::value(lowered,x,y));
            for(unsigned x=0;x<8;++x) {
                auto circuit=QuantumCircuit(3,x).appended(g);
                AmplitudePlan plan(circuit,policy);
                for(unsigned y=0;y<8;++y)
                    near(Number(Complex{0,1})*plan.evaluate(y),SliceReferenceEvaluator::value(s,x,y));
            }
            check(lower_controlled_rule(s,0).outcome==circuit::Outcome::cell_budget);
        }
    }
    bool invalid=false;try{(void)ControlledGate({0},Gate::x(0));}catch(const std::invalid_argument&){invalid=true;}check(invalid);
    auto session=Carrier::quantum(3,3).session();
    session.gate("mcx",{0,1,2});
    auto committed=session.commit();near(AmplitudePlan(committed.circuit()).evaluate(7),1);
    auto phases=Carrier::quantum(3,7).session();phases.gate("mcp",{0,1,2},{Real(0.3)});
    near(AmplitudePlan(phases.commit().circuit()).evaluate(7),Number(Complex{Real(cos(Real(0.3))),Real(sin(Real(0.3)))}));
    std::vector<Integer> controls;for(unsigned q=0;q<70;++q)controls.emplace_back(q);
    auto wide=CarrierSlice::operations(boundary(71),{ControlledGate(controls,Gate::x(70))});
    auto compact=optimization::LowerControlled::execute(wide);
    const auto& fs=std::get<FactorizedSlicePayload>(compact.payload()).factors;
    check(fs.size()<=145);for(const auto& f:fs)check(f.entries.size()<=8);
    const auto wide_circuit=QuantumCircuit(71,(Integer(1)<<70)-1).appended(ControlledGate(controls,Gate::x(70)));
    near(AmplitudePlan(wide_circuit).evaluate((Integer(1)<<71)-1),1);
    auto bell=QuantumCircuit(2).appended(Gate::h(0)).appended(ControlledGate({0},Gate::x(1)));
    auto distribution=ContractionEngine{}.distribution(bell);
    check(abs(distribution.marginal(3,0)-Real(0.5))<Real(0.00003));
    check(abs(distribution.marginal(3,1))<Real(0.00003));
    auto shots=ConditionalSampler(distribution,Integer(17)).sample(64);
    Integer total=0;for(const auto& [key,count]:shots.counts){check(key==0 || key==3);total+=count;}check(total==64);
    Factor input{{2,5,130},{}};
    for(unsigned x=0;x<8;++x)input.entries.emplace(x,Number(Complex{Real(x+1),Real(7-x)}));
    auto dd=DecisionDiagram::from_sparse(input);
    const Number phase(Complex{0,1});
    for(const auto policy:{optimization::Policy{},optimization::Policy{}.with("0180",false)}) {
        auto changed=dd.with_optimizations(policy).modulated(5,1,phase);
        for(unsigned x=0;x<8;++x)near(changed.at(x),input.entries.at(x)*((x&5)==1?phase:Number(1)));
        near(dd.at(0),input.entries.at(0));
        auto zero=dd.with_optimizations(policy).modulated(0,0,0);for(unsigned x=0;x<8;++x)near(zero.at(x),0);
    }
    std::vector<Integer> scope;for(unsigned q=0;q<130;++q)scope.emplace_back(q);
    auto constant=DecisionDiagram::from_walsh(WalshSpectrum(scope,{{0,1}}));
    auto selected=constant.modulated((Integer(1)<<130)-1,(Integer(1)<<130)-1,phase,20000);
    check(selected.nodes()<300);near(selected.at(0),1);near(selected.at((Integer(1)<<130)-1),phase);
    bool bounded=false;try{(void)dd.modulated(5,1,phase,0);}catch(const ConversionLimit&){bounded=true;}check(bounded);
    std::vector<Gate> gates{Gate::h(2),Gate::x(130),Gate::phase(5,SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/4))};
    auto sequential=dd;for(const auto& g:gates)sequential=sequential.acted(g);
    for(const auto policy:{optimization::Policy{},optimization::Policy{}.with("0181",false)}) {
        auto batch=dd.with_optimizations(policy).acted_independent(gates);
        for(unsigned x=0;x<8;++x)near(batch.at(x),sequential.at(x));
    }
    invalid=false;try{(void)dd.acted_independent({Gate::h(2),Gate::x(2)});}catch(const std::invalid_argument&){invalid=true;}check(invalid);
    auto prefix=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::cx(0,1))
        .appended(Gate::h(0)).appended(Gate::x(1)).appended(Gate::h(2));
    for(const auto policy:{optimization::Policy{},optimization::Policy{}.with("0181",false)}) {
        PrefixAbsorber::Report report;
        auto absorbed=PrefixAbsorber::absorb_compressed(prefix,32,2048,262144,&report,policy);
        check(report.absorbed>0);
        for(unsigned x=0;x<8;++x)near(AmplitudePlan(absorbed,policy).evaluate(x),AmplitudePlan(prefix,policy).evaluate(x));
    }
    std::cout<<"structured controls, selective subcube, independent kernels passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
