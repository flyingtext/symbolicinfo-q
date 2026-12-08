#include "carrier/representation/deferred/middle/component_algebra.hpp"
#include "carrier/representation/deferred/front/component_algebra.hpp"
#include "carrier/contraction/deferred/middle/lowering/component_algebra.hpp"
#include "carrier/contraction/deferred/middle/lifting/operator_inverses.hpp"
#include "structure_test_support.hpp"
std::vector<QuantumOperation> motif(unsigned n){
    std::vector<QuantumOperation> ops{GateLibrary::make("ry",{0},{Real(0.11)}),GateLibrary::deferred("rz",{0},{Real(0.07)})};
    for(unsigned q=1;q<n;++q){ops.emplace_back(Gate::cx(q-1,q));ops.emplace_back(GateLibrary::make("rx",{Integer(q)},{Real(0.09)}));}
    return ops;
}
int main(){try{
    for(unsigned n=1;n<=3;++n){
        const auto block=motif(n);std::vector<QuantumOperation> ops;for(unsigned k=0;k<8;++k)ops.insert(ops.end(),block.begin(),block.end());
        auto components=operator_components(ops);check(components && components->size()==1);check(operator_period(ops,components->front().operations)==block.size());
        auto source=CarrierSlice::operations(boundary(n),ops,{},Number(Complex{Real(0.7),Real(-0.2)}),{Gate::y(0)},{11,{2,4,6},3,"component-algebra"});
        auto result=lower_component_algebra(source,65536);check(result.replacement.has_value());check(result.after<result.before);equivalent(source,*result.replacement,n);
        execution(ops,n,"component-algebra");scheduling(ops,n);
        check(lower_component_algebra(source,0).outcome==circuit::Outcome::cell_budget);
        check(!lower_component_algebra(CarrierSlice::operations(boundary(n),ops,{optimization::Policy{}.with("0076",false)}),65536).replacement);
    }
    const auto rotation=GateLibrary::make("ry",{0},{Real(0.19)});
    std::vector<QuantumOperation> crossed{rotation,GateLibrary::make("rx",{1},{Real(0.31)}),rotation.adjoint()};
    auto reduced=cancel_operator_inverses(crossed);check(reduced.size()==1);equivalent(CarrierSlice::operations(boundary(2),crossed),CarrierSlice::operations(boundary(2),reduced),2);
    std::vector<QuantumOperation> blocked{rotation,Gate::z(0),rotation.adjoint()};check(cancel_operator_inverses(blocked).size()==3);
    blocked={rotation,QuantumFilter{Predicate::subcube(1,0)},rotation.adjoint()};check(cancel_operator_inverses(blocked).size()==3);
    blocked={rotation,GateLibrary::make("ry",{0},{Real(-0.1901)})};check(cancel_operator_inverses(blocked).size()==2);
    auto decorated=CarrierSlice::operations(boundary(2),crossed,{},Number(Complex{Real(0.3),Real(0.7)}),{Gate::y(1)},{17,{1,5,8},2,"component-algebra"});
    auto lifted=lift_operator_inverses(decorated,4096);check(lifted.replacement.has_value());equivalent(decorated,*lifted.replacement,2);
    check(!lift_operator_inverses(CarrierSlice::operations(boundary(2),crossed,{optimization::Policy{}.with("0076",false)}),4096).replacement);
    auto phase=Gate::phase(0,Real(0.17));crossed={phase,Gate::controlled(0,Gate::phase(1,Real(0.37))),phase.adjoint()};reduced=cancel_operator_inverses(crossed);check(reduced.size()==1);equivalent(CarrierSlice::operations(boundary(2),crossed),CarrierSlice::operations(boundary(2),reduced),2);
    PhasePolynomial p{{{1,Real(0.17)}}},inverse{{{1,Real(-0.17)}}};p.exact_angles.emplace(2,SymbolicReal::rational(Rational(1)/7));inverse.exact_angles.emplace(2,-SymbolicReal::rational(Rational(1)/7));
    crossed={p,WalshDiagonal{{{0,Number(Real(0.7))},{3,Number(Real(0.2))}}},inverse};reduced=cancel_operator_inverses(crossed);check(reduced.size()==1);equivalent(CarrierSlice::operations(boundary(2),crossed),CarrierSlice::operations(boundary(2),reduced),2);
    // Interleaved disconnected components; arbitrary high semantic port IDs.
    std::vector<QuantumOperation> wide;
    for(unsigned k=0;k<8;++k)for(unsigned q=0;q<70;q+=2){wide.emplace_back(GateLibrary::make("ry",{Integer(q)},{Real(0.11)}));wide.emplace_back(Gate::cx(q,q+1));wide.push_back(GateLibrary::deferred("rz",{Integer(q+1)},{Real(0.07)}));}
    auto source=CarrierSlice::operations(boundary(70),wide);auto result=lower_component_algebra(source,65536);check(result.replacement.has_value());check(std::get<FactorizedSlicePayload>(result.replacement->payload()).factors.size()==35);
    std::vector<QuantumOperation> small;for(unsigned k=0;k<8;++k){small.emplace_back(GateLibrary::make("ry",{0},{Real(0.11)}));small.emplace_back(Gate::cx(0,1));small.push_back(GateLibrary::deferred("rz",{1},{Real(0.07)}));}
    const auto matrix=local_slice_matrix(CarrierSlice::operations(boundary(2),small),4096);const Integer x=Integer(1)<<69,y=(Integer(1)<<69)|3;Number expected=1;
    for(unsigned q=0;q<70;q+=2)expected=expected*matrix[detail::index((y>>q)&3)*4+detail::index((x>>q)&3)];
    auto actual=SliceReferenceEvaluator::value(*result.replacement,x,y);check(std::abs(value(actual)/value(expected)-std::complex<double>(1,0))<0.002);
    const auto program=compile_slice_program(QuantumCircuit(70).with_operations(wide));check(program.graph.nodes().size()==1);check(std::holds_alternative<FactorizedSlicePayload>(program.graph.nodes()[0].slice.payload()));check(program.graph.nodes()[0].slice.origin().family=="component-algebra");
    auto graph=FactorGraph::ket_open(QuantumCircuit(70,x).with_operations(wide));actual=FactorContraction(graph).with_observations(graph.observations({Predicate::subcube((Integer(1)<<70)-1,y)})).contracted().result();check(std::abs(value(actual)/value(expected)-std::complex<double>(1,0))<0.002);
    // A non-Clifford entangling mirror spans the full register, yet collapses exactly.
    std::vector<QuantumOperation> prefix;for(unsigned q=0;q<70;++q)prefix.emplace_back(GateLibrary::make("ry",{Integer(q)},{Real(0.13)}));for(unsigned q=1;q<70;++q)prefix.emplace_back(Gate::cx(q-1,q));
    std::vector<QuantumOperation> mirror=prefix;mirror.emplace_back(PhasePolynomial{{{0,Real(0.23)}}});for(auto it=prefix.rbegin();it!=prefix.rend();++it)mirror.emplace_back(std::get<Gate>(*it).adjoint());
    source=CarrierSlice::operations(boundary(70),mirror,{},Number(Complex{Real(0.7),Real(-0.2)}),{Gate::x(0)},{13,{1,2},3,"component-algebra"});
    auto cancelled=lift_operator_inverses(source,4096);check(cancelled.replacement.has_value());check(std::get<OperationSlicePayload>(cancelled.replacement->payload()).operations.size()==1);
    check(lift_operator_inverses(source,0).outcome==circuit::Outcome::cell_budget);
    check(!operator_components(mirror));
    const auto compiled=compile_slice_program(QuantumCircuit(70).with_operations(mirror));check(compiled.graph.nodes().size()==1);
    auto open=FactorGraph::ket_open(QuantumCircuit(70,x).with_operations(mirror));auto z=FactorContraction(open).with_observations(open.observations({Predicate::subcube((Integer(1)<<70)-1,x)})).contracted().result();near(z,Gate::phase(0,Real(0.23)).matrix()[3]);
    if constexpr(std::numeric_limits<Real>::max_exponent<10000) {
        const Real large=sqrt(std::numeric_limits<Real>::max())/Real(2);
        std::vector<QuantumOperation> balanced;
        for(unsigned i=0;i<4;++i){balanced.emplace_back(WalshDiagonal{{{1,Number(large)}}});balanced.emplace_back(WalshDiagonal{{{2,Number(Real(1)/large)}}});}
        const auto stable=CarrierSlice::operations(boundary(2),balanced);
        check(lower_component_algebra(stable,65536).outcome==circuit::Outcome::non_improving);
        near(SliceReferenceEvaluator::value(stable,0,0),Number(1));
    }
    // A removable disjoint pair must not claim an otherwise generic wide region.
    auto generic=motif(4);const auto extra=GateLibrary::make("ry",{4},{Real(0.21)});
    generic.insert(generic.begin(),extra);generic.emplace_back(extra.adjoint());
    check(cancel_operator_inverses(generic).size()==generic.size()-2);
    check(!recognize_component_algebra(generic,5,{},nullptr));
    // Component joins must reject a four-wire connected block, never split entanglement.
    auto joined=motif(3);joined.emplace_back(Gate::cx(2,3));check(!operator_components(joined));
    std::cout<<"component algebra: periodic powers, all open entries, commuting inverses, guards and 70-wire execution passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
