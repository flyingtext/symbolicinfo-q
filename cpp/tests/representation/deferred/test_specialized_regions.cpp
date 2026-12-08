#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/middle/lowering/structured_rules.hpp"
#include "carrier/contraction/deferred/middle/lifting/structured_rules.hpp"
#include "carrier/contraction/deferred/middle/lowering/quadratic_path.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/representation/deferred/front/specialized_recognition.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/representation/deferred/middle/circuit_structure.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include <complex>
#include <iostream>
#include <source_location>
using namespace carrier;
namespace {
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("specialized check at "+std::to_string(l.line()));}
std::complex<double> number(const Number& n){const auto z=n.complex();return {static_cast<double>(z.real),static_cast<double>(z.imag)};}
void near(const Number& a,const Number& b){check(std::abs(number(a)-number(b))<8e-5);}
SliceBoundary boundary(unsigned n){SliceBoundary b;for(unsigned q=0;q<n;++q){b.inputs.push_back({Integer(q),Integer(q)});b.outputs.push_back({Integer(q+n),Integer(q)});}return b;}
void equivalent(const CarrierSlice& a,const CarrierSlice& b,unsigned n){check(a.boundary()==b.boundary());for(unsigned x=0;x<(1u<<n);++x)for(unsigned y=0;y<(1u<<n);++y)near(SliceReferenceEvaluator::value(a,x,y),SliceReferenceEvaluator::value(b,x,y));}
Gate gate(std::string_view name,std::vector<Integer> targets,std::vector<Real> angles={}){return GateLibrary::make(name,std::move(targets),std::move(angles));}
void exercise(const std::vector<QuantumOperation>& ops,unsigned n,std::string_view wanted,circuit::Transform rule) {
    const auto source=CarrierSlice::operations(boundary(n),ops,{},Number(Complex{Real(0.7),Real(0.2)}),{Gate::x(0)},{Integer(1)<<90,{2,5,9},3});
    const auto rewritten=circuit::Registry::rewrite(source,65536);
    check(bool(rewritten.replacement));
    const auto registered=circuit::Registry::rules();
    check(std::any_of(registered.begin(),registered.end(),[&](const auto& entry){return entry.id==wanted && entry.transform==rule;}));
    const auto specific=rule(source,65536);check(bool(specific.replacement));
    equivalent(source,*specific.replacement,n);
    check(rewritten.after<rewritten.before);
    check(rewritten.replacement->origin().revision==source.origin().revision);check(rewritten.replacement->origin().layer==source.origin().layer);
    equivalent(source,*rewritten.replacement,n);
    const auto disabled=CarrierSlice::operations(boundary(n),ops,{optimization::Policy{}.with("0076",false)});
    check(!rule(disabled,65536).replacement);check(rule(source,0).outcome==circuit::Outcome::cell_budget);
    auto circuit=QuantumCircuit(Integer(n)).with_operations(ops);
    auto compiled=compile_slice_program(circuit);
    auto reference=CarrierSlice::operations(boundary(n),ops);
    equivalent(reference,CarrierSlice::composite(compiled.graph),n);
    // Keep coherence between sectors and preserve global phases on the ket path.
    auto ket=FactorGraph::ket_open(circuit);FactorContraction k(ket);
    for(unsigned out=0;out<(1u<<n);++out) {
        const auto expected=SliceReferenceEvaluator::value(reference,0,out);
        near(k.with_observations(ket.observations({Predicate::subcube((Integer(1)<<n)-1,out)})).contracted().result(),expected);
    }
    auto born=FactorGraph::born(circuit,{Predicate::subcube(1,0)});Number probability=0;
    for(unsigned out=0;out<(1u<<n);out+=2){const auto a=SliceReferenceEvaluator::value(reference,0,out);probability=probability+a*conjugate(a);}
    near(FactorContraction(born).contracted().result(),probability);
}
}
int main(){try {
    exercise({gate("ch",{0,1}),gate("ch",{0,2}),gate("ch",{0,1}),Gate::h(1),gate("ch",{0,2}),Gate::phase(0,Real(0.3))},3,"shared-control-lowering",lower_shared_control);
    exercise({Gate::cx(0,1),Gate::cx(1,2),Gate::swap(2,3),Gate::x(0),Gate::x(0),Gate::swap(2,3),Gate::cx(1,2),Gate::cx(0,1)},4,"affine-permutation-lowering",lower_affine_permutation);
    exercise({Gate::x(0),Gate::h(0),Gate::z(1),Gate::cx(0,1),Gate::y(2),Gate::h(0),Gate::h(0),Gate::y(2),Gate::z(1)},3,"quadratic-path-lowering",lower_quadratic_path);
    exercise({gate("rx",{0},{Real(0.31)}),gate("rxx",{0,1},{Real(0.42)}),gate("rx",{0},{Real(0.17)}),gate("rxx",{0,1},{Real(0.28)})},2,"commuting-pauli-lifting",lift_commuting_pauli);
    exercise({Gate::cx(0,1),Gate::cx(1,2),Gate::cx(2,3),gate("rz",{3},{Real(0.31)}),Gate::cx(2,3),Gate::cx(1,2),Gate::cx(0,1)},4,"conjugation-shell-lifting",lift_conjugation_shell);
    std::vector<QuantumOperation> conserved;
    for(unsigned i=0;i<18;++i)conserved.emplace_back(gate("xx_plus_yy",{Integer(i%3),Integer(i%3+1)},{Real(0.21),Real(0.14)}));
    exercise(conserved,4,"conserved-sector-lifting",lift_conserved_sector);
    std::vector<QuantumOperation> affine{Gate::cx(0,1),Gate::cx(1,2),Gate::cx(2,3)};
    for(unsigned i=0;i<6;++i){affine.emplace_back(Gate::x(0));affine.emplace_back(Gate::x(0));}
    exercise(affine,4,"affine-permutation-lowering",lower_affine_permutation);
    std::vector<QuantumOperation> parity_only;
    for(unsigned i=0;i<8;++i){parity_only.emplace_back(gate("rxx",{0,1},{Real(0.21)}));parity_only.emplace_back(gate("ryy",{1,2},{Real(0.17)}));parity_only.emplace_back(gate("rzz",{2,3},{Real(0.11)}));}
    exercise(parity_only,4,"conserved-sector-lifting",lift_conserved_sector);
    // Internal GF(2) masks cross the native integer width without enumerating states.
    std::vector<QuantumOperation> wide_affine;
    for(unsigned q=0;q<69;++q)wide_affine.emplace_back(Gate::cx(Integer(q),Integer(q+1)));
    for(unsigned q=69;q-->0;)wide_affine.emplace_back(Gate::cx(Integer(q),Integer(q+1)));
    auto wa=lower_affine_permutation(CarrierSlice::operations(boundary(70),wide_affine),4096);
    check(wa.replacement.has_value());
    const auto& wf=std::get<FactorizedSlicePayload>(wa.replacement->payload()).factors;
    check(wf.size()==70);for(const auto& f:wf)check(f.entries==std::map<Integer,Number>({{0,1},{3,1}}));
    std::vector<QuantumOperation> repeated_rotation(128,gate("ry",{0},{Real(0.37)}));
    exercise(repeated_rotation,1,"commuting-pauli-lifting",lift_commuting_pauli);
    // Exhaustive two-wire Pauli conjugation checks, including Y signs and reversed control.
    const std::vector<Gate> cliffords{Gate::h(0),gate("s",{0}),gate("sdg",{0}),Gate::x(0),Gate::y(0),Gate::z(0),Gate::cx(0,1),Gate::cx(1,0),gate("cz",{0,1}),Gate::swap(0,1)};
    for(const auto& g:cliffords)for(unsigned xm=0;xm<4;++xm)for(unsigned zm=0;zm<4;++zm)if(xm||zm) {
        std::vector<Number> matrix(16);const auto phase=structure::imaginary_power(structure::weight_mod4(Integer(xm&zm)));
        for(unsigned x=0;x<4;++x)matrix[(x^xm)*4+x]=phase*Number(structure::parity(Integer(x&zm))?-1:1);
        auto source=CarrierSlice::operations(boundary(2),{g,Gate({0,1},matrix),g.adjoint()});
        auto result=lift_conjugation_shell(source,65536);check(result.replacement.has_value());equivalent(source,*result.replacement,2);
    }
    // Anticommuting axes, incomplete inverse shells and non-conserving gates are declined.
    auto anti=CarrierSlice::operations(boundary(1),{gate("rx",{0},{Real(0.2)}),gate("ry",{0},{Real(0.3)})});
    check(!lift_commuting_pauli(anti,65536).replacement);
    auto open=CarrierSlice::operations(boundary(1),{Gate::h(0),gate("rz",{0},{Real(0.3)}),Gate::x(0)});
    check(!lift_conjugation_shell(open,65536).replacement);
    check(!lift_conserved_sector(CarrierSlice::operations(boundary(1),{Gate::h(0),Gate::x(0),Gate::h(0)}),65536).replacement);
    // A control-basis change is a boundary, not permission to share the control bond.
    std::vector<QuantumOperation> blocked{gate("ch",{0,1}),Gate::h(0),gate("ch",{0,2})};std::size_t scanned=0;
    check(!recognize_shared_control(blocked,3,{},&scanned));
    // Global phase is not discarded by the signed frame.
    auto imaginary=CarrierSlice::operations(boundary(1),{Gate::x(0),Gate::y(0),Gate::z(0)});
    auto frame=lift_clifford_frame(imaginary,32);check(frame.replacement.has_value());near(SliceReferenceEvaluator::value(*frame.replacement,0,0),Number(Complex{0,-1}));
    // Actual high physical bits stay outside matrix addressing and XOR state masks use Integer.
    auto high=QuantumCircuit(131).with_operations({gate("ch",{129,0}),gate("ch",{129,130}),gate("ch",{129,0}),gate("ch",{129,130})});
    auto program=compile_slice_program(high);bool found=false;
    for(const auto& node:program.graph.nodes())if(node.slice.boundary().inputs.size()==3) {
        const auto& ports=node.slice.boundary().inputs;
        std::set<Integer> wires;for(const auto& port:ports)if(port.wire)wires.insert(*port.wire);
        if(wires!=std::set<Integer>{0,129,130})continue;
        found=true;
        // A calibrated selector may choose a compact Factor instead of the
        // factorized candidate. Check the open operator and high-wire binding,
        // not one particular winning representation.
        for(unsigned x=0;x<8;++x)for(unsigned y=0;y<8;++y)
            near(SliceReferenceEvaluator::value(node.slice,x,y),Number(x==y?1:0));
    }
    check(found);
    // New candidates cannot consume across explicit user layer barriers.
    auto layered=QuantumCircuit(2).with_operations({Gate::x(0),Gate::cx(0,1),Gate::cx(0,1),Gate::x(0)}).with_layer_ends({2,4});
    auto lp=compile_slice_program(layered);
    for(const auto& node:lp.graph.nodes())for(const auto& index:node.slice.origin().operations)check(*node.slice.origin().layer==Integer(detail::index(index)/2));
    std::cout<<"six specialized families: open operators, phase, budgets, sectors and bindings passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
