#include "carrier/contraction/deferred/middle/lowering/boolean_phase.hpp"
#include "carrier/contraction/deferred/middle/lifting/structured_rules.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/representation/deferred/front/boolean_phase.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/representation/deferred/front/specialized_recognition.hpp"
#include <complex>
#include <iostream>
#include <source_location>
using namespace carrier;
namespace {
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("boolean phase check at "+std::to_string(l.line()));}
void near(const Number& a,const Number& b) {
    const auto x=a.complex(),y=b.complex();
    check(std::hypot(double(x.real-y.real),double(x.imag-y.imag))<9e-5);
}
SliceBoundary boundary(std::size_t n) {
    SliceBoundary b;for(std::size_t q=0;q<n;++q){b.inputs.push_back({Integer(q)+100,Integer(q)});b.outputs.push_back({Integer(q+n)+100,Integer(q)});}return b;
}
Gate gate(std::string_view name,std::vector<Integer> q,std::vector<Real> angles={}){return GateLibrary::make(name,std::move(q),std::move(angles));}
std::vector<Number> reference_matrix(const CarrierSlice& s) {
    const auto n=std::size_t(1)<<s.boundary().inputs.size();std::vector<Number> matrix(n*n);
    for(std::size_t x=0;x<n;++x)for(std::size_t y=0;y<n;++y)matrix[y*n+x]=SliceReferenceEvaluator::value(s,Integer(x),Integer(y));
    return matrix;
}
void equivalent(const CarrierSlice& a,const CarrierSlice& b) {
    check(a.boundary()==b.boundary());check(a.context()==b.context());check(a.origin().revision==b.origin().revision);
    const auto x=local_slice_matrix(a,1<<20),y=reference_matrix(b);check(x.size()==y.size());
    for(std::size_t i=0;i<x.size();++i)near(x[i],y[i]);
}
void exercise(const std::vector<QuantumOperation>& ops,std::size_t n) {
    const auto source=CarrierSlice::operations(boundary(n),ops,{},Number(Complex{Real(0.7),Real(0.2)}),{Gate::x(0)},{Integer(1)<<90,{2,4,7},3});
    const auto result=lower_boolean_phase(source,65536);
    check(result.replacement.has_value());check(result.after<result.before);equivalent(source,*result.replacement);
    check(result.replacement->origin().operations==source.origin().operations);
    check(result.replacement->origin().layer==source.origin().layer);
    check(lower_boolean_phase(source,0).outcome==circuit::Outcome::cell_budget);
    const auto disabled=CarrierSlice::operations(boundary(n),ops,{optimization::Policy{}.with("0076",false)});
    check(!lower_boolean_phase(disabled,65536).replacement);
    const auto plain=CarrierSlice::operations(boundary(n),ops);const auto matrix=local_slice_matrix(plain,1<<20);
    auto circuit=QuantumCircuit(Integer(n)).with_operations(ops);
    auto compiled=compile_slice_program(circuit);
    // Front/Middle result uses different port IDs; compare matrices, not boundary IDs.
    auto actual=reference_matrix(CarrierSlice::composite(compiled.graph));
    for(std::size_t i=0;i<matrix.size();++i)near(matrix[i],actual[i]);
    for(std::size_t input=0;input<(std::size_t(1)<<n);++input) {
        auto graph=FactorGraph::ket_open(QuantumCircuit(Integer(n),Integer(input)).with_operations(ops));
        FactorContraction contraction(graph);
        for(std::size_t y=0;y<(std::size_t(1)<<n);++y)
            near(contraction.with_observations(graph.observations({Predicate::subcube((Integer(1)<<n)-1,Integer(y))})).contracted().result(),matrix[y*(std::size_t(1)<<n)+input]);
    }
    Number expected=0;for(std::size_t y=0;y<(std::size_t(1)<<n);y+=2)expected=expected+matrix[y*(std::size_t(1)<<n)]*conjugate(matrix[y*(std::size_t(1)<<n)]);
    near(FactorContraction(FactorGraph::born(circuit,{Predicate::subcube(1,0)})).contracted().result(),expected);
}
}
int main(){try {
    PhasePolynomial phase;phase.angles={{0,Real(0.13)},{3,Real(0.21)}};
    phase.exact_angles={{7,SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/7)}};
    // Affine offsets change the sign of parity phases; the final affine map stays open.
    exercise({Gate::cx(0,1),Gate::x(1),phase,Gate::swap(0,2),phase,Gate::cx(2,1),Gate::x(1),Gate::cx(2,1)},3);
    const auto ccx=Gate::controlled(0,Gate::controlled(1,Gate::x(2)));
    // Nonlinear compute-phase-uncompute shares one predicate, retaining every input.
    exercise({ccx,Gate::phase(2,Real(0.31)),ccx,ccx,Gate::phase(2,Real(0.17)),ccx},3);
    // Dependent nonlinear predicates are represented as a DAG and shared on uncompute.
    const auto ccx_other=Gate::controlled(2,Gate::controlled(0,Gate::x(1)));
    exercise({ccx,ccx_other,Gate::phase(1,Real(0.27)),ccx_other,ccx,ccx,ccx_other,Gate::phase(1,Real(0.16)),ccx_other,ccx},3);
    // Different reversible truth tables, including affine parity and a negative control.
    for(unsigned truth:{6u,7u,8u,9u,11u}) {
        std::vector<Number> m(64);
        for(unsigned x=0;x<8;++x)m[(x^(((truth>>(x&3))&1)<<2))*8+x]=1;
        const Gate update({2,0,1},m);
        exercise({update,Gate::phase(1,Real(0.27)),update,update,Gate::phase(1,Real(0.16)),update},3);
    }
    // A nonzero control pattern and target order are structural, not gate-name assumptions.
    exercise({Gate::x(0),ccx,Gate::phase(2,Real(0.31)),ccx,Gate::x(0),Gate::x(0),ccx,Gate::phase(2,Real(0.17)),ccx,Gate::x(0)},3);
    // Exact inverse nonlinear updates disappear before any truth-table factors are emitted.
    auto inverse=CarrierSlice::operations(boundary(3),{ccx,ccx,ccx,ccx});
    auto reduced=lower_boolean_phase(inverse,128);check(reduced.replacement.has_value());
    check(std::get<FactorizedSlicePayload>(reduced.replacement->payload()).factors.size()==3);equivalent(inverse,*reduced.replacement);
    // A conditional phase table retains target ordering and complex weights.
    std::vector<Number> matrix(16);matrix[0]=1;matrix[5]=Number(Complex{0,1});matrix[10]=Number(Complex{0,-1});matrix[15]=Number(-1);
    const Gate diagonal({2,0},matrix);
    exercise({Gate::cx(0,1),diagonal,diagonal,Gate::cx(0,1),Gate::x(2),diagonal,diagonal,Gate::x(2)},3);
    // Multi-operation center; the RX/RZ ordering must not be sorted as commuting.
    std::vector<QuantumOperation> shell{Gate::cx(0,1),Gate::h(1),gate("rz",{1},{Real(0.23)}),gate("rx",{1},{Real(0.31)}),gate("rz",{1},{Real(-0.11)}),Gate::h(1),Gate::cx(0,1)};
    auto source=CarrierSlice::operations(boundary(2),shell,{},Number(Complex{0,1}),{Gate::x(0)},{9,{0,1,2},4});
    auto result=lift_conjugation_shell(source,65536);check(result.replacement.has_value());equivalent(source,*result.replacement);
    std::size_t scanned=0;auto recognized=recognize_conjugation_shell(shell,2,{},&scanned);check(recognized && recognized->consumed==shell.size());
    shell.insert(shell.begin()+3,gate("rz",{1},{Real(0.12)}));
    source=CarrierSlice::operations(boundary(2),shell);result=lift_conjugation_shell(source,65536);check(result.replacement.has_value());equivalent(source,*result.replacement);
    check(lift_conjugation_shell(source,0).outcome==circuit::Outcome::cell_budget);
    // >64-bit masks: one shared parity, not a full 2^70 table.
    std::vector<QuantumOperation> wide;
    for(unsigned q=0;q<69;++q)wide.emplace_back(Gate::cx(Integer(q),Integer(q+1)));
    wide.emplace_back(Gate::phase(69,Real(0.31)));
    for(unsigned q=69;q-->0;)wide.emplace_back(Gate::cx(Integer(q),Integer(q+1)));
    auto large=lower_boolean_phase(CarrierSlice::operations(boundary(70),wide),4096);check(large.replacement.has_value());
    const auto& factors=std::get<FactorizedSlicePayload>(large.replacement->payload()).factors;
    check(factors.size()==140);std::size_t entries=0;for(const auto& f:factors)entries+=f.entries.size();check(entries==418);
    // Numeric accumulation overflow declines the optimization, preserving the original.
    PhasePolynomial huge;huge.angles={{1,std::numeric_limits<Real>::max()/2}};
    const auto overflow=CarrierSlice::operations(boundary(1),{huge,huge});
    check(lower_boolean_phase(overflow,1024).outcome==circuit::Outcome::non_improving);
    // Unsupported mixing and an interrupted inverse shell remain untouched by these rules.
    check(!lower_boolean_phase(CarrierSlice::operations(boundary(1),{Gate::h(0),Gate::phase(0,Real(0.3))}),1024).replacement);
    auto broken=shell;broken.back()=Gate::x(0);check(!lift_conjugation_shell(CarrierSlice::operations(boundary(2),broken),1024).replacement);
    auto layered=QuantumCircuit(3).with_operations({ccx,Gate::phase(2,Real(0.3)),ccx,ccx,Gate::phase(2,Real(0.2)),ccx}).with_layer_ends({3,6});
    const auto layered_program=compile_slice_program(layered);
    for(const auto& node:layered_program.graph.nodes())for(const auto& index:node.slice.origin().operations)check(*node.slice.origin().layer==Integer(detail::index(index)/3));
    auto prepared=CircuitSliceFront::prepare(layered);
    SliceOptimizer paused(prepared.graph);
    check(!paused.resume({100,0}).complete);
    check(paused.resume({100,65536}).complete);
    const auto resumed=reference_matrix(CarrierSlice::composite(paused.graph()));
    const auto uninterrupted=reference_matrix(CarrierSlice::composite(layered_program.graph));
    for(std::size_t i=0;i<resumed.size();++i)near(resumed[i],uninterrupted[i]);
    bool front_used=false,middle_used=false;
    for(const auto& stat:circuit::Registry::statistics()) {
        if(stat.id=="boolean-phase-recognition")front_used=stat.applied>0;
        if(stat.id=="boolean-phase-lowering")middle_used=stat.applied>0;
    }
    check(front_used && middle_used);
    std::cout<<"Boolean phase networks and multi-operation conjugation passed; 70 wires use "<<entries<<" stored entries\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
