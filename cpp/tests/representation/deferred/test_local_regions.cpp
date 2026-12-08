#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/middle/lowering/local_region_rules.hpp"
#include "carrier/contraction/deferred/middle/lifting/local_region_rules.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/representation/deferred/front/local_region_recognition.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <complex>
#include <iostream>
#include <source_location>
using namespace carrier;
namespace {
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("local region check at "+std::to_string(l.line()));}
std::complex<double> number(const Number& n){auto z=n.complex();return {static_cast<double>(z.real),static_cast<double>(z.imag)};}
void close(const Number& a,const Number& b){check(std::abs(number(a)-number(b))<4e-5);}
SliceBoundary boundary(unsigned n){SliceBoundary b;for(unsigned q=0;q<n;++q){b.inputs.push_back({Integer(q),Integer(q)});b.outputs.push_back({Integer(n+q),Integer(q)});}return b;}
void equivalent(const CarrierSlice& a,const CarrierSlice& b,unsigned n){for(unsigned x=0;x<(1u<<n);++x)for(unsigned y=0;y<(1u<<n);++y)close(SliceReferenceEvaluator::value(a,x,y),SliceReferenceEvaluator::value(b,x,y));}
}
int main(){try{
    // Every open matrix element, reversed controls, complex rotations and residual filters.
    for(const auto name:{"cx","cz","cp","rzz"})for(bool reverse:{false,true}) {
        std::vector<Integer> wires=reverse?std::vector<Integer>{1,0}:std::vector<Integer>{0,1};
        auto g=GateLibrary::make(name,wires,(std::string(name)=="cp" || std::string(name)=="rzz")?std::vector<Real>{Real(0.37)}:std::vector<Real>{});
        std::vector<QuantumOperation> ops{GateLibrary::make("ry",{0},{Real(0.21)}),Gate::h(1),g,GateLibrary::make("rx",{0},{Real(-0.17)}),Gate::phase(1,Real(0.11))};
        auto source=CarrierSlice::operations(boundary(2),ops,{},Number(Complex{Real(0.8),Real(0.2)}),{QuantumFilter{Predicate::parity(3)}},{Integer(1)<<90,{4,9,12}});
        auto r=lower_low_rank_pair(source,16);check(bool(r.replacement));check(r.after<r.before);
        check(std::holds_alternative<FactorizedSlicePayload>(r.replacement->payload()));
        check(r.replacement->origin().revision==source.origin().revision);
        equivalent(source,*r.replacement,2);
        check(lower_low_rank_pair(source,0).outcome==circuit::Outcome::cell_budget);
        auto matrix=local_slice_matrix(*r.replacement,64);
        for(unsigned x=0;x<4;++x)for(unsigned y=0;y<4;++y)close(matrix[y*4+x],SliceReferenceEvaluator::value(source,x,y));
    }
    // A non-controlled two-wire operator must not be approximated into rank two.
    auto swap=CarrierSlice::operations(boundary(2),{Gate::h(0),Gate::h(1),Gate::swap(0,1)});
    check(!lower_low_rank_pair(swap,64).replacement);
    // Dependency-aware recognition crosses only disjoint operations and keeps every source index.
    std::vector<QuantumOperation> ops{Gate::h(0),Gate::h(2),Gate::h(1),Gate::cx(0,1),Gate::phase(0,Real(0.4)),Gate::cx(1,2),Gate::h(0)};
    auto c=QuantumCircuit(3).with_operations(ops);
    auto p=CircuitSliceFront::prepare(c);
    check(p.graph.nodes().front().slice.origin().operations==std::vector<Integer>({0,2,3,4,6}));
    std::set<Integer> seen;for(const auto& node:p.graph.nodes())for(const auto& i:node.slice.origin().operations)check(seen.insert(i).second);
    check(seen.size()==ops.size());
    equivalent(CarrierSlice::operations(boundary(3),ops),CarrierSlice::composite(p.graph),3);
    auto original=CarrierSlice::operations(boundary(3),ops);
    auto compiled=compile_slice_program(c);
    equivalent(original,CarrierSlice::composite(compiled.graph),3);
    // Off leaves grouping untouched, including a filter ordering barrier.
    const auto off=optimization::Policy{}.with("0076",false).with("0176",false);
    auto plain=CircuitSliceFront::prepare(c,off);check(plain.graph.nodes().size()==ops.size());
    auto filtered=QuantumCircuit(3).with_operations({Gate::h(0),QuantumFilter{Predicate::parity(7)},Gate::h(1),Gate::cx(0,1)});
    auto fp=CircuitSliceFront::prepare(filtered);check(fp.graph.nodes().front().slice.origin().operations==std::vector<Integer>{0});
    // Diagonal gather skips a disjoint H, but never moves past an H on its own wire.
    PhasePolynomial phase{{{1,Real(0.2)}}};
    std::vector<QuantumOperation> diagonals{phase,Gate::h(2),Gate::phase(0,Real(0.3)),Gate::h(0),phase};
    std::size_t scanned=0;auto match=recognize_diagonal_region(diagonals,3,{},&scanned);
    check(match && match->selected==std::vector<std::size_t>({0,2}));
    auto diagonal=CarrierSlice::operations(boundary(1),{phase,Gate::phase(0,Real(0.3))}, {}, Number(Complex{0,1}),{Gate::x(0)});
    auto dr=lift_diagonal_region(diagonal,4);check(bool(dr.replacement));equivalent(diagonal,*dr.replacement,1);
    // Explicit user layer barriers survive both grouping and repeated contraction.
    auto layered=c.with_layer_ends({2,4,ops.size()});auto lp=compile_slice_program(layered);
    for(const auto& node:lp.graph.nodes())for(const auto& i:node.slice.origin().operations) {
        auto layer=std::upper_bound(layered.layer_ends().begin(),layered.layer_ends().end(),detail::index(i))-layered.layer_ends().begin();
        check(node.slice.origin().layer && *node.slice.origin().layer==Integer(layer));
    }
    // Force a real two-node Middle rewrite and test pause/resume after graph size changes.
    SliceBoundary one;one.inputs={{0,0}};one.outputs={{1,0}};
    auto first=CarrierSlice::operations(one,{Gate::h(0)});
    one.inputs={{1,0}};one.outputs={{2,0}};
    auto second=CarrierSlice::operations(one,{Gate::h(0)});
    SliceBoundary outer;outer.inputs={{0,0}};outer.outputs={{2,0}};
    SliceGraph graph(outer,{{0,first},{1,second,{0}}});
    SliceOptimizer a(graph),b(graph);auto pause=a.resume({1,0});check(!pause.complete);
    check(a.resume({1,4},[]{return true;}).cancelled);
    for(unsigned i=0;!a.complete() && i<20;++i)a.resume({1,4});check(a.complete());
    b.resume({100,4});check(b.complete());check(a.graph().nodes().size()==1);
    equivalent(CarrierSlice::composite(graph),CarrierSlice::composite(a.graph()),1);
    equivalent(CarrierSlice::composite(a.graph()),CarrierSlice::composite(b.graph()),1);
    // End-to-end entangled ket and bra paths, all output assignments, against independent evaluator.
    for(unsigned input=0;input<8;++input) {
        auto raw=QuantumCircuit(3,Integer(input)).with_operations(ops);
        auto ket=FactorGraph::ket_open(raw);FactorContraction evaluator(ket);
        auto reference=CarrierSlice::operations(boundary(3),ops);
        for(unsigned output=0;output<8;++output) {
            const auto expected=SliceReferenceEvaluator::value(reference,input,output);
            auto value=evaluator.with_observations(ket.observations({Predicate::subcube(7,output)})).contracted().result();close(value,expected);
            auto born=FactorGraph::born(raw,{Predicate::subcube(7,output)});
            close(FactorContraction(born).contracted().result(),expected*conjugate(expected));
        }
    }
    // A 130-bit register is never used as the local dense allocation width.
    auto high=QuantumCircuit(131).with_operations({Gate::h(129),Gate::h(130),Gate::cx(129,130)});
    auto hp=compile_slice_program(high);bool factorized=false;
    for(const auto& node:hp.graph.nodes())factorized|=std::holds_alternative<FactorizedSlicePayload>(node.slice.payload());
    check(factorized);
    std::cout<<"local pair, diagonal dependency and bounded-region checks passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
