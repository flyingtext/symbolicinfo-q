#include "carrier/representation/deferred/middle/quadratic_path.hpp"
#include "carrier/representation/deferred/front/quadratic_path.hpp"
#include "carrier/contraction/deferred/middle/lowering/quadratic_path.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <complex>
#include <iostream>
#include <random>
#include <source_location>
using namespace carrier;
namespace {
void check(bool b,std::source_location l=std::source_location::current()){if(!b)throw std::runtime_error("quadratic path check at "+std::to_string(l.line()));}
std::complex<double> value(const Number& n){const auto z=n.complex();return {double(z.real),double(z.imag)};}
void near(std::complex<double> a,std::complex<double> b){check(std::abs(a-b)<1e-4);}
SliceBoundary boundary(std::size_t n){SliceBoundary b;for(std::size_t q=0;q<n;++q){b.inputs.push_back({Integer(q)+100,Integer(q)});b.outputs.push_back({Integer(q+n)+100,Integer(q)});}return b;}
Gate gate(std::string_view name,std::vector<Integer> wires){return GateLibrary::make(name,std::move(wires));}
std::vector<Gate> generators(unsigned width) {
    std::vector<Gate> result;
    for(unsigned q=0;q<width;++q){result.push_back(Gate::h(q));result.push_back(Gate::x(q));result.push_back(Gate::y(q));result.push_back(Gate::z(q));result.push_back(gate("s",{q}));result.push_back(gate("sdg",{q}));}
    for(unsigned a=0;a<width;++a)for(unsigned b=0;b<width;++b)if(a!=b){result.push_back(Gate::cx(a,b));result.push_back(gate("cz",{a,b}));result.push_back(Gate::swap(a,b));}
    return result;
}
std::complex<double> path_value(const QuadraticPath& p,const Integer& x,const Integer& y) {
    const Integer assignment=Integer(x)|(Integer(y)<<p.input_width);Integer parameters=0;
    for(std::size_t q=0;q<p.pivots.size();++q)if(((assignment>>p.pivots[q])&1)!=0)parameters|=Integer(1)<<q;
    for(std::size_t q=0;q<p.boundary.size();++q)if((structure::parity(parameters&p.boundary[q].mask)!=0)^p.boundary[q].offset^(((assignment>>q)&1)!=0))return 0;
    unsigned phase=p.phase8;
    for(std::size_t q=0;q<p.linear.size();++q)if(((parameters>>q)&1)!=0) {
        phase+=2*p.linear[q];
        for(std::size_t j=q+1;j<p.linear.size();++j)if(((p.edges[q]>>j)&1)!=0 && ((parameters>>j)&1)!=0)phase+=4;
    }
    return std::polar(std::pow(2.0,(double(p.input_width)-double(p.linear.size()))/2),double(phase%8)*std::acos(-1.0)/4);
}
void verify(const std::vector<QuantumOperation>& operations,unsigned width,bool bindings=false) {
    const auto source=CarrierSlice::operations(boundary(width),operations);
    const auto matrix=local_slice_matrix(source,65536);
    const auto p=QuadraticPath::compile(operations,width,65536);check(p.linear.size()<=2*width);
    for(unsigned x=0;x<(1u<<width);++x)for(unsigned y=0;y<(1u<<width);++y)near(value(matrix[y*(1u<<width)+x]),path_value(p,x,y));
    auto result=lower_quadratic_path(source,65536);
    if(result.replacement)for(unsigned x=0;x<(1u<<width);++x)for(unsigned y=0;y<(1u<<width);++y)
        near(value(matrix[y*(1u<<width)+x]),value(SliceReferenceEvaluator::value(*result.replacement,x,y)));
    if(!bindings)return;
    check(result.replacement.has_value());check(result.after<result.before);
    const auto circuit=QuantumCircuit(width).with_operations(operations);
    const auto program=compile_slice_program(circuit);
    for(unsigned x=0;x<(1u<<width);++x)for(unsigned y=0;y<(1u<<width);++y)
        near(value(matrix[y*(1u<<width)+x]),value(SliceReferenceEvaluator::value(CarrierSlice::composite(program.graph),x,y)));
    for(unsigned x=0;x<(1u<<width);++x) {
        const auto graph=FactorGraph::ket_open(QuantumCircuit(width,Integer(x)).with_operations(operations));FactorContraction contraction(graph);
        for(unsigned y=0;y<(1u<<width);++y)near(value(matrix[y*(1u<<width)+x]),value(contraction.with_observations(graph.observations({Predicate::subcube((Integer(1)<<width)-1,y)})).contracted().result()));
    }
    Number expected=0;for(unsigned y=0;y<(1u<<width);y+=2)expected=expected+matrix[y*(1u<<width)]*conjugate(matrix[y*(1u<<width)]);
    near(value(expected),value(FactorContraction(FactorGraph::born(circuit,{Predicate::subcube(1,0)})).contracted().result()));
    auto compiled=circuit.compile();auto snapshot=compile_slice_program(compiled);
    for(unsigned y=0;y<(1u<<width);++y)near(value(matrix[y*(1u<<width)]),value(SliceReferenceEvaluator::value(CarrierSlice::composite(snapshot.graph),0,y)));
}
}
int main(){try {
    std::mt19937 rng(374);
    // Independent dense evolution checks all open matrix entries, not just |0>.
    for(unsigned width=1;width<=3;++width) {
        const auto gates=generators(width);
        for(unsigned trial=0;trial<24;++trial) {
            std::vector<QuantumOperation> ops{Gate::h(0)};
            for(unsigned i=0;i<12+trial;++i)ops.emplace_back(gates[rng()%gates.size()]);
            verify(ops,width,trial==0);
        }
    }
    // Eighth-root global phases must survive even when the Clifford map is identity.
    std::vector<QuantumOperation> root;
    for(unsigned i=0;i<3;++i){root.emplace_back(Gate::h(0));root.emplace_back(gate("s",{0}));}
    verify(root,1);const auto root_path=QuadraticPath::compile(root,1,128);check(root_path.phase8==1);
    root.insert(root.end(),{Gate::x(0),Gate::y(0),Gate::z(0)});verify(root,1,true);
    const auto decorated=CarrierSlice::operations(boundary(1),root,{},Number(Complex{Real(0.7),Real(0.2)}),{Gate::h(0)},{Integer(1)<<90,{2,3,9},4});
    auto changed=lower_quadratic_path(decorated,1024);check(changed.replacement.has_value());
    check(changed.replacement->boundary()==decorated.boundary());check(changed.replacement->context()==decorated.context());check(changed.replacement->origin().revision==decorated.origin().revision);check(changed.replacement->origin().operations==decorated.origin().operations);check(changed.replacement->origin().layer==decorated.origin().layer);
    for(unsigned x=0;x<2;++x)for(unsigned y=0;y<2;++y)near(value(SliceReferenceEvaluator::value(decorated,x,y)),value(SliceReferenceEvaluator::value(*changed.replacement,x,y)));
    check(lower_quadratic_path(decorated,0).outcome==circuit::Outcome::cell_budget);
    check(!lower_quadratic_path(CarrierSlice::operations(boundary(1),root,{optimization::Policy{}.with("0076",false)}),1024).replacement);
    auto mixed=root;mixed.emplace_back(Gate::phase(0,Real(0.123)));check(!lower_quadratic_path(CarrierSlice::operations(boundary(1),mixed),1024).replacement);
    // A wide open identity uses O(width) factors despite H-created sum variables.
    std::vector<QuantumOperation> wide;
    for(unsigned q=0;q<70;++q){wide.emplace_back(Gate::h(q));wide.emplace_back(gate("s",{q}));}
    for(unsigned q=0;q<69;++q)wide.emplace_back(Gate::cx(q,q+1));
    const auto forward=wide;
    for(auto it=forward.rbegin();it!=forward.rend();++it)wide.emplace_back(std::get<Gate>(*it).adjoint());
    const auto form=QuadraticPath::compile(wide,70,65536);check(form.linear.size()==70 && form.phase8==0);
    auto identity=lower_quadratic_path(CarrierSlice::operations(boundary(70),wide),65536);check(identity.replacement.has_value());
    const auto& factors=std::get<FactorizedSlicePayload>(identity.replacement->payload()).factors;check(factors.size()==70);
    for(const auto& f:factors)check(f.entries==std::map<Integer,Number>({{0,1},{3,1}}));
    std::size_t scanned=0;auto candidate=recognize_quadratic_path(wide,70,{},&scanned);check(candidate && candidate->consumed==wide.size());
    const auto prepared=CircuitSliceFront::prepare(QuantumCircuit(70).with_operations(wide));check(prepared.graph.nodes().size()==1);
    SliceOptimizer paused(prepared.graph);check(!paused.resume({100,0}).complete);check(paused.resume({100,65536}).complete);
    const auto& optimized=paused.graph().nodes()[0].slice;
    check(optimized.boundary()==prepared.graph.nodes()[0].slice.boundary());
    check(optimized.scale()==Number(1) && optimized.residual().empty());
    if(const auto* operations=std::get_if<OperationSlicePayload>(&optimized.payload())) {
        // A costed inverse cancellation can beat even the linear-size factors.
        check(operations->operations.empty());
    } else {
        const auto& selected=std::get<FactorizedSlicePayload>(optimized.payload()).factors;check(selected.size()==70);
        for(const auto& f:selected)check(f.entries==std::map<Integer,Number>({{0,1},{3,1}}));
    }
    // Wide fanout is an open operator, not a prepared |0> GHZ-state shortcut.
    std::vector<QuantumOperation> fanout{Gate::h(0)};
    for(unsigned q=1;q<70;++q)fanout.emplace_back(Gate::cx(0,q));
    const auto ghz=QuadraticPath::compile(fanout,70,65536);
    auto fanout_result=lower_quadratic_path(CarrierSlice::operations(boundary(70),fanout),65536);check(fanout_result.replacement.has_value());
    const Integer all=(Integer(1)<<70)-1;
    for(const Integer x:std::vector<Integer>{0,1,Integer(1)<<69,(Integer(1)<<69)|3})for(unsigned bit=0;bit<2;++bit) {
        const Integer y=(x&~Integer(1))^(bit?all:Integer(0));
        near(path_value(ghz,x,y),std::complex<double>((bit && (x&1)!=0?-1:1)/std::sqrt(2.0),0));
        near(path_value(ghz,x,Integer(y^2)),std::complex<double>(0,0));
    }
    check(ghz.linear.size()==71);
    const Integer basis=Integer(1)<<69;
    const auto wide_graph=FactorGraph::ket_open(QuantumCircuit(70,basis).with_operations(fanout));
    const FactorContraction wide_contraction(wide_graph);
    for(const Integer output:std::vector<Integer>{basis,Integer(basis^all),Integer(basis^2)}) {
        const auto amplitude=wide_contraction.with_observations(wide_graph.observations({Predicate::subcube(all,output)})).contracted().result();
        near(value(amplitude),path_value(ghz,basis,output));
    }

    auto layers=QuantumCircuit(1).with_operations(root).with_layer_ends({6,root.size()});const auto layered=compile_slice_program(layers);
    for(const auto& node:layered.graph.nodes())for(const auto& i:node.slice.origin().operations)check((i<6)==(*node.slice.origin().layer==0));
    bool front=false,middle=false;for(const auto& stat:circuit::Registry::statistics()){if(stat.id=="quadratic-path-recognition")front=stat.applied>0;if(stat.id=="quadratic-path-lowering")middle=stat.applied>0;}check(front && middle);
    std::cout<<"quadratic paths: random open operators, global phase, bindings and 70-wire identity (140 entries) passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
