#include "carrier/contraction/deferred/middle/lowering/boundary_phase.hpp"
#include "carrier/representation/deferred/front/boundary_phase.hpp"
#include "structure_test_support.hpp"
std::vector<QuantumOperation> fourier(unsigned n,bool swaps,bool inverse,bool deferred=false){
    std::vector<QuantumOperation> ops;
    for(unsigned q=n;q-->0;){ops.emplace_back(Gate::h(q));for(unsigned j=q;j-->0;){
        const Real angle=acos(Real(-1))/Real(Integer(1)<<(q-j));
        if(deferred)ops.push_back(GateLibrary::deferred("cp",{Integer(j),Integer(q)},{angle}));else ops.emplace_back(Gate::controlled(j,Gate::phase(q,angle)));
    }}
    if(swaps)for(unsigned q=0;q<n/2;++q)ops.emplace_back(Gate::swap(q,n-1-q));
    if(inverse){std::reverse(ops.begin(),ops.end());for(auto& op:ops){if(auto* g=std::get_if<Gate>(&op))op=g->adjoint();else for(auto& [mask,a]:std::get<PhasePolynomial>(op).angles)a=-a;}}
    return ops;
}
int main(){try{
    for(bool deferred:{false,true})for(bool inverse:{false,true})for(bool swaps:{false,true}){
        const auto ops=fourier(3,swaps,inverse,deferred);auto source=CarrierSlice::operations(boundary(3),ops);auto result=lower_boundary_phase(source,4096);check(result.replacement.has_value());equivalent(source,*result.replacement,3);execution(ops,3,"boundary-phase");
        // Compare the complete DFT, including sign and bit order, independently.
        if(swaps)for(unsigned x=0;x<8;++x)for(unsigned y=0;y<8;++y){auto expected=std::polar(1/std::sqrt(8.0),(inverse?-1:1)*2*std::acos(-1.0)*x*y/8);check(std::abs(value(SliceReferenceEvaluator::value(*result.replacement,x,y))-expected)<2e-4);}
    }
    std::vector<QuantumOperation> interleaved{Gate::h(0),Gate::swap(0,1),Gate::h(0),Gate::h(2),Gate::controlled(0,Gate::phase(1,Real(0.213))),Gate::swap(0,2)};
    auto interleaved_source=CarrierSlice::operations(boundary(3),interleaved);auto interleaved_result=lower_boundary_phase(interleaved_source,4096);check(interleaved_result.replacement.has_value());equivalent(interleaved_source,*interleaved_result.replacement,3);
    bool invalid=false;try{BoundaryPhaseSlicePayload bad;bad.binary.emplace(std::make_pair(Integer(0),Integer(1)),Number(-1));(void)CarrierSlice::boundary_phase(boundary(1),bad);}catch(const std::invalid_argument&){invalid=true;}check(invalid);
    std::mt19937 rng(376);
    for(unsigned trial=0;trial<30;++trial){
        std::vector<QuantumOperation> ops;std::vector<unsigned> wires{0,1,2};std::shuffle(wires.begin(),wires.end(),rng);
        for(unsigned q:wires){ops.emplace_back(Gate::phase(q,Real(0.013*(trial+1))));ops.emplace_back(Gate::h(q));ops.emplace_back(Gate::controlled(q,Gate::phase((q+1)%3,Real(0.173))));}
        ops.emplace_back(Gate::swap(0,2));ops.emplace_back(Gate::phase(1,Real(-0.251)));
        auto source=CarrierSlice::operations(boundary(3),ops,{},Number(Complex{Real(0.7),Real(-0.3)}),{Gate::y(2)},{9,{1,3,5},2,"boundary-phase"});auto result=lower_boundary_phase(source,4096);check(result.replacement.has_value());equivalent(source,*result.replacement,3);
    }
    const auto ops=fourier(3,true,false);const auto source=CarrierSlice::operations(boundary(3),ops);
    scheduling(ops,3);
    check(lower_boundary_phase(source,0).outcome==circuit::Outcome::cell_budget);
    check(!lower_boundary_phase(CarrierSlice::operations(boundary(3),ops,{optimization::Policy{}.with("0076",false)}),4096).replacement);
    auto bad=ops;bad.emplace_back(Gate::h(0));check(!lower_boundary_phase(CarrierSlice::operations(boundary(3),bad),4096).replacement);
    bad=ops;bad.emplace_back(Gate::cx(0,1));check(!lower_boundary_phase(CarrierSlice::operations(boundary(3),bad),4096).replacement);
    PhasePolynomial symbolic;symbolic.exact_angles.emplace(3,SymbolicReal::rational(Rational(1)/7));
    std::vector<QuantumOperation> exact{Gate::h(0),symbolic,Gate::h(1)};
    auto exact_source=CarrierSlice::operations(boundary(2),exact);auto exact_result=lower_boundary_phase(exact_source,4096);check(exact_result.replacement.has_value());equivalent(exact_source,*exact_result.replacement,2);
    auto unsupported=ops;unsupported.emplace_back(PhasePolynomial{{{7,Real(0.1)}}});check(!lower_boundary_phase(CarrierSlice::operations(boundary(3),unsupported),4096).replacement);
    // Wide QFT: all entries have magnitude 2^-35; no state or internal sum table.
    const auto wide=fourier(70,true,false);auto wide_source=CarrierSlice::operations(boundary(70),wide);auto wide_result=lower_boundary_phase(wide_source,20000);check(wide_result.replacement.has_value());
    const auto& p=std::get<BoundaryPhaseSlicePayload>(wide_result.replacement->payload());check(p.binary.size()==70*71/2);check(p.unary.empty());
    const auto z=SliceReferenceEvaluator::value(*wide_result.replacement,Integer(1)<<69,(Integer(1)<<68)+1);check(std::abs(value(z)/std::pow(2.,-35)+std::complex<double>(1,0))<1e-5);
    const auto program=compile_slice_program(QuantumCircuit(70).with_operations(wide));check(program.graph.nodes().size()==1);check(std::holds_alternative<BoundaryPhaseSlicePayload>(program.graph.nodes()[0].slice.payload()));
    std::cout<<"boundary phase: QFT/IQFT, arbitrary phases, open/bra execution and 70 wires passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
