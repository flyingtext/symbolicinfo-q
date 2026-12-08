#include "carrier/contraction/deferred/middle/survey_optimization.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "../../examples/support/random_ensemble.hpp"
#include <iostream>
#include <source_location>
using namespace carrier;
void check(bool ok,std::source_location at=std::source_location::current()) {
    if(!ok)throw std::runtime_error("survey optimization check "+std::to_string(at.line()));
}
void near(const Number& a,const Number& b) {
    const auto z=(a-b).complex();check(abs(z.real)<Real(0.00004) && abs(z.imag)<Real(0.00004));
}
SliceBoundary boundary(unsigned width,Integer start=0) {
    SliceBoundary b;for(unsigned q=0;q<width;++q){b.inputs.push_back({start+q,Integer(q)});b.outputs.push_back({start+width+q,Integer(q)});}return b;
}
optimization::Policy only(std::string_view id) {
    auto p=optimization::Policy{}.with("0182",false).with("0183",false).with("0184",false);
    return id.empty()?p:p.with(id,true);
}
SliceGraph graph(unsigned width,const std::vector<std::vector<QuantumOperation>>& words,optimization::Policy p,bool fence=false,Number scale=1) {
    // Semantic variable names deliberately exceed machine words.
    const Integer start=Integer(1)<<80;
    std::vector<SliceNode> nodes;
    for(std::size_t i=0;i<words.size();++i)nodes.push_back({Integer(i),CarrierSlice::operations(boundary(width,start+Integer(i)*width),words[i],{p},i?Number(1):scale,{},SliceOrigin{17,{Integer(i)},Integer(fence?i:0)}),i?std::vector<Integer>{Integer(i-1)}:std::vector<Integer>{}});
    auto b=boundary(width,start);b.outputs=nodes.back().slice.boundary().outputs;
    return SliceGraph(b,std::move(nodes),{p});
}
void equivalent(const CarrierSlice& a,const CarrierSlice& b) {
    check(a.boundary()==b.boundary());const auto n=1u<<a.boundary().inputs.size();
    for(unsigned x=0;x<n;++x)for(unsigned y=0;y<n;++y)near(SliceReferenceEvaluator::value(a,x,y),SliceReferenceEvaluator::value(b,x,y));
}
int main(){try {
    const Number phase(Complex{0,1});
    const ControlledGate cx({0},Gate::x(1),Integer(0));
    const std::vector<QuantumOperation> separated{cx,Gate::h(2),Gate::z(3),cx};
    auto g=graph(4,{{separated[0]},{separated[1]},{separated[2]},{separated[3]}},only("0182"),false,phase);
    auto r=optimization::optimize_survey_region(g,0,65536);
    check(r.count==4 && r.rewrite.replacement.has_value());
    check(std::get<OperationSlicePayload>(r.rewrite.replacement->payload()).operations.size()==2);
    check(r.rewrite.replacement->origin().revision==17 && r.rewrite.replacement->origin().operations.size()==4);
    equivalent(CarrierSlice::operations(g.boundary(),separated,g.context(),phase),*r.rewrite.replacement);
    auto off=graph(4,{{separated[0]},{separated[1]},{separated[2]},{separated[3]}},only(""));
    check(!optimization::optimize_survey_region(off,0,65536).rewrite.replacement);
    auto fenced=graph(4,{{separated[0]},{separated[1]},{separated[2]},{separated[3]}},only("0182"),true);
    check(!optimization::optimize_survey_region(fenced,0,65536).rewrite.replacement);
    check(optimization::optimize_survey_region(g,0,0).rewrite.outcome==circuit::Outcome::cell_budget);
    check(g.nodes().size()==4); // Immutable source and retry.
    SliceOptimizer optimizer(g);auto paused=optimizer.resume({0,65536});check(paused.attempts==0);
    auto cancelled=optimizer.resume({100,65536},[]{return true;});check(cancelled.cancelled);
    auto done=optimizer.resume({100,65536});check(done.replacements>0 && done.complete);
    equivalent(CarrierSlice::operations(g.boundary(),separated,g.context(),phase),CarrierSlice::composite(optimizer.graph()));
    SliceOptimizer budgeted(g);
    auto denied=budgeted.resume({100,0});check(denied.replacements==0 && !denied.complete);
    check(budgeted.resume({100,65536}).complete);
    const auto sparse_circuit=QuantumCircuit(3).appended(cx).appended(Gate::h(2)).appended(cx);
    auto sparse= CircuitSliceFront::prepare(sparse_circuit,only("0182"));
    auto remapped=optimization::optimize_survey_region(sparse.graph,0,65536);
    check(remapped.count==3 && remapped.rewrite.replacement.has_value());
    equivalent(CarrierSlice::operations(sparse.graph.boundary(),sparse_circuit.operations(),sparse.graph.context()),CarrierSlice::composite(sparse.graph.replaced(0,remapped.count,*remapped.rewrite.replacement)));
    // Production binding, not only the reference evaluator: this graph retains
    // a composite whose cut output order differs from its canonical child.
    const auto executable=compile_slice_program(sparse_circuit,only("0182"));
    bool composite=false;
    for(const auto& node:executable.graph.nodes())composite|=std::holds_alternative<std::shared_ptr<const SliceGraph>>(node.slice.payload());
    check(composite);
    for(unsigned input=0;input<8;++input) {
        const auto circuit=QuantumCircuit(3,input).appended_many(sparse_circuit.operations()).appended(Gate::phase(2,Real(0.37))).appended(Gate({}, {phase}));
        auto reference=CarrierSlice::operations(boundary(3),circuit.operations());
        AmplitudePlan public_plan(circuit,only("0182"));
        for(unsigned output=0;output<8;++output) {
            const auto expected=SliceReferenceEvaluator::value(reference,input,output);
            near(FactorContraction(FactorGraph::ket(circuit,output,only("0182"))).contracted().result(),expected);
            near(public_plan.evaluate(output),expected);
            const auto probability=expected*conjugate(expected);
            near(Number(FactorContraction::mass(circuit,{Predicate::subcube(7,output)},only("0182"))),probability);
        }
    }
    optimization::SurveyWork work{65536};
    const std::vector<QuantumOperation> blocked{Gate::x(0),Gate::h(0),Gate::x(0)};
    check(optimization::DependencyRegions::execute(blocked,work)==blocked);
    const std::vector<QuantumOperation> wide{ControlledGate({Integer(130)},Gate::x(129)),Gate::h(1),ControlledGate({Integer(130)},Gate::x(129))};
    check(optimization::DependencyRegions::execute(wide,work)==std::vector<QuantumOperation>{Gate::h(1)});
    const std::vector<QuantumOperation> expansion{Gate::cx(0,1),Gate::swap(0,1),Gate::cx(0,1)};
    auto search=graph(2,{expansion},only("0183"),false,phase);
    auto searched=optimization::optimize_survey_region(search,0,65536);
    check(searched.rewrite.replacement.has_value());
    check(std::get<OperationSlicePayload>(searched.rewrite.replacement->payload()).operations==std::vector<QuantumOperation>{Gate::cx(1,0)});
    equivalent(search.nodes().front().slice,*searched.rewrite.replacement);
    optimization::SurveyWork tiny{0};check(optimization::BoundedRewriteSearch::execute(expansion,tiny,{})==expansion && tiny.exhausted);
    // A fixed exact catalogue replaces a CNOT conjugation by two independent Xs.
    const std::vector<QuantumOperation> conjugation{Gate::cx(0,1),Gate::x(0),Gate::cx(0,1)};
    auto templ=graph(2,{conjugation},only("0184"),false,phase);
    auto synthesized=optimization::optimize_survey_region(templ,0,65536);
    check(synthesized.rewrite.replacement.has_value());
    check(std::get<OperationSlicePayload>(synthesized.rewrite.replacement->payload()).operations.size()==2);
    equivalent(templ.nodes().front().slice,*synthesized.rewrite.replacement);
    // -I must stay -I; catalogue matching cannot discard a global phase.
    auto minus=CarrierSlice::operations(boundary(1),{Gate::x(0),Gate::z(0),Gate::x(0),Gate::z(0)});
    optimization::SurveyWork exact_work{65536};
    if(auto candidate=optimization::ExactLocalTemplates::execute(minus,exact_work))equivalent(minus,*candidate);
    // Near a template is not a template.
    auto rotated=CarrierSlice::operations(boundary(1),{Gate::phase(0,Real(0.0001)),Gate::x(0),Gate::x(0)});
    optimization::SurveyWork rotation_work{65536};check(!optimization::ExactLocalTemplates::execute(rotated,rotation_work));
    // Deterministic varied monomial words validate every accepted catalogue hit.
    const std::vector<Gate> alphabet{Gate::x(0),Gate::y(1),Gate::z(0),Gate::cx(0,1),Gate::cx(1,0),Gate::swap(0,1)};
    unsigned hits=0;
    for(unsigned seed=0;seed<36;++seed) {
        std::vector<QuantumOperation> word;unsigned state=seed+1;
        for(unsigned j=0;j<5;++j){state=state*1664525u+1013904223u;word.emplace_back(alphabet[(state>>16)%alphabet.size()]);}
        auto s=CarrierSlice::operations(boundary(2),word,{},phase);
        optimization::SurveyWork allowance{65536};
        if(auto candidate=optimization::ExactLocalTemplates::execute(s,allowance)){equivalent(s,*candidate);++hits;}
    }
    check(hits>0);
    // Public compilation and ket/bra consumers see the same operator for ON/OFF.
    for(unsigned input=0;input<4;++input) {
        auto circuit=QuantumCircuit(2,input).appended_many(expansion).appended_many(conjugation);
        AmplitudePlan on(circuit),baseline(circuit,only(""));
        for(unsigned output=0;output<4;++output)near(on.evaluate(output),baseline.evaluate(output));
    }
    // User reproducer: prepare all 50 wires/750 gates through the real session
    // and bind ket/bra without attempting an exponential full amplitude query.
    auto random_session=Carrier::quantum(50).session();
    for(const auto& gate:demo::random_ensemble(50,10,42,1))random_session.gate(gate.name,gate.targets,gate.angles);
    const auto random_snapshot=random_session.compile();
    const auto random_program=compile_slice_program(random_snapshot.circuit(),random_snapshot.optimizations());
    bool random_composite=false;
    for(const auto& node:random_program.graph.nodes())random_composite|=std::holds_alternative<std::shared_ptr<const SliceGraph>>(node.slice.payload());
    check(random_composite);
    const auto random_ket=FactorGraph::ket_open(random_snapshot.circuit(),random_snapshot.optimizations());
    const auto random_born=FactorGraph::born_open(random_snapshot.circuit(),{},random_snapshot.optimizations());
    check(random_ket.outputs().size()==50 && !random_ket.factors().empty());
    check(random_born.outputs().size()==50 && !random_born.factors().empty());
    std::cout<<"survey optimization tests passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
