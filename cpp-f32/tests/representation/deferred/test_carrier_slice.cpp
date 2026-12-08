#include "carrier/representation/deferred/middle/carrier_slice.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/deferred/back/slice_binding.hpp"
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
#include "carrier/contraction/deferred/middle/lifting/phase_slice.hpp"
#include "carrier/representation/deferred/middle/factor_network.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/common/circuit/registry.hpp"
#include <complex>
#include <bit>
#include <iostream>
#include <source_location>
using namespace carrier;
namespace {
void check(bool value, std::source_location where = std::source_location::current()) {
    if (!value) throw std::runtime_error("slice check failed at " + std::to_string(where.line()));
}
template<class F> void rejected(F run) {
    bool failed = false;
    try { run(); } catch (const std::exception&) { failed = true; }
    check(failed);
}
std::complex<double> complex(const Number& value) {
    const auto z = value.complex(); return {static_cast<double>(z.real), static_cast<double>(z.imag)};
}
void close(const Number& actual, std::complex<double> expected) { check(std::abs(complex(actual)-expected) < 3e-5); }
SliceBoundary boundary(std::initializer_list<Integer> in, std::initializer_list<Integer> out) {
    SliceBoundary b;
    for (const auto& id : in) b.inputs.push_back({id});
    for (const auto& id : out) b.outputs.push_back({id});
    return b;
}
void equivalent(const CarrierSlice& a, const CarrierSlice& b, unsigned width, unsigned parameters = 0) {
    check(a.boundary() == b.boundary());
    for (unsigned p = 0; p < (1u<<parameters); ++p)
        for (unsigned x = 0; x < (1u<<width); ++x) for (unsigned y = 0; y < (1u<<width); ++y)
            close(SliceReferenceEvaluator::value(a,x,y,p), complex(SliceReferenceEvaluator::value(b,x,y,p)));
}
}
int main() { try {
    // Sequential composition is checked against the independent H X H = Z identity.
    auto h1 = CarrierSlice::operations(boundary({0},{1}), {Gate::h(0)});
    auto x = CarrierSlice::operations(boundary({1},{2}), {Gate::x(0)});
    auto h2 = CarrierSlice::operations(boundary({2},{3}), {Gate::h(0)});
    SliceGraph graph(boundary({0},{3}), {{10,h1},{20,x,{10}},{30,h2,{20}}});
    auto original = CarrierSlice::composite(graph);
    for (unsigned in = 0; in < 2; ++in) for (unsigned out = 0; out < 2; ++out)
        close(SliceReferenceEvaluator::value(original,in,out), in==out ? (in ? -1.0 : 1.0) : 0.0);
    auto subgraph = graph.region(0,2);
    auto changed = graph.replaced(0,2,CarrierSlice::composite(subgraph));
    check(graph.nodes().size()==3 && changed.nodes().size()==2);
    check(changed.nodes()[1].after == std::vector<Integer>{changed.nodes()[0].id});
    equivalent(original,CarrierSlice::composite(changed),1);
    auto collapsed = changed.replaced(0,2,CarrierSlice::operations(boundary({0},{3}), {Gate::z(0)}));
    equivalent(original,CarrierSlice::composite(collapsed),1);
    // A tensor can use a different storage-axis order while preserving port order.
    Factor z{{3,0},{{0,1},{3,-1}}};
    auto tensor = CarrierSlice::tensor(boundary({0},{3}),z);
    equivalent(original,tensor,1);
    // Failed replacement is atomic; contexts and exact ordered boundaries matter.
    rejected([&]{ (void)graph.replaced(0,2,CarrierSlice::operations(boundary({9},{2}),{})); });
    auto disabled = SliceContext{optimization::Policy{}.with("0176",false)};
    rejected([&]{ (void)graph.replaced(0,2,CarrierSlice::operations(boundary({0},{2}),{},disabled)); });
    rejected([&]{ (void)graph.region(1,std::numeric_limits<std::size_t>::max()); });
    rejected([&]{ (void)graph.region(0,0); });
    equivalent(original,CarrierSlice::composite(graph),1);
    // Missing, duplicate, cyclic and stale dependencies/wires are rejected.
    rejected([&]{ (void)SliceGraph(boundary({0},{3}), {{10,h1,{10}},{20,x},{30,h2}}); });
    rejected([&]{ (void)SliceGraph(boundary({0},{3}), {{10,h1},{10,x},{30,h2}}); });
    rejected([&]{ (void)SliceGraph(boundary({0},{3}), {{10,h1},{20,h2}}); });
    rejected([&]{ (void)SliceGraph(boundary({0},{3}), {{10,h1},{20,h1},{30,h2}}); });
    rejected([&]{ (void)CarrierSlice::operations(boundary({0},{0}),{}); });
    rejected([&]{ (void)CarrierSlice::operations(boundary({0},{1}),{Gate::x(1)}); });
    rejected([&]{ (void)CarrierSlice::tensor(boundary({0},{1}),Factor{{0},{{0,1}}}); });
    auto bad_basis=boundary({0},{1}); bad_basis.inputs[0].dimension=3;
    rejected([&]{ (void)CarrierSlice::operations(bad_basis,{}); });
    // Shared free parameter, disconnected factors and a complex scalar all survive composition.
    auto conditioned_boundary=boundary({0},{1});conditioned_boundary.parameters.push_back({90});
    Factor conditioned{{90,1,0},{{0,1},{6,1},{3,1},{5,1}}}; // y = x xor parameter
    auto conditional=CarrierSlice::tensor(conditioned_boundary,conditioned);
    auto untouched=CarrierSlice::operations(boundary({10},{11}),{});
    auto external=boundary({10,0},{11,1});external.parameters.push_back({90});
    SliceGraph parallel(external,{{100,conditional},{101,untouched,{100}}});
    auto composite=CarrierSlice::composite(parallel,Number(Complex{0,1}));
    for(unsigned p=0;p<2;++p)for(unsigned in=0;in<4;++in)for(unsigned out=0;out<4;++out)
        close(SliceReferenceEvaluator::value(composite,in,out,p),out==(in^(p<<1))?std::complex<double>(0,1):std::complex<double>(0,0));
    // Local semantics are independent of very large variable and physical wire IDs.
    Integer big=Integer(1)<<130;
    auto wide=boundary({big},{big+1});wide.inputs[0].wire=big;wide.outputs[0].wire=big;
    auto wide_x=CarrierSlice::operations(wide,{Gate::x(0)}, {}, 1, {}, {big,{big+2}});
    close(SliceReferenceEvaluator::value(wide_x,0,1),1);
    check(wide_x.origin().revision==big && wide_x.origin().operations[0]==big+2);
    auto origin_nodes=std::vector<SliceNode>{{big,wide_x}};
    SliceGraph wide_graph(wide,origin_nodes);origin_nodes.clear();
    auto wide_replaced=wide_graph.replaced(0,1,wide_x);check(wide_replaced.nodes()[0].id==big+1);
    equivalent(wide_x,CarrierSlice::composite(wide_graph),1);
    // Nonunitary filtering and residual ordering: X followed by projection onto |1>.
    auto residual=CarrierSlice::operations(boundary({0},{1}),{Gate::x(0)}, {}, 2,
        {QuantumFilter{Predicate::subcube(1,1)}});
    close(SliceReferenceEvaluator::value(residual,0,1),2);close(SliceReferenceEvaluator::value(residual,1,0),0);
    WalshDiagonal multiplier{{{0,Number(2)},{1,Number(1)}}};
    auto weighted=CarrierSlice::operations(boundary({0},{1}),{multiplier});
    close(SliceReferenceEvaluator::value(weighted,0,0),3);close(SliceReferenceEvaluator::value(weighted,1,1),1);
    // Actual migrated phase path: every open input/output entry, including open CX.
    std::vector<QuantumOperation> ops;
    for(unsigned i=0;i<4;++i)ops.emplace_back(PhasePolynomial{{{1,Real(0.125)},{3,Real(0.25)}}});
    ops.emplace_back(Gate::cx(0,1));
    auto lowered=PhaseSliceLowering::apply(ops,2);check(bool(lowered));
    auto lifted=PhaseSliceLifting::apply(lowered->slice);
    check(std::holds_alternative<PhaseSlicePayload>(lowered->slice.payload()));
    check(std::holds_alternative<DiagonalSlicePayload>(lifted.payload()));
    equivalent(lowered->slice,lifted,2);
    auto offset = PhaseSliceLowering::apply(ops,2,{},nullptr,big);
    check(offset->slice.origin().operations.front()==big);
    check(PhaseSliceLifting::apply(offset->slice).origin().operations.back()==big+ops.size()-1);
    rejected([&]{ (void)bind_diagonal_slice(lifted,{0,0}); });
    rejected([&]{ (void)bind_diagonal_slice(lifted,{-1,1}); });
    auto binding = bind_diagonal_slice(lifted,{big,big+1});
    check(binding.diagonal.variables==std::vector<Integer>({big,big+1}));
    for(unsigned in=0;in<4;++in)for(unsigned out=0;out<4;++out) {
        unsigned target=in^((in&1)?2:0);
        double angle=0.5*((in&1)?-1:1)+1.0*((std::popcount(in&3)%2)?-1:1);
        close(SliceReferenceEvaluator::value(lifted,in,out),out==target?std::exp(std::complex<double>(0,angle)):0.0);
    }
    // Entangled input crossing the phase slice: compare the complete Bell amplitudes.
    auto bell=CarrierSlice::operations(boundary({10,11},{0,1}),{Gate::h(0),Gate::cx(0,1)});
    // Use the same physical-wire annotations at shared interfaces.
    auto bell_boundary=bell.boundary();
    for(unsigned i=0;i<2;++i)bell_boundary.outputs[i].wire=i;
    bell=CarrierSlice::operations(bell_boundary,{Gate::h(0),Gate::cx(0,1)});
    auto outer=boundary({10,11},{2,3});for(unsigned i=0;i<2;++i)outer.outputs[i].wire=i;
    SliceGraph entangled(outer,{{0,bell},{1,lifted,{0}}});
    for(unsigned out=0;out<4;++out) {
        auto expected=out==0?std::exp(std::complex<double>(0,1.5))/std::sqrt(2.0):
            out==1?std::exp(std::complex<double>(0,0.5))/std::sqrt(2.0):std::complex<double>(0,0);
        close(SliceReferenceEvaluator::value(CarrierSlice::composite(entangled),0,out),expected);
    }
    // Scalar/global phase and immutable snapshot ownership.
    SliceBoundary scalar;
    auto scalar_slice=CarrierSlice::phase(scalar,PhasePolynomial{{{0,Real(0.5)}}}, {}, Number(2));
    equivalent(scalar_slice,PhaseSliceLifting::apply(scalar_slice),0);
    close(SliceReferenceEvaluator::value(scalar_slice,0,0),2.0*std::exp(std::complex<double>(0,0.5)));
    rejected([&]{ (void)SliceReferenceEvaluator::value(original,0,0,0,{0,16,8}); });
    rejected([&]{ (void)SliceReferenceEvaluator::value(original,0,0,0,{10000,1,8}); });
    rejected([&]{ (void)SliceReferenceEvaluator::value(original,0,0,0,{10000,16,1}); });
    rejected([&]{ (void)SliceReferenceEvaluator::value(original,2,0); });

    // Whole-circuit Front includes fallback gates, idle wires and layer barriers.
    auto full=QuantumCircuit(3).appended(Gate::h(0)).appended_many(ops).end_layer().appended(Gate::x(1));
    auto prepared=CircuitSliceFront::prepare(full,optimization::Policy{}.with("0076",false),big);
    check(prepared.circuit.operations()==full.operations());
    check(prepared.circuit.layer_ends()==full.layer_ends());
    std::set<Integer> covered;
    for(const auto& node:prepared.graph.nodes()) {
        check(node.slice.origin().revision==big);
        for(const auto& index:node.slice.origin().operations)check(covered.insert(index).second);
    }
    check(covered.size()==full.operations().size());
    SliceOptimizer controller(prepared.graph);
    check(controller.resume({0,16}).attempts==0);
    check(controller.resume({1,16},[]{return true;}).cancelled);
    std::size_t changes=0,attempts=0;
    while(!controller.complete()) {
        const auto progress=controller.resume({1,16});
        changes+=progress.replacements;attempts+=progress.attempts;
        check(attempts<100);
    }
    check(controller.rounds()>1);
    check(changes==2); // Both lowering and lifting occur on successive visits.
    check(controller.resume().attempts==0);
    SliceOptimizer whole(prepared.graph);
    check(whole.resume({100,16}).complete);
    check(whole.rounds()==controller.rounds());
    const auto counters=SliceOptimizer::statistics();
    check(counters.rounds>=controller.rounds()+whole.rounds());
    check(counters.lowerings>=2 && counters.liftings>=2);
    check(counters.max_rounds>=controller.rounds());
    auto uninterrupted=compile_slice_program(full,optimization::Policy{}.with("0076",false));
    check(uninterrupted.graph.nodes().size()==controller.graph().nodes().size());
    for(std::size_t i=0;i<controller.graph().nodes().size();++i) {
        const auto& before=prepared.graph.nodes()[i].slice;
        const auto& after=controller.graph().nodes()[i].slice;
        check(before.origin().operations==after.origin().operations);
        equivalent(before,after,before.boundary().inputs.size());
        equivalent(after,uninterrupted.graph.nodes()[i].slice,after.boundary().inputs.size());
    }
    // Resource rejection retains the phase for later resumption with more cells.
    auto phase_program=CircuitSliceFront::prepare(QuantumCircuit(2).appended_many(ops));
    SliceOptimizer limited(phase_program.graph);
    auto paused=limited.resume({100,0});
    check(!paused.complete && !limited.complete() && paused.replacements==1);
    check(limited.resume({100,0}).attempts==0);
    check(limited.resume({100,16}).complete);
    auto idle=CircuitSliceFront::prepare(QuantumCircuit(2));
    auto identity=CarrierSlice::composite(idle.graph);
    for(unsigned in=0;in<4;++in)for(unsigned out=0;out<4;++out)
        close(SliceReferenceEvaluator::value(identity,in,out),in==out?1.0:0.0);
    // Layer barriers prevent grouping phases from different user layers.
    auto split=QuantumCircuit(2).appended_many({ops[0],ops[1]}).end_layer().appended_many({ops[2],ops[3]});
    const auto split_program=CircuitSliceFront::prepare(split);
    for(const auto& node:split_program.graph.nodes()) {
        const auto& indices=node.slice.origin().operations;
        if(!indices.empty())check((indices.front()<2)==(indices.back()<2));
    }
    // A later source circuit cannot alter the prepared snapshot.
    full=full.appended(Gate::x(2));
    check(prepared.circuit.operations().size()+1==full.operations().size());
    // A zero-target 1x1 gate is a valid global scalar, not an invalid wire gate.
    auto global=CircuitSliceFront::prepare(QuantumCircuit(1).appended(Gate({}, {Number(Complex{0,1})})));
    auto global_slice=CarrierSlice::composite(global.graph);
    for(unsigned in=0;in<2;++in)for(unsigned out=0;out<2;++out)
        close(SliceReferenceEvaluator::value(global_slice,in,out),in==out?std::complex<double>(0,1):std::complex<double>(0,0));
    // Each normal probe records exactly one outcome, isolated by caller stage.
    auto reason_check=[&](PhaseRejection reason, const std::vector<QuantumOperation>& sequence,
                          Integer width, optimization::Policy policy=optimization::Policy{}) {
        const auto before=PhaseSliceLowering::statistics(PhaseTrialStage::direct);
        const auto front_before=PhaseSliceLowering::statistics(PhaseTrialStage::front);
        const auto result=PhaseSliceLowering::apply(sequence,width,policy);
        const auto after=PhaseSliceLowering::statistics(PhaseTrialStage::direct);
        for(std::size_t i=0;i<after.outcomes.size();++i)
            check(after.outcomes[i]-before.outcomes[i]==(i==static_cast<std::size_t>(reason)?1u:0u));
        check(bool(result)==(reason==PhaseRejection::none));
        check(PhaseSliceLowering::statistics(PhaseTrialStage::front).outcomes==front_before.outcomes);
    };
    reason_check(PhaseRejection::none,ops,2);
    reason_check(PhaseRejection::disabled,ops,2,optimization::Policy{}.with("0176",false));
    reason_check(PhaseRejection::empty,{},2);
    reason_check(PhaseRejection::unsupported_start,{Gate::h(0)},2);
    reason_check(PhaseRejection::unsupported_start,{Gate::swap(0,1)},2);
    reason_check(PhaseRejection::too_few_terms,{PhasePolynomial{{{1,Real(0.1)}}}},2);
    reason_check(PhaseRejection::support_limit,{PhasePolynomial{{{(Integer(1)<<17)-1,Real(0.1)}}}},17);
    reason_check(PhaseRejection::cost,{PhasePolynomial{{{1,Real(0.1)},{2,Real(0.1)},{4,Real(0.1)},{56,Real(0.1)}}}},6);
    PhaseRejection reason;
    check(!PhaseSliceLifting::profitable(std::numeric_limits<std::size_t>::digits,0,4,{},&reason));
    check(reason==PhaseRejection::address_width);
    check(!PhaseSliceLifting::profitable(std::numeric_limits<std::size_t>::digits-2,0,Integer(1)<<100,{},&reason));
    check(reason==PhaseRejection::workspace);
    check(SliceOptimizer::statistics().cell_budget>0);
    check(SliceOptimizer::statistics().terminal>0);

    // Native registrations are used at all three stages, and matching is cost-free.
    const auto rules=circuit::Registry::rules();check(rules.size()==42);
    std::set<std::string_view> rule_ids;
    for(const auto& rule:rules)check(rule_ids.insert(rule.id).second);
    std::vector<QuantumOperation> expensive{PhasePolynomial{{{1,Real(0.1)},{2,Real(0.1)},{4,Real(0.1)},{56,Real(0.1)}}}};
    const auto front_cost=PhaseSliceLowering::statistics(PhaseTrialStage::front).outcomes[static_cast<std::size_t>(PhaseRejection::cost)];
    std::size_t scanned=0;
    const auto candidate=circuit::Registry::recognize(expensive,6,{},&scanned);
    check(candidate && candidate->consumed==1 && candidate->wires.size()==6 && scanned==1);
    check(PhaseSliceLowering::statistics(PhaseTrialStage::front).outcomes[static_cast<std::size_t>(PhaseRejection::cost)]==front_cost);
    auto expensive_program=CircuitSliceFront::prepare(QuantumCircuit(6).appended_many(expensive));
    auto phase_attempts=[] {for(const auto& s:circuit::Registry::statistics())if(s.id=="phase-affine-lowering")return s.attempts;throw std::logic_error("missing phase rule");};
    const auto phase_before=phase_attempts();
    auto declined=circuit::Registry::rewrite(expensive_program.graph.nodes()[0].slice,65536);
    check(!declined.replacement && declined.outcome==circuit::Outcome::unmatched);
    // Unmatched diagnostics retain the first tried rule; adding an earlier
    // family must not make this test depend on registry declaration order.
    check(phase_attempts()==phase_before+1);
    // Wrong semantic/engine cells must never accidentally select a matching payload.
    check(circuit::Registry::rewrite(phase_program.graph.nodes()[0].slice,16,circuit::Engine::sampling).outcome==circuit::Outcome::no_rule);
    check(circuit::Registry::rewrite(phase_program.graph.nodes()[0].slice,16,circuit::Engine::contraction,circuit::Semantic::distribution).outcome==circuit::Outcome::no_rule);
    check(!circuit::Registry::recognize(ops,2,{},nullptr,circuit::Engine::dynamics));
    auto selected_rule=circuit::Registry::rewrite(phase_program.graph.nodes()[0].slice,16);
    check(bool(selected_rule.replacement));
    equivalent(phase_program.graph.nodes()[0].slice,*selected_rule.replacement,2);
    // Costed selection may bypass an intermediate representation. Exercise the
    // registered phase lowering/lifting contract independently of its ranking.
    const auto phase_lowering=std::find_if(rules.begin(),rules.end(),[](const auto& rule){return rule.id=="phase-affine-lowering";});
    check(phase_lowering!=rules.end() && phase_lowering->direction==circuit::Direction::lowering);
    auto first_rule=phase_lowering->transform(phase_program.graph.nodes()[0].slice,16);
    check(bool(first_rule.replacement));
    auto deferred_rule=circuit::Registry::rewrite(*first_rule.replacement,0);
    check(!deferred_rule.replacement && deferred_rule.outcome==circuit::Outcome::cell_budget);
    auto second_rule=circuit::Registry::rewrite(*first_rule.replacement,16);
    check(second_rule.replacement && second_rule.direction==circuit::Direction::lifting);
    check(second_rule.rule=="phase-affine-lifting");
    auto registered_binding=circuit::Registry::bind(*second_rule.replacement,{big,big+1},true);
    auto direct_binding=bind_diagonal_slice(*second_rule.replacement,{big,big+1},true);
    check(registered_binding.diagonal.variables==direct_binding.diagonal.variables);
    check(registered_binding.diagonal.entries==direct_binding.diagonal.entries);
    rejected([&]{(void)circuit::Registry::bind(phase_program.graph.nodes()[0].slice,{0,1},false);});
    for(const auto& rule:circuit::Registry::statistics()) {
        check(rule.attempts==rule.applied+rule.rejected+rule.errors);
        if(rule.id.starts_with("phase-affine"))check(rule.applied>0);
    }
    std::cout<<"Carrier slice boundaries, composition, replacement and migrated phase path passed\n";
} catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; } }
