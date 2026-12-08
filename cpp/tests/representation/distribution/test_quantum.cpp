#include "../../test_support.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include <future>
#include "carrier/contraction/deferred/middle/born_compiler.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"

namespace {
using namespace carrier;
void near(const Real& actual, const Real& expected) { CHECK(abs(actual-expected)<Real("1e-75")); }
// Independent dense state oracle, used only for small test circuits.
std::vector<Number> dense(const QuantumCircuit& circuit) {
    const std::size_t dimension=std::size_t(1)<<detail::index(circuit.qubits());
    std::vector<Number> state(dimension);
    if(circuit.initial_state()) {
        for(std::size_t key=0;key<dimension;++key) state[key]=circuit.initial_state()->amplitude(Integer(key));
    } else state[detail::index(circuit.basis())]=1;
    for (const auto& operation:circuit.operations()) {
        if (const auto* gate=std::get_if<Gate>(&operation)) {
            std::vector<Number> next(dimension);
            for(std::size_t out=0;out<dimension;++out) for(std::size_t in=0;in<dimension;++in) {
                std::size_t out_local=0,in_local=0,mask=0;
                for(std::size_t j=0;j<gate->targets().size();++j) {
                    auto bit=detail::index(gate->targets()[j]); mask|=std::size_t(1)<<bit;
                    out_local|=((out>>bit)&1)<<j; in_local|=((in>>bit)&1)<<j;
                }
                if((out&~mask)!=(in&~mask)) continue;
                next[out]=next[out]+gate->matrix()[out_local*(std::size_t(1)<<gate->targets().size())+in_local]*state[in];
            }
            state=std::move(next);
        } else if(const auto* filter=std::get_if<QuantumFilter>(&operation)) {
            for(std::size_t key=0;key<state.size();++key) if(!filter->event.matches(Integer(key))) state[key]=0;
        } else {
            auto odd=[](Integer bits) { bool result=false; while(bits!=0) { result=!result;bits &= bits-1; } return result; };
            for(std::size_t key=0;key<state.size();++key) {
                Number multiplier;
                if(const auto* phase=std::get_if<PhasePolynomial>(&operation)) {
                    Real angle=0;
                    for(const auto& [mask,value]:phase->angles) angle+=odd(Integer(mask&Integer(key))) ? Real(-value) : value;
                    for(const auto& [mask,value]:phase->exact_angles) {
                        const Real evaluated=value.evaluate();
                        angle+=odd(Integer(mask&Integer(key)))?Real(-evaluated):evaluated;
                    }
                    multiplier=Complex{Real(cos(angle)),Real(sin(angle))};
                } else for(const auto& [mask,value]:std::get<WalshDiagonal>(operation).coefficients)
                    multiplier=multiplier+(odd(Integer(mask&Integer(key))) ? -value : value);
                state[key]=state[key]*multiplier;
            }
        }
    }
    return state;
}
void check_amplitudes(const QuantumCircuit& circuit) {
    const auto expected=dense(circuit);
    Real total=0;
    for (std::size_t key=0;key<expected.size();++key) {
        const auto actual=AmplitudeEvaluator::evaluate(circuit,Integer(key));
        const auto difference=(actual-expected[key]).complex();
        near(difference.real,0); near(difference.imag,0);
        total+=ContractionEngine::weight(actual,WeightSemantics::squared_magnitude);
    }
    near(total,FactorContraction::mass(circuit));
}
Real dense_mass(const QuantumCircuit& circuit,const Predicate& event) {
    auto values=dense(circuit); Real total=0;
    for(std::size_t key=0;key<values.size();++key) if(event.matches(Integer(key)))
        total+=ContractionEngine::weight(values[key],WeightSemantics::squared_magnitude);
    return total;
}
}
void test_quantum() {
    using namespace carrier;
    auto original=Carrier::quantum(2);
    auto session=original.session();
    session.evolve(3).gate("h",{0}).gate("cx",{0,1}).observe(Predicate::subcube(3,3));
    auto bell=session.compile();
    near(original.distribution().marginal(3,0),1);
    auto distribution=bell.distribution();
    near(distribution.total_mass(),1);
    near(distribution.marginal(3,0),Real("0.5"));
    near(distribution.marginal(3,3),Real("0.5"));
    near(distribution.marginal(3,1),0);
    near(distribution.parity_expectation(3),1);
    near(distribution.conditioned(Predicate::subcube(1,1)).marginal(2,2),1);
    near(bell.sampling().observations().front().probability,Real("0.5"));
    CHECK(bell.sampling().observations().front().cycles==3);
    session.gate("cx",{0,1}).gate("h",{0});
    auto undone=session.compile();
    CHECK(undone.circuit().operations().empty());
    near(undone.distribution().marginal(3,0),1);
    near(distribution.marginal(3,3),Real("0.5"));
    auto filtered=bell.session();
    filtered.filter(Predicate::subcube(1,1)).gate("x",{1});
    auto selected=filtered.compile().distribution();
    near(selected.total_mass(),Real("0.5")); near(selected.marginal(3,1),1);
    throws<std::domain_error>([&]{distribution.conditioned(Predicate::subcube(3,1));});
    near(distribution.probability(Predicate::subcube(0,1)),0);
    near(distribution.probability(Predicate::subcube(8,8)),0);
    near(distribution.probability(Predicate::subcube(8,0)),1);
    throws<std::out_of_range>([&]{session.gate("x",{2}).compile();});
    CHECK(session.pending().size()==1);
    near(session.snapshot().distribution().marginal(3,0),1);
    session.rollback();
    throws<std::logic_error>([&]{session.set(0,1).compile();}); session.rollback();
    throws<std::invalid_argument>([]{Gate({0},{1,1,0,1});});
    throws<std::invalid_argument>([]{Gate::cx(0,0);});
    throws<std::invalid_argument>([]{GateLibrary::make("missing",{0});});
    throws<std::invalid_argument>([]{GateLibrary::make("rx",{0});});
    throws<std::out_of_range>([]{Carrier::quantum(2,4);});
    CHECK(GateLibrary::catalog().size()==53);
    for(const auto& signature:GateLibrary::catalog()) {
        std::vector<Integer> qubits;
        for(Integer q=0;q<signature.qubits;++q) qubits.push_back(q);
        std::vector<Real> parameters(detail::index(signature.parameters),Real("0.371"));
        auto gate=GateLibrary::make(signature.name,qubits,parameters);
        auto circuit=QuantumCircuit(signature.qubits).appended(Gate::h(0)).appended(gate);
        near(FactorContraction::mass(circuit),1);
        check_amplitudes(circuit);
        ProbabilityContraction reusable(circuit,{});
        for(Integer key=0;key<(Integer(1)<<detail::index(signature.qubits));++key) {
            auto event=Predicate::subcube((Integer(1)<<detail::index(signature.qubits))-1,key);
            near(FactorContraction::mass(circuit,{event}),dense_mass(circuit,event));
            near(reusable.mass(event),dense_mass(circuit,event));
        }
        for (Integer bit=0;bit<signature.qubits;++bit) {
            const auto pair=reusable.split(Predicate::every(),bit);
            near(pair[0],dense_mass(circuit,Predicate::subcube(Integer(1)<<detail::index(bit),0)));
            near(pair[1],dense_mass(circuit,Predicate::subcube(Integer(1)<<detail::index(bit),Integer(1)<<detail::index(bit))));
        }
        // Every local Walsh frame is compared with the independent dense action
        // on an asymmetric input state.
        const auto width=detail::index(signature.qubits);
        for(std::size_t mask=0;mask<(std::size_t(1)<<width);++mask) {
            auto candidate=QuantumCircuit(signature.qubits,Integer(mask));
            for(std::size_t q=0;q<width;++q) if(mask&(std::size_t(1)<<q)) candidate=candidate.appended(Gate::h(Integer(q)));
            candidate=candidate.appended(gate);
            for(std::size_t q=0;q<width;++q) if(mask&(std::size_t(1)<<q)) candidate=candidate.appended(Gate::h(Integer(q)));
            const auto expected=dense(candidate),actual=dense(candidate.compile());
            for(std::size_t key=0;key<expected.size();++key) {
                const auto error=(actual[key]-expected[key]).complex();near(error.real,0);near(error.imag,0);
            }
        }
        auto inverse=circuit.appended(gate.adjoint());
        near(FactorContraction::mass(inverse,{Predicate::subcube(1,1)}),Real("0.5"));
    }
    // Interference, complex phases, reversed target order and projection before more gates.
    for(unsigned seed=0;seed<8;++seed) {
        QuantumCircuit circuit(3,Integer(seed));
        circuit=circuit.appended(Gate::h(2)).appended(GateLibrary::make("ry",{0},{Real(seed)/7}))
            .appended(Gate::cx(2,0)).appended(GateLibrary::make("cp",{0,1},{Real("0.71")}))
            .appended(QuantumFilter{Predicate::parity(5,false)}).appended(Gate::h(2));
        ProbabilityContraction reusable(circuit,{});
        for(auto event:{Predicate::every(),Predicate::parity(7),Predicate::subcube(3,2),
                       Predicate::between(1,6),Predicate::modulo(3,1)}) {
            near(FactorContraction::mass(circuit,{event}),dense_mass(circuit,event));
            near(reusable.mass(event),dense_mass(circuit,event));
        }
        check_amplitudes(circuit);
        auto contracted=circuit.compile();
        near(FactorContraction::mass(contracted),dense_mass(circuit,Predicate::every()));
    }
    // Predicate automata agree with direct evaluation, including invalid and signed cases.
    QuantumCircuit uniform(4);
    for(Integer q=0;q<4;++q) uniform=uniform.appended(Gate::h(q));
    for(Integer lower=-2;lower<18;lower+=3) for(Integer upper=-1;upper<19;upper+=4) {
        auto event=Predicate::between(lower,upper);
        near(FactorContraction::mass(uniform,{event}),dense_mass(uniform,event));
    }
    for(Integer modulus : {Integer(-5),Integer(-1),Integer(1),Integer(3),Integer(16),Integer(19)})
        for(Integer remainder=-6;remainder<7;++remainder) {
            auto event=Predicate::modulo(modulus,remainder);
            near(FactorContraction::mass(uniform,{event}),dense_mass(uniform,event));
        }
    QuantumCircuit sliced_source(2);
    sliced_source=sliced_source.appended(Gate::h(0)).appended(Gate::cx(0,1))
        .appended(Gate::cx(0,1)).appended(Gate::h(0));
    auto slice=CircuitCompileCheckpoint(sliced_source);
    while(!slice.complete()) {
        slice=slice.advance(1);
        CHECK(slice.work()<50);
        near(FactorContraction::mass(slice.snapshot(),{Predicate::subcube(3,0)}),1);
    }
    CHECK(slice.snapshot().operations().empty());
    CHECK(slice.advance(0).work()==slice.work());
    throws<std::invalid_argument>([&]{slice.advance(-1);});
    auto timed=Carrier::quantum(1).session();
    timed.gate("h",{0}).write(Real(acos(Real(-1)))).phase_gate(0).gate("h",{0});
    near(timed.compile().distribution().marginal(1,1),1);
    auto blocked=bell.session();
    blocked.filter(Predicate::subcube(3,1)).observe(Predicate::every());
    throws<std::domain_error>([&]{blocked.compile();});
    CHECK(blocked.pending().size()==2);
    near(blocked.snapshot().distribution().marginal(3,3),Real("0.5"));
    blocked.rollback();
    auto independent=bell.session().fork();
    auto batch=independent.batch(); batch.gate("x",{0}); batch.publish();
    near(independent.compile().distribution().probability(Predicate::parity(3)),1);
    near(bell.distribution().probability(Predicate::parity(3)),0);
    // Analytic phases cross affine permutations using the inverse transpose.
    QuantumCircuit analytic(3);
    for(Integer q=0;q<3;++q) analytic=analytic.appended(Gate::h(q));
    analytic=analytic.appended(PhasePolynomial{{{0,Real("0.17")},{1,Real("0.3")},{3,Real("-0.6")},{6,Real("0.2")}}})
        .appended(Gate::cx(0,1)).appended(Gate::swap(1,2)).appended(Gate::x(0))
        .appended(QuantumFilter{Predicate::parity(3,false)})
        .appended(PhasePolynomial{{{1,Real("0.15")}}})
        .appended(WalshDiagonal{{{0,Number::decimal("0.75")},{4,Complex{0,Real("0.25")}}}});
    for(Integer q=0;q<3;++q) analytic=analytic.appended(Gate::h(q));
    check_amplitudes(analytic);
    const auto simplified=analytic.compile();
    CHECK(simplified.compile().operations()==simplified.operations());
    auto expected_amplitudes=dense(analytic),actual_amplitudes=dense(simplified);
    for(std::size_t key=0;key<8;++key) {
        auto difference=(expected_amplitudes[key]-actual_amplitudes[key]).complex();
        near(difference.real,0);near(difference.imag,0);
        near(FactorContraction::mass(simplified,{Predicate::subcube(7,Integer(key))}),
             dense_mass(analytic,Predicate::subcube(7,Integer(key))));
    }
    for(const auto name:{"p","u1","phase","rz","rzz","crz","cp","cu1","cphase","gphase"}) {
        const std::string label(name);
        std::vector<Integer> targets=label=="gphase"?std::vector<Integer>{}:
            (label=="rzz" || label=="crz" || label=="cp" || label=="cu1" || label=="cphase") ?
                std::vector<Integer>{0,1}:std::vector<Integer>{0};
        auto matrix=GateLibrary::make(name,targets,{Real("0.371")});
        auto expression=GateLibrary::deferred(name,targets,{Real("0.371")});
        CHECK(std::holds_alternative<PhasePolynomial>(expression));
        for(Integer basis=0;basis<4;++basis) {
            auto a=dense(QuantumCircuit(2,basis).appended(matrix));
            auto b=dense(QuantumCircuit(2,basis).appended(expression));
            for(std::size_t key=0;key<4;++key) {
                auto error=(a[key]-b[key]).complex(); near(error.real,0);near(error.imag,0);
            }
        }
    }
    auto named_fusion=Carrier::quantum(1).session();
    named_fusion.gate("rz",{0},{Real("0.37")}).gate("rz",{0},{Real("-0.37")});
    CHECK(named_fusion.compile().circuit().operations().empty());
    auto spectral_session=Carrier::quantum(2).session();
    const Real pi=acos(Real(-1));
    spectral_session.walsh_transform(3).fourier_evolve(Real(1),{{1,Real(pi/2)}}).walsh_transform(3);
    near(spectral_session.compile().distribution().marginal(3,1),1);
    auto parity_session=Carrier::quantum(2).session();
    parity_session.walsh_transform(3).parity_phase(3,pi).walsh_transform(3);
    near(parity_session.compile().distribution().marginal(3,3),1);
    auto reject=Carrier::quantum(2).session();reject.walsh_phase({{4,1}});
    throws<std::out_of_range>([&]{reject.compile();});CHECK(reject.pending().size()==1);
    reject.rollback();
    // Phase fusion is algebraic; no exponential matrix or truncated series.
    auto fuse=Carrier::quantum(128).session();
    fuse.walsh_phase({{Integer(1)<<100,Real("0.3")}}).walsh_phase({{Integer(1)<<100,Real("-0.3")}});
    CHECK(fuse.compile().circuit().operations().empty());
    auto sliced_analytic=CircuitCompileCheckpoint(analytic);
    while(!sliced_analytic.complete()) {
        sliced_analytic=sliced_analytic.advance(2);
        CHECK(sliced_analytic.work()<300);
        auto intermediate=dense(sliced_analytic.snapshot());
        for(std::size_t key=0;key<8;++key) {
            auto error=(intermediate[key]-expected_amplitudes[key]).complex(); near(error.real,0);near(error.imag,0);
        }
    }
    // 64-qubit product superposition: no 2^64 state or probability table.
    QuantumCircuit large(64);
    for(Integer q=0;q<64;++q) large=large.appended(Gate::h(q));
    auto graph=FactorGraph::born(large,{Predicate::subcube((Integer(1)<<63)|1,1)});
    const FactorContraction start(graph);
    auto cursor=start;
    throws<std::logic_error>([&]{start.result();});
    throws<std::invalid_argument>([&]{start.advance(-1);});
    while(!cursor.complete()) cursor=cursor.advance(8);
    near(cursor.result().real(),Real("0.25"));
    CHECK(cursor.peak_entries()<=8);
    CHECK(start.eliminated()==0);
    // Concurrent queries own their temporary contraction state.
    auto a=std::async(std::launch::async,[&]{return distribution.marginal(1,1);});
    near(distribution.marginal(2,2),a.get());
    // Query-specific Born cancellation is separate from ket amplitude compilation.
    const auto all_cancelled=BornCompiler::compile(large,{});
    CHECK(all_cancelled.operations().empty());
    QuantumCircuit phased(2);
    phased=phased.appended(Gate::h(0)).appended(Gate::h(1))
        .appended(PhasePolynomial{{{0,Real("0.3")},{2,Real("0.4")},{3,Real("0.7")}}});
    const auto diagonal_query=BornCompiler::compile(phased,{Predicate::subcube(1,0)});
    CHECK(diagonal_query.operations().size()==1);
    near(FactorContraction::mass(phased,{Predicate::subcube(1,0)}),Real("0.5"));
    auto interfering=phased.appended(Gate::h(0));
    const auto reduced=BornCompiler::compile(interfering,{Predicate::subcube(1,0)});
    bool retained_coupling=false;
    for (const auto& operation:reduced.operations()) if (const auto* phase=std::get_if<PhasePolynomial>(&operation)) {
        CHECK(phase->angles.size()==1); CHECK(phase->angles.contains(3)); retained_coupling=true;
    }
    CHECK(retained_coupling);
    near(FactorContraction::mass(interfering,{Predicate::subcube(1,0)}),dense_mass(interfering,Predicate::subcube(1,0)));
    auto weighted=phased.appended(WalshDiagonal{{{0,Number(2)}}});
    near(FactorContraction::mass(weighted),Real(4));
    auto projected=phased.appended(QuantumFilter{Predicate::subcube(1,1)});
    near(FactorContraction::mass(projected),Real("0.5"));
    check_amplitudes(phased); // The phase is still present in the ket API.
    // A bounded frontier can stop early and still resume with arbitrary predicates.
    const auto open=FactorGraph::born_open(interfering);
    const auto bounded=FactorContraction::prepare_queries(open,0);
    CHECK(bounded.eliminated()==0);
    for (const auto& event:{Predicate::between(1,3),Predicate::modulo(3,1),Predicate::parity(3)}) {
        auto query=bounded.with_observations(open.observations({event}));
        while (!query.complete()) query=query.advance(16);
        near(query.result().complex().real,dense_mass(interfering,event));
        near(query.result().complex().imag,0);
    }
    // A wide product circuit stays factorized; no full-register table is formed.
    const auto wide_open=FactorGraph::born_open(large);
    const auto wide_frontier=FactorContraction::prepare_queries(wide_open);
    CHECK(wide_frontier.peak_entries()<=8);
    auto wide_query=wide_frontier.with_observations(wide_open.observations({Predicate::subcube((Integer(1)<<63)|1,1)}));
    while (!wide_query.complete()) wide_query=wide_query.advance(16);
    near(wide_query.result().real(),Real("0.25"));
    ProbabilityContraction weighted_reusable(weighted,{Predicate::parity(3)});
    near(weighted_reusable.mass(Predicate::subcube(1,1)),1);
    const auto weighted_pair=weighted_reusable.split(Predicate::subcube(1,1),1);
    near(weighted_pair[0],1); near(weighted_pair[1],0);
    const auto zero_pair=weighted_reusable.split(Predicate::subcube(3,0),1);
    near(zero_pair[0],0); near(zero_pair[1],0);
    throws<std::out_of_range>([&]{weighted_reusable.split(Predicate::every(),-1);});
    throws<std::out_of_range>([&]{weighted_reusable.split(Predicate::every(),2);});
    // Partial-frontier fallback leaves the selected bit open, even before internal elimination.
    const auto fallback_pair=bounded.with_observations(open.observations({Predicate::parity(3)})).split(open.outputs()[0]);
    for (std::size_t i=0;i<2;++i) {
        near(fallback_pair[i].complex().real,dense_mass(interfering,Predicate::subcube(3,i==0?2:1)));
        near(fallback_pair[i].complex().imag,0);
    }
    // Race first-time preparation, then reuse the same immutable frontier.
    ProbabilityContraction concurrent(interfering,{});
    auto first_query=std::async(std::launch::async,[&]{return concurrent.mass(Predicate::subcube(1,1));});
    near(concurrent.mass(Predicate::subcube(1,0))+first_query.get(),1);
    {
        // Wide frontier: compare a four-wire circuit embedded across a 50-bit
        // register to the independent dense oracle, including weighted filters.
        QuantumCircuit small(4);
        for(std::size_t layer=0;layer<3;++layer) {
            for(std::size_t q=0;q<4;++q)
                small=small.appended(GateLibrary::make("ry",{Integer(q)},{Real(layer+q+1)/7}));
            small=small.appended(Gate::cx(0,1)).appended(Gate::cx(1,2))
                       .appended(Gate::cx(2,3)).appended(Gate::phase(2,Real("0.31")));
        }
        small=small.appended(WalshDiagonal{{{0,Number(1)},{3,Number::decimal("0.2")}}})
                   .appended(QuantumFilter{Predicate::parity(5)});
        const std::array<std::size_t,4> positions{0,17,32,49};
        auto expand=[&](Integer value) {
            Integer result=0;
            for(std::size_t i=0;i<positions.size();++i)
                if(boost::multiprecision::bit_test(value,i)) boost::multiprecision::bit_set(result,positions[i]);
            return result;
        };
        QuantumCircuit large(50);
        for(const auto& operation:small.operations()) {
            if(const auto* gate=std::get_if<Gate>(&operation)) {
                std::vector<Integer> targets;
                for(const auto& q:gate->targets()) targets.push_back(positions[detail::index(q)]);
                large=large.appended(Gate(std::move(targets),gate->matrix()));
            } else if(const auto* diagonal=std::get_if<WalshDiagonal>(&operation)) {
                WalshDiagonal mapped;
                for(const auto& [mask,value]:diagonal->coefficients) mapped.coefficients.emplace(expand(mask),value);
                large=large.appended(mapped);
            } else large=large.appended(QuantumFilter{Predicate::parity(expand(5))});
        }
        CHECK(!ProductStateSum::compile(large,4));
        ProbabilityContraction wide_probabilities(large,{});
        for(Integer mask=0;mask<16;++mask) for(Integer pattern=0;pattern<16;++pattern) if((pattern&mask)==pattern) {
            const auto event=Predicate::subcube(expand(mask),expand(pattern));
            near(wide_probabilities.mass(event),dense_mass(small,Predicate::subcube(mask,pattern)));
            const auto pair=wide_probabilities.split(event,32);
            for(std::size_t value=0;value<2;++value) {
                const Integer flag=value?4:0;
                const Real expected=(mask&4)!=0 && (pattern&4)!=flag?Real(0):
                    dense_mass(small,Predicate::subcube(mask|4,(pattern&~Integer(4))|flag));
                near(pair[value],expected);
            }
        }
        near(wide_probabilities.mass(Predicate::subcube(Integer(1)<<25,Integer(1)<<25)),0);
        auto wide_future=std::async(std::launch::async,[&]{return wide_probabilities.mass(Predicate::subcube(expand(3),expand(1)));});
        near(wide_probabilities.mass(Predicate::subcube(expand(3),expand(2))),dense_mass(small,Predicate::subcube(3,2)));
        near(wide_future.get(),dense_mass(small,Predicate::subcube(3,1)));

    }


}
