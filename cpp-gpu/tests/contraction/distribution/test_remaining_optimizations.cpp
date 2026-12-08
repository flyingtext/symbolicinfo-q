#include "../../test_support.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/contraction/deferred/back/dense_contraction.hpp"
#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/sampling/distribution/back/lazy_product_branch.hpp"
#include <future>
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/back/local_operator.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/contraction/individual/back/amplitude_boundary_plan.hpp"
#include <source_location>
#include "carrier/contraction/deferred/middle/support_reducer.hpp"
#include "carrier/contraction/deferred/back/grouped_gather_plan.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
namespace {
using namespace carrier;
void near(const Number& a,const Number& b,const std::source_location location=std::source_location::current()) {
    const auto error=(a-b).complex();
    const auto x=a.complex(),y=b.complex();
    const Real real_tolerance=2e-5f*std::max({1.0f,abs(x.real),abs(y.real)});
    const Real imag_tolerance=2e-5f*std::max({1.0f,abs(x.imag),abs(y.imag)});
    if(abs(error.real)>=real_tolerance || abs(error.imag)>=imag_tolerance) throw std::runtime_error(std::string(location.file_name())+":"+std::to_string(location.line())+" actual="+a.str()+" expected="+b.str());
    CHECK(abs(error.real)<real_tolerance);CHECK(abs(error.imag)<imag_tolerance);
}
std::vector<Number> dense_state(const QuantumCircuit& circuit) {
    const auto n=detail::index(circuit.qubits()),size=std::size_t(1)<<n;
    std::vector<Number> state(size);
    if(circuit.initial_state()) for(std::size_t key=0;key<size;++key) state[key]=circuit.initial_state()->amplitude(Integer(key));
    else state[detail::index(circuit.basis())]=1;
    auto parity=[](Integer mask) {bool odd=false;while(mask!=0) {odd=!odd;mask&=mask-1;}return odd;};
    for(const auto& op:circuit.operations()) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            std::vector<Number> next(size);const auto local_size=std::size_t(1)<<gate->targets().size();
            for(std::size_t in=0;in<size;++in) for(std::size_t out=0;out<size;++out) {
                std::size_t row=0,column=0,mask=0;
                for(std::size_t i=0;i<gate->targets().size();++i) {
                    const auto bit=detail::index(gate->targets()[i]);mask|=std::size_t(1)<<bit;
                    row|=((out>>bit)&1)<<i;column|=((in>>bit)&1)<<i;
                }
                if((in&~mask)==(out&~mask)) next[out]=next[out]+gate->matrix()[row*local_size+column]*state[in];
            }
            state=std::move(next);
        } else for(std::size_t key=0;key<size;++key) {
            if(const auto* filter=std::get_if<QuantumFilter>(&op)) {if(!filter->event.matches(Integer(key))) state[key]=0;}
            else if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
                Real angle=0;
                for(const auto& [mask,value]:phase->angles) angle+=parity(Integer(key)&mask)?Real(-value):value;
                for(const auto& [mask,value]:phase->exact_angles) angle+=parity(Integer(key)&mask)?Real(-value.evaluate()):value.evaluate();
                state[key]=state[key]*Number(Complex{Real(cos(angle)),Real(sin(angle))});
            } else {
                Number value;
                for(const auto& [mask,c]:std::get<WalshDiagonal>(op).coefficients) value=value+(parity(Integer(key)&mask)?-c:c);
                state[key]=state[key]*value;
            }
        }
    }
    return state;
}
}
void test_remaining_optimizations() {
    using namespace carrier;
    CHECK(exact_decimal(0.1f)==Rational(13421773)/134217728);
    CHECK(exact_decimal(1e9f)==Rational(1000000000));
    CHECK(!exact_decimal(std::numeric_limits<Real>::infinity()));
    CHECK(sqrt_upper(Rational(2))*sqrt_upper(Rational(2))>=2);
    const auto complex=ExactComplex::from(Number(Complex{0.125f,-0.2f}));
    CHECK(complex.has_value());near(complex->number(),Number(Complex{0.125f,-0.2f}));
    const std::vector<AdaptiveFactor> factors{
        AdaptiveFactor(Factor{{0,1},{{0,1},{1,Complex{2,1}},{2,3},{3,-4}}}),
        AdaptiveFactor(Factor{{1,2},{{0,2},{1,3},{2,-1},{3,Complex{1,2}}}})};
    const RepresentationPolicy policy{false,false,0,4};
    const auto kernel=DenseContraction::apply(factors,1,policy);
    CHECK(kernel.has_value());const auto reference=factors[0].multiplied(factors[1],policy).summed(1,policy);
    for(Integer key=0;key<4;++key) CHECK(kernel->at(key)==reference.at(key));
    auto concurrent=std::async(std::launch::async,[&]{return DenseContraction::apply(factors,1,policy)->at(3);});
    CHECK(DenseContraction::apply(factors,1,policy)->at(2)==reference.at(2));CHECK(concurrent.get()==reference.at(3));
    CHECK(!DenseContraction::apply(factors,1,policy,1));

    auto projected=QuantumCircuit(1).appended(GateLibrary::make("ry",{0},{0.7f}))
        .appended(WalshDiagonal{{{0,1},{1,Number::decimal("0.2")}}}).appended(Gate::h(0))
        .appended(QuantumFilter{Predicate::subcube(1,0)});
    const auto sum=ProductStateSum::compile(projected,2);
    CHECK(sum.has_value());CHECK(sum->terms()==1);
    const AmplitudeBoundaryPlan boundary(FactorGraph::ket_open(projected));
    for(Integer key:{Integer(0),Integer(1),Integer(0)}) {
        const auto bound=boundary.bind(key);
        ContractionPlan::Scopes scopes;for(const auto& factor:bound) scopes.push_back(factor.variables());
        const auto output=ContractionPlan::compile(scopes).execute(bound,policy);
        Number value=1;for(const auto& factor:output) value=value*factor.at(0);
        near(value,dense_state(projected)[detail::index(key)]);
    }
    const auto expected=dense_state(projected);near(sum->amplitude(0),expected[0]);near(sum->amplitude(1),expected[1]);

    const auto pi=SymbolicReal::pi();
    CHECK((SymbolicReal::root(8)-SymbolicReal::rational(2)*SymbolicReal::root(2)).zero());
    CHECK(SymbolicReal::root(3)*SymbolicReal::root(3)==SymbolicReal::rational(3));
    CHECK((pi*SymbolicReal::rational(Integer(1)<<512)).phase_reduced().zero());
    CHECK(pi.cis()==Complex{Real(-1),Real(0)});
    CHECK((pi*SymbolicReal::rational(Rational(1)/2)).cis()==Complex{Real(0),Real(1)});
    throws<std::domain_error>([]{SymbolicReal::root(-1);});
    auto cancelled=QuantumCircuit(1).appended(Gate::phase(0,pi)).appended(Gate::phase(0,pi)).compile();
    CHECK(cancelled.operations().empty());
    auto symbolic=Carrier::quantum(1).session();
    symbolic.symbolic_walsh_phase({{0,pi*SymbolicReal::rational(Rational(1)/2)}});
    CHECK(symbolic.compile().amplitude(0)==Number(Complex{0,1}));
    auto phase_circuit=QuantumCircuit(2).appended(Gate::h(0)).appended(Gate::h(1))
        .appended(PhasePolynomial{{},{{1,pi*SymbolicReal::rational(Rational(1)/4)}}}).appended(Gate::cx(0,1));
    auto phase_expected=dense_state(phase_circuit);
    for(Integer key=0;key<4;++key) near(AmplitudeEvaluator::evaluate(phase_circuit,key),phase_expected[detail::index(key)]);

    TensorTrain arbitrary({TensorTrain::DenseCore{1,3,{1,2,3,4,5,6}},TensorTrain::DenseCore{3,1,{7,8,9,10,11,12}}});
    for(Integer key=0;key<4;++key) {
        Number exact;
        for(Integer bond=0;bond<3;++bond) exact=exact+Number(Integer((key&1)*3+bond+1))*Number(Integer(7+2*bond+((key>>1)&1)));
        CHECK(arbitrary.amplitude(key)==exact);
    }
    auto input=Carrier::quantum(arbitrary);auto session=input.session();session.gate("h",{1}).gate("cx",{1,0});
    const auto state=session.compile();const auto oracle=dense_state(QuantumCircuit(arbitrary).appended(Gate::h(1)).appended(Gate::cx(1,0)));
    Real norm=0;for(const auto& value:oracle) norm+=ContractionEngine::weight(value,WeightSemantics::squared_magnitude);
    near(state.distribution().total_mass(),norm);
    for(Integer key=0;key<4;++key) {
        near(state.amplitude(key),oracle[detail::index(key)]);
        near(state.distribution().marginal(3,key),ContractionEngine::weight(oracle[detail::index(key)],WeightSemantics::squared_magnitude)/norm);
    }
    throws<std::invalid_argument>([]{TensorTrain({TensorTrain::DenseCore{1,2,{1,2}}});});
    throws<std::out_of_range>([]{TensorTrain({TensorTrain::GatherCore{1,1,{0,1},{1,1}}});});
    Factor ghz;for(Integer q=0;q<64;++q) ghz.variables.push_back(q);
    const Number scale(Real(1/sqrt(Real(2))));ghz.entries={{0,scale},{(Integer(1)<<64)-1,scale}};
    const auto train=TensorTrain::from_diagram(DecisionDiagram::from_sparse(ghz));
    CHECK(train.stored_entries()<512);CHECK(train.amplitude(0)==scale);CHECK(train.amplitude((Integer(1)<<64)-1)==scale);CHECK(train.amplitude(1).is_zero());
    near(train.mass(0,0),1);near(train.mass((Integer(1)<<63)|1,0),0.5f);
    const auto ghz_source=QuantumCircuit(train);
    near(FactorContraction::mass(ghz_source,{Predicate::subcube((Integer(1)<<63)|1,0)}),0.5f);

    auto prefix=QuantumCircuit(6).appended(Gate::h(0));
    for(Integer q=1;q<6;++q) prefix=prefix.appended(Gate::cx(q-1,q));
    PrefixAbsorber::Report report;
    const auto absorbed=PrefixAbsorber::absorb(prefix,10,32,2048,&report);
    CHECK(report.absorbed>0);CHECK(absorbed.initial_state());
    auto original=dense_state(prefix),rewritten=dense_state(absorbed);
    for(std::size_t key=0;key<original.size();++key) near(original[key],rewritten[key]);
    near(FactorContraction::mass(absorbed),1);
    CHECK(!PrefixAbsorber::absorb(prefix,10,32,1).initial_state());
    auto continued=absorbed.appended(Gate::h(5)).appended(QuantumFilter{Predicate::parity(3)});
    const auto continued_oracle=dense_state(continued);
    for(Integer key:{Integer(0),Integer(31),Integer(32),Integer(63)}) near(AmplitudeEvaluator::evaluate(continued,key),continued_oracle[detail::index(key)]);

    auto lazy_circuit=QuantumCircuit(3).appended(Gate::h(0)).appended(GateLibrary::make("ry",{1},{0.7f}))
        .appended(GateLibrary::make("ry",{2},{0.9f}))
        .appended(WalshDiagonal{{{0,1},{1,Number::decimal("0.0001")},{2,Number::decimal("0.0002")},{4,Number::decimal("0.0003")}}});
    const auto product=ProductStateSum::compile(lazy_circuit,16);CHECK(product.has_value());CHECK(product->terms()>=2);
    const auto exact=ProductMassSource::compile(*product);CHECK(exact);
    LazyProductBranch branch(exact,0,0,2);
    auto choice=branch.choose([]{return Real(0);});CHECK(!choice.high);CHECK(!choice.deterministic);
    CHECK(exact->stats().skipped_terms>0);
    const Real probability=product->mass(4,0).real()/product->mass(0,0).real();
    for(const auto& u:{0.1f,0.4f,0.9f}) CHECK(branch.choose([&]{return u;}).high==(u>=probability));
    (void)branch.choose([&]{return probability;});
    // Wider Lazy sources carry conditioned coefficients down the tree.
    auto wide_lazy=QuantumCircuit(20);
    for(std::size_t q=0;q<20;++q) wide_lazy=wide_lazy.appended(Gate::h(q));
    wide_lazy=wide_lazy.appended(WalshDiagonal{{{0,1},{1,0.125f},{2,0.0625f},{4,0.03125f},{8,0.015625f}}});
    const auto wide_product=ProductStateSum::compile(wide_lazy,64);CHECK(wide_product);CHECK(wide_product->terms()>4);
    const auto wide_source=ProductMassSource::compile(*wide_product);CHECK(wide_source);
    auto parent=std::make_shared<LazyProductBranch>(wide_source,0,0,19);
    Integer fixed_mask=0,fixed_pattern=0;
    for(std::size_t bit=19;bit>0;--bit) {
        const bool high=bit%2;
        bool created=false;auto child=parent->child(high,&created);CHECK(child);CHECK(created);
        CHECK(parent->child(high,&created)==child);CHECK(!created);
        fixed_mask|=Integer(1)<<bit;if(high) fixed_pattern|=Integer(1)<<bit;
        LazyProductBranch rebuilt(wide_source,fixed_mask,fixed_pattern,bit-1);
        for(Real u:{0.1f,0.45f,0.9f}) CHECK(child->choose([&]{return u;}).high==rebuilt.choose([&]{return u;}).high);
        parent=std::move(child);
    }
    // Exact destructive interference must resolve without drawing RNG, even
    // when the float interval cannot prove the zero branch.
    auto cancellation=ProductStateSum::compile(QuantumCircuit(1).appended(Gate::h(0)).appended(WalshDiagonal{{{0,1},{1,1}}}));
    CHECK(cancellation);auto cancellation_source=ProductMassSource::compile(*cancellation);CHECK(cancellation_source);
    LazyProductBranch cancelled_branch(cancellation_source,0,0,0);
    const auto cancelled_choice=cancelled_branch.choose([]()->Real {throw std::logic_error("cancelled branch consumed RNG");});
    CHECK(!cancelled_choice.high && cancelled_choice.deterministic);CHECK(cancellation_source->stats().cross_terms>0);
    auto bell=ProductStateSum::compile(QuantumCircuit(2).appended(Gate::h(0)).appended(Gate::cx(0,1)));
    auto bell_exact=ProductMassSource::compile(*bell);CHECK(bell_exact);
    LazyProductBranch fixed(bell_exact,2,0,0);
    const auto fixed_choice=fixed.choose([]()->Real {throw std::logic_error("deterministic branch consumed RNG");});
    CHECK(!fixed_choice.high && fixed_choice.deterministic);
    LazyProductBranch empty(bell_exact,3,1,0);throws<std::domain_error>([&]{empty.choose([]{return Real(0);});});
}

void test_four_optimizations() {
    using namespace carrier;
    auto radical=SymbolicGateScalar::radical(SymbolicReal::root(2));
    CHECK(radical*radical==SymbolicGateScalar(2));
    const auto phase=SymbolicGateScalar::phase(SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/4));
    CHECK(phase*phase.conjugated()==SymbolicGateScalar(1));
    const auto irrational=SymbolicGateScalar::phase(SymbolicReal::root(3));
    CHECK(irrational*irrational.conjugated()==SymbolicGateScalar(1));
    CHECK((irrational+SymbolicGateScalar::phase(SymbolicReal::root(3)+SymbolicReal::pi())).zero());
    auto third=SymbolicGateScalar::phase(SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/3));
    CHECK(third*third.conjugated()==SymbolicGateScalar(1));
    throws<std::length_error>([] {
        SymbolicGateScalar sum;
        for(Integer i=0;i<65;++i) sum=sum+SymbolicGateScalar::phase(SymbolicReal::rational(i));
    });
    auto identity=QuantumCircuit(1).appended(Gate::h(0)).appended(Gate::z(0)).appended(Gate::h(0)).appended(Gate::x(0));
    CHECK(identity.compile().operations().empty());
    auto t=GateLibrary::make("t",{0});CHECK(t.symbolic_matrix());
    auto symbolic=QuantumCircuit(1).appended(Gate::h(0)).appended(t).appended(Gate::h(0)).appended(GateLibrary::make("s",{0}));
    auto exact_oracle=dense_state(symbolic);auto exact_compiled=symbolic.compile();
    for(Integer key=0;key<2;++key) near(AmplitudeEvaluator::evaluate(exact_compiled,key),exact_oracle[detail::index(key)]);
    const auto forward=symbolic.operations();
    for(auto it=forward.rbegin();it!=forward.rend();++it) symbolic=symbolic.appended(std::get<Gate>(*it).adjoint());
    CHECK(symbolic.compile().operations().empty());
    CHECK(!GateLibrary::make("ry",{0},{0.723f}).symbolic_matrix());

    TensorTrain train({
        TensorTrain::GatherCore{1,3,{0,2},{Number(Complex{1,1}),2}},
        TensorTrain::GatherCore{3,3,{2,0,1,2,0,1},{1,2,3,4,5,6}},
        TensorTrain::GatherCore{3,1,{0,0,0,0,0,0},{1,Number(Complex{0,1}),2,3,4,5}}});
    auto circuit=QuantumCircuit(train).appended(Gate::h(0)).appended(Gate::cx(0,2))
        .appended(Gate::phase(1,0.37f)).appended(QuantumFilter{Predicate::parity(5)});
    const auto oracle=dense_state(circuit);
    for(Integer key=0;key<8;++key) {
        const auto graph=FactorGraph::ket(circuit,key);GroupedGatherPlan::Stats stats;
        auto factors=GroupedGatherPlan::execute(graph,{},16,&stats);CHECK(stats.steps>0);CHECK(stats.csr_steps>0);
        near(FactorContraction(FactorGraph::from_factors(std::move(factors))).contracted().result(),oracle[detail::index(key)]);
        near(FactorContraction(graph).contracted().result(),oracle[detail::index(key)]);
        GroupedGatherPlan::Stats fallback;
        auto unchanged=GroupedGatherPlan::execute(graph,{},0,&fallback);CHECK(fallback.steps==0);
        near(FactorContraction(FactorGraph::from_factors(std::move(unchanged))).contracted().result(),oracle[detail::index(key)]);
    }
    Real norm=0;for(const auto& value:oracle) norm+=ContractionEngine::weight(value,WeightSemantics::squared_magnitude);
    near(FactorContraction::mass(circuit),norm);
    for(Integer pattern=0;pattern<4;++pattern) {
        Real mass=0;for(Integer key=0;key<8;++key) if((key&3)==pattern) mass+=ContractionEngine::weight(oracle[detail::index(key)],WeightSemantics::squared_magnitude);
        near(FactorContraction::mass(circuit,{Predicate::subcube(3,pattern)}),mass);
    }

    // Keep prefix-search coverage independent of the exact quadratic route.
    const auto rotation=GateLibrary::make("ry",{0},{Number::decimal("0.173").real()});
    auto rounds=QuantumCircuit(3).appended(rotation).appended(Gate::cx(0,1))
        .appended(Gate::h(1)).appended(Gate::cx(1,2))
        .appended(rotation).appended(Gate::cx(0,2)).appended(Gate::h(2)).appended(Gate::cx(2,1));
    CircuitCompiler::SearchReport report;
    const auto searched=CircuitCompiler::search(rounds,4,2,10,2048,&report);
    CHECK(report.rounds>=2);CHECK(report.absorbed>=4);
    const auto before=dense_state(rounds),after=dense_state(searched);
    for(std::size_t i=0;i<before.size();++i) near(before[i],after[i]);
    CircuitCompiler::SearchReport blocked;
    const auto declined=CircuitCompiler::search(rounds,4,2,1,1,&blocked);CHECK(blocked.absorbed==0);
    const auto declined_state=dense_state(declined);for(std::size_t i=0;i<before.size();++i) near(before[i],declined_state[i]);

    auto suffix_circuit=QuantumCircuit(train).appended(Gate::h(0)).appended(Gate::cx(0,2))
        .appended(Gate::phase(2,0.37f)).appended(Gate::h(0));
    const auto suffix_oracle=dense_state(suffix_circuit);
    ReverseSuffixCache cache(suffix_circuit,2,32,8);
    CHECK(cache.active());auto graph=FactorGraph::ket_open(cache.prefix());auto prepared=FactorContraction::prepare_queries(graph);
    for(Integer key:{Integer(0),Integer(2),Integer(1),Integer(3),Integer(4),Integer(6),Integer(5),Integer(7)})
        near(prepared.with_observations(cache.observations(graph,key)).contracted().result(),suffix_oracle[detail::index(key)]);
    CHECK(cache.stats().hits>=4);CHECK(cache.stats().evictions>0);CHECK(cache.stats().cells<=8);
    ReverseSuffixCache uncached(suffix_circuit,2,32,0);
    near(prepared.with_observations(uncached.observations(graph,5)).contracted().result(),suffix_oracle[5]);CHECK(uncached.stats().entries==0);
    AmplitudePlan plan(suffix_circuit);
    for(Integer key=0;key<8;++key) near(plan.evaluate(key),suffix_oracle[detail::index(key)]);
    CHECK(plan.suffix_statistics().hits>0);
    std::vector<std::future<Number>> concurrent;
    for(Integer key=0;key<8;++key) concurrent.push_back(std::async(std::launch::async,[&,key]{return plan.evaluate(key);}));
    for(std::size_t i=0;i<8;++i) near(concurrent[i].get(),suffix_oracle[i]);
    const auto different=suffix_circuit.appended(Gate::x(0));const auto different_oracle=dense_state(different);AmplitudePlan other(different);
    for(Integer key=0;key<8;++key) near(other.evaluate(key),different_oracle[detail::index(key)]);
    ReverseSuffixCache stopped(suffix_circuit.appended(QuantumFilter{Predicate::parity(1)}));CHECK(!stopped.active());
}

void test_retirement_optimizations() {
    using namespace carrier;
    std::vector<AdaptiveFactor> address_inputs;
    for(const auto& scope:std::vector<std::vector<Integer>>{{0,2,4},{1,2,3,5},{0,3}}) {
        Factor factor{scope,{}};
        for(Integer key=0;key<(Integer(1)<<scope.size());++key) factor.entries.emplace(key,Number(Complex{Real(key+1),Real(key%3)}));
        address_inputs.emplace_back(factor);
    }
    const RepresentationPolicy plain{false,false,0,4};
    auto indexed=DenseContraction::apply(address_inputs,2,plain);CHECK(indexed);
    auto reference=address_inputs[0].multiplied(address_inputs[1],plain).multiplied(address_inputs[2],plain).summed(2,plain);
    for(Integer key=0;key<32;++key) CHECK(indexed->at(key)==reference.at(key));
    Factor support;
    for(Integer q=0;q<15;++q) support.variables.push_back(q);
    for(Integer key=0;key<(Integer(1)<<14);++key) support.entries.emplace(key,Number(1));
    const auto reduced_support=SupportReducer::reduce({support});
    CHECK(reduced_support.size()==2);
    CHECK(reduced_support[0].variables.size()==14);CHECK(reduced_support[0].entries.size()==16384);
    CHECK(reduced_support[1].variables==std::vector<Integer>{14});CHECK(reduced_support[1].entries.at(0).is_one());
    const auto pi=SymbolicReal::pi();
    auto nonlinear=QuantumCircuit(3).appended(Gate::h(0)).appended(Gate::h(1)).appended(Gate::h(2))
        .appended(PhasePolynomial{{},{{4,pi*SymbolicReal::rational(Rational(1)/7)}}})
        .appended(GateLibrary::make("ccx",{0,1,2})).appended(Gate::y(0));
    const auto nonlinear_expected=dense_state(nonlinear),nonlinear_compiled=dense_state(nonlinear.compile());
    for(std::size_t i=0;i<nonlinear_expected.size();++i) near(nonlinear_expected[i],nonlinear_compiled[i]);
    auto kernel=CompiledIteration::compile({Gate::h(0),Gate::cx(0,2),Gate::phase(2,pi*SymbolicReal::rational(Rational(1)/4))});
    CHECK(kernel.has_value());
    for(Integer repetitions:{Integer(0),Integer(1),Integer(2),Integer(7)}) {
        auto original=QuantumCircuit(3,3);
        for(Integer i=0;i<repetitions;++i) original=original.appended(Gate::h(0)).appended(Gate::cx(0,2)).appended(Gate::phase(2,pi*SymbolicReal::rational(Rational(1)/4)));
        const auto a=dense_state(original),b=dense_state(kernel->power(repetitions).append_to(QuantumCircuit(3,3)));
        for(std::size_t i=0;i<a.size();++i) near(a[i],b[i]);
    }
    auto huge=CompiledIteration::compile({Gate::h(0)})->power(Integer(1)<<130).append_to(QuantumCircuit(1));
    CHECK(huge.compile().operations().empty());
    auto huge_phase=CompiledIteration::compile({Gate::phase(90,pi*SymbolicReal::rational(Rational(1)/4))})->power(Integer(1)<<512);
    CHECK(huge_phase.append_to(QuantumCircuit(100)).compile().operations().empty());
    throws<std::invalid_argument>([&]{kernel->power(-1);});
    const auto independent=CompiledIteration::compile({Gate::h(0),Gate::h(1),Gate::h(2),Gate::h(3),Gate::h(4)});
    CHECK(independent);CHECK(independent->power(Integer(1)<<130).append_to(QuantumCircuit(5)).compile().operations().empty());
    CHECK(!CompiledIteration::compile({Gate::h(0),Gate::cx(0,1),Gate::cx(1,2),Gate::cx(2,3),Gate::cx(3,4)}));
    auto session=Carrier::quantum(3).session();session.repeat({Gate::h(0),Gate::cx(0,2)},7);
    auto repeated=QuantumCircuit(3);for(int i=0;i<7;++i) repeated=repeated.appended(Gate::h(0)).appended(Gate::cx(0,2));
    const auto dense=dense_state(repeated);auto compiled=session.compile();
    for(Integer key=0;key<8;++key) near(compiled.amplitude(key),dense[detail::index(key)]);
    const auto automatic=repeated.compile();
    // Compression now lives in the prepared SliceGraph; raw operations retain provenance.
    Integer raw_work=0,compiled_work=0;
    const auto raw_program=CircuitSliceFront::prepare(repeated),compiled_program=compile_slice_program(automatic);
    for(const auto& node:raw_program.graph.nodes())raw_work+=local_slice_cost(node.slice);
    for(const auto& node:compiled_program.graph.nodes())compiled_work+=local_slice_cost(node.slice);
    CHECK(compiled_work<raw_work);
    for(Integer key=0;key<8;++key) near(AmplitudeEvaluator::evaluate(automatic,key),dense[detail::index(key)]);

    TensorTrain input({TensorTrain::DenseCore{1,3,{1,2,3,4,5,6}},TensorTrain::GatherCore{3,2,{0,1,1,0,0,1},{1,2,3,4,5,6}},TensorTrain::DenseCore{2,1,{Number(Complex{1,1}),2,3,4}}});
    auto dd=DecisionDiagram::from_train(input);auto circuit=QuantumCircuit(input);
    const std::vector<Gate> gates{Gate::h(0),Gate::cx(0,2),Gate::phase(1,0.73f),Gate::swap(0,1),Gate::y(2)};
    for(const auto& gate:gates) {
        dd=dd.acted(gate);circuit=circuit.appended(gate);const auto expected=dense_state(circuit);
        for(Integer key=0;key<8;++key) near(dd.at(key),expected[detail::index(key)]);
    }
    throws<ConversionLimit>([&]{dd.acted(Gate::h(0),1);});
    throws<ConversionLimit>([&]{DecisionDiagram::from_train(input,1);});
    const auto uniform=DecisionDiagram::from_walsh(WalshSpectrum({0,1,2},{{0,1}}));
    const auto z=uniform.acted(Gate::z(1));for(Integer key=0;key<8;++key) CHECK(z.at(key)==Number((key&2)==0?1:-1));
    auto ghz=QuantumCircuit(64).appended(Gate::h(0));for(Integer q=1;q<64;++q) ghz=ghz.appended(Gate::cx(q-1,q));
    PrefixAbsorber::Report report;const auto absorbed=PrefixAbsorber::absorb_compressed(ghz,64,2048,262144,&report);
    CHECK(report.absorbed==64);CHECK(absorbed.initial_state());CHECK(absorbed.operations().empty());
    const Number scale(Real(1/sqrt(Real(2))));near(absorbed.initial_state()->amplitude(0),scale);near(absorbed.initial_state()->amplitude((Integer(1)<<64)-1),scale);CHECK(absorbed.initial_state()->amplitude(1).is_zero());
    PrefixAbsorber::Report limited;const auto fallback=PrefixAbsorber::absorb_compressed(ghz,64,2048,1,&limited);CHECK(limited.absorbed==0);CHECK(fallback.operations()==ghz.operations());

    auto causal=QuantumCircuit(input).appended(Gate::x(2)).appended(Gate::h(0))
        .appended(PhasePolynomial{{{4,0.37f}}, {}}).appended(Gate::cx(1,2))
        .appended(WalshDiagonal{{{0,Number(Complex{1,1})},{2,Number::decimal("0.2")}}})
        .appended(QuantumFilter{Predicate::parity(6)});
    QueryPeeler peeler(causal);CHECK(peeler.removed()==5);CHECK(peeler.prefix().operations().size()==1);
    const auto expected=dense_state(causal),prefix=dense_state(peeler.prefix());
    for(Integer key=0;key<8;++key) {auto result=peeler.resolve(key);near(result.factor*prefix[detail::index(result.key)],expected[detail::index(key)]);}
    auto blocked=causal.appended(Gate::h(1));QueryPeeler blocked_peeler(blocked);const auto original=dense_state(blocked),base=dense_state(blocked_peeler.prefix());
    for(Integer key=0;key<8;++key) {auto result=blocked_peeler.resolve(key);near(result.factor*base[detail::index(result.key)],original[detail::index(key)]);}
    AmplitudePlan plan(causal);CHECK(plan.peeled_operations()>0);for(Integer key=0;key<8;++key) near(plan.evaluate(key),expected[detail::index(key)]);

    for(Integer key:{Integer(-129),Integer(-1),Integer(0),Integer(1),Integer(1)<<130}) {
        const auto flip=Operation(detail::flip(128,0));auto owned=key;detail::map_key_in_place(flip,owned);
        CHECK(owned==(key^(Integer(1)<<128)));detail::map_key_in_place(flip,owned);CHECK(owned==key);
        const auto swap=Operation(detail::swap(1,128,0));detail::map_key_in_place(swap,owned);
        const Integer expected_key=(((key&2)!=0)!=((key&(Integer(1)<<128))!=0))?Integer(key^(Integer(2)|(Integer(1)<<128))):key;
        CHECK(owned==expected_key);detail::map_key_in_place(swap,owned);CHECK(owned==key);
    }
}
