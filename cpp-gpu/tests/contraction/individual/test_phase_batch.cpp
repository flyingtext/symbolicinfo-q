#include "carrier/common/execution/workspace_budget.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "../../test_support.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <future>
#include <cstdlib>
#include "carrier/common/execution/compute_backend.hpp"
#include <cmath>
namespace {
using namespace carrier;
Real decimal(const char* s) {return Number::decimal(s).real();}
void near(const Number& a,const Number& b) {
    using std::abs;
    const auto error=(a-b).complex();
    CHECK(abs(error.real)<decimal("0.00002"));CHECK(abs(error.imag)<decimal("0.00002"));
}
// Independent gate-by-gate state-vector reference; no compiler or FWHT.
std::vector<Number> reference(const QuantumCircuit& circuit) {
    const auto n=detail::index(circuit.qubits()),size=std::size_t(1)<<n;
    std::vector<Number> state(size);
    if(circuit.initial_state()) for(std::size_t k=0;k<size;++k) state[k]=circuit.initial_state()->amplitude(Integer(k));
    else state[detail::index(circuit.basis())]=1;
    for(const auto& op:circuit.operations()) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            std::vector<Number> next(size);const auto dim=std::size_t(1)<<gate->targets().size();
            std::size_t mask=0;for(const auto& q:gate->targets()) mask|=std::size_t(1)<<detail::index(q);
            for(std::size_t in=0;in<size;++in) {
                std::size_t col=0;for(std::size_t j=0;j<gate->targets().size();++j) col|=((in>>detail::index(gate->targets()[j]))&1)<<j;
                for(std::size_t row=0;row<dim;++row) {
                    auto out=in&~mask;
                    for(std::size_t j=0;j<gate->targets().size();++j) out|=((row>>j)&1)<<detail::index(gate->targets()[j]);
                    next[out]=next[out]+gate->matrix()[row*dim+col]*state[in];
                }
            }
            state=std::move(next);
        } else if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            for(std::size_t k=0;k<size;++k) {
                Real angle=0;
                auto include=[&](const Integer& m,const Real& a) {Integer bits=m&Integer(k);bool odd=false;while(bits!=0){odd=!odd;bits&=bits-1;}angle+=odd?-a:a;};
                for(const auto& [m,a]:phase->angles) include(m,a);
                for(const auto& [m,a]:phase->exact_angles) include(m,a.evaluate());
                using std::sin;using std::cos;
                state[k]=state[k]*Number(Complex{Real(cos(angle)),Real(sin(angle))});
            }
        } else throw std::runtime_error("unsupported reference operation");
    }
    return state;
}
}
void test_phase_batch() {
    using namespace carrier;
    std::vector<QuantumOperation> ops;
    for(Integer q=0;q<6;++q) ops.emplace_back(Gate::h(q));
    // All nonzero Walsh characters, serialized as closed parity gadgets.
    for(unsigned mask=1;mask<64;++mask) {
        unsigned target=0;while(!(mask&(1u<<target))) ++target;
        for(unsigned q=target+1;q<6;++q) if(mask&(1u<<q)) ops.emplace_back(Gate::cx(q,target));
        PhasePolynomial phase{{{Integer(1)<<target,decimal("0.003")*Real(mask)}}};
        if(mask==7) phase.exact_angles[Integer(1)<<target]=SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/113);
        ops.emplace_back(std::move(phase));
        for(unsigned q=6;q-->target+1;) if(mask&(1u<<q)) ops.emplace_back(Gate::cx(q,target));
    }
    PhasePolynomial global;global.exact_angles[0]=SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/7);ops.emplace_back(global);
    for(Integer q=0;q<6;++q) ops.emplace_back(GateLibrary::make("rx",{q},{decimal("0.43")}));
    const auto source=QuantumCircuit(6,5).appended_many(ops);
    const auto expected=reference(source),compiled=reference(source.compile());
    const auto circuit=source.compile();CHECK(circuit.operations().size()==13);
    const auto fast=compile_slice_execution(circuit);CHECK(fast);
    std::vector<Integer> keys;for(Integer k=63;k>=0;--k) keys.push_back(k);keys.push_back(7);
    const AmplitudePlan plan(source);
    const auto before=ComputeExecutor::statistics();
    auto concurrent=std::async(std::launch::async,[&]{return plan.evaluate_many(keys);});
    const auto actual=plan.evaluate_many(keys),other=concurrent.get();
    if(is_gpu_backend(ComputeExecutor::selected())) {
        const auto after=ComputeExecutor::statistics();
        CHECK(after.dispatches-before.dispatches==3);
        CHECK(after.download_bytes-before.download_bytes==2*keys.size()*sizeof(Complex));
    }
    for(std::size_t i=0;i<keys.size();++i) {
        near(actual[i],expected[detail::index(keys[i])]);near(actual[i],other[i]);
    }
    for(std::size_t k=0;k<64;++k) near(compiled[k],expected[k]);
    if(is_gpu_backend(ComputeExecutor::selected())) {
        const char* old=std::getenv("CARRIER_PHASE_BLOCK_QUBITS");
        const std::optional<std::string> saved=old?std::optional<std::string>(old):std::nullopt;
        setenv("CARRIER_PHASE_BLOCK_QUBITS","3",1);
        const auto streamed=compile_slice_execution(circuit,0,true);CHECK(streamed);
        const auto start=ComputeExecutor::statistics();
        const auto result=streamed->evaluate_many(keys);
        const auto end=ComputeExecutor::statistics();
        CHECK(end.phase_stream_blocks-start.phase_stream_blocks==8);
        CHECK(end.phase_stream_allocations-start.phase_stream_allocations<=1);
        CHECK(end.phase_stream_bytes==8*sizeof(Complex));
        for(std::size_t k=0;k<keys.size();++k) near(result[k],expected[detail::index(keys[k])]);
        near(streamed->evaluate(47),expected[47]);
        CHECK(ComputeExecutor::statistics().phase_stream_blocks==end.phase_stream_blocks);
        const auto partial=compile_slice_execution(circuit,0,true);
        near(partial->evaluate(0),expected[0]);
        const auto partial_start=ComputeExecutor::statistics();
        const auto overlap=partial->evaluate_many({0,47,47});
        near(overlap[0],expected[0]);near(overlap[1],expected[47]);near(overlap[2],expected[47]);
        const auto partial_end=ComputeExecutor::statistics();
        CHECK(partial_end.phase_stream_blocks-partial_start.phase_stream_blocks==8);
        CHECK(partial_end.phase_workspace_allocations==partial_start.phase_workspace_allocations);
        CHECK(partial_end.phase_pair_table_hits>=partial_start.phase_pair_table_hits);
        CHECK(ComputeExecutor::statistics().phase_stream_allocations==end.phase_stream_allocations);
        for(bool hoist:{false,true}) {
        const auto uncached=compile_slice_execution(circuit,0,true,optimization::Policy{}.with("0129",false).with("0128",hoist));CHECK(uncached);
        const auto uncached_start=ComputeExecutor::statistics().phase_stream_blocks;
        const auto first_uncached=uncached->evaluate_many({47,0,47});
        const auto middle_uncached=ComputeExecutor::statistics().phase_stream_blocks;
        const auto second_uncached=uncached->evaluate_many({47,0,47});
        CHECK(middle_uncached-uncached_start==8);
        CHECK(ComputeExecutor::statistics().phase_stream_blocks-middle_uncached==8);
        near(first_uncached[0],expected[47]);near(first_uncached[1],expected[0]);near(first_uncached[2],expected[47]);
        for(std::size_t i=0;i<first_uncached.size();++i) near(first_uncached[i],second_uncached[i]);
        }
        CHECK(streamed->evaluate_many({}).empty());
        throws<std::out_of_range>([&]{streamed->evaluate(Integer(1)<<32);});
        throws<std::length_error>([&]{streamed->amplitudes();});
        // The compiler preserves phase masks beyond native machine words.
        std::vector<QuantumOperation> wide;
        for(Integer q=0;q<65;++q) wide.emplace_back(Gate::h(q));
        PhasePolynomial phase;
        for(unsigned q=0;q<64;++q) phase.angles[(Integer(1)<<64)|(Integer(1)<<q)]=decimal("0.003");
        wide.emplace_back(phase);
        for(Integer q=0;q<65;++q) wide.emplace_back(GateLibrary::make("rx",{q},{decimal("0.43")}));
        CHECK(compile_slice_execution(QuantumCircuit(65).appended_many(wide),0,true));
        if(saved) setenv("CARRIER_PHASE_BLOCK_QUBITS",saved->c_str(),1);else unsetenv("CARRIER_PHASE_BLOCK_QUBITS");
    }
    near(plan.evaluate(17),expected[17]);near(fast->evaluate_many({3,3})[0],expected[3]);
    CHECK(plan.evaluate_many({}).empty());
    throws<std::out_of_range>([&]{plan.evaluate_many({0,64});});
    throws<std::out_of_range>([&]{plan.evaluate(-1);});
    // An unclosed affine map must never be silently discarded.
    auto unclosed=ops;unclosed.insert(unclosed.end()-6,Gate::cx(0,5));
    const auto residual=QuantumCircuit(6,5).appended_many(unclosed);
    const auto raw=reference(residual),reduced=reference(residual.compile());
    for(std::size_t k=0;k<64;++k) near(raw[k],reduced[k]);
    CHECK(!compile_slice_execution(circuit.appended(QuantumFilter{Predicate::subcube(1,0)})));
    CHECK(!compile_slice_execution(QuantumCircuit(100)));
    CHECK(compile_slice_execution(circuit.appended(PhasePolynomial{{{1,decimal("0.1")}}})));
    // Ordinary gates, with no new API and no PhasePolynomial input. Reverse
    // target order and a nonzero initial key catch parity/indexing mistakes.
    std::vector<QuantumOperation> native;
    for(Integer q=0;q<6;++q) native.emplace_back(Gate::h(q));
    for(unsigned layer=0;layer<3;++layer) {
        for(unsigned mask=1;mask<40;++mask) {
            unsigned target=0;while(!(mask&(1u<<target))) ++target;
            for(unsigned q=target+1;q<6;++q) if(mask&(1u<<q)) native.emplace_back(Gate::cx(q,target));
            native.emplace_back(GateLibrary::make("rz",{Integer(target)},{decimal("0.003")*Real(mask+layer)}));
            for(unsigned q=6;q-->target+1;) if(mask&(1u<<q)) native.emplace_back(Gate::cx(q,target));
        }
        native.emplace_back(GateLibrary::make("cz",{5,1}));
        native.emplace_back(GateLibrary::make("cp",{4,0},{decimal("-0.73")}));
        native.emplace_back(Gate::z(3));
        native.emplace_back(Gate::phase(2,SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/7)));
        native.emplace_back(GateLibrary::make("gphase",{},{decimal("-2.8")}));
        std::vector<Number> custom(64);
        for(std::size_t k=0;k<8;++k) {
            const Real angle=decimal("-3.2")+decimal("0.9")*Real(k);
            using std::sin;using std::cos;
            custom[9*k]=Complex{Real(cos(angle)),Real(sin(angle))};
        }
        native.emplace_back(Gate({5,0,3},std::move(custom)));
        for(Integer q=0;q<6;++q) native.emplace_back(GateLibrary::make("rx",{q},{decimal("0.43")}));
    }
    const auto native_source=QuantumCircuit(6,37).appended_many(native).end_layer();
    const auto native_expected=reference(native_source);
    const auto native_compiled=native_source.compile();
    CHECK(!native_compiled.initial_state());
    const auto native_plan=compile_slice_execution(native_compiled);
    CHECK(native_plan);CHECK(native_plan->layer_count()==3);
    const auto native_before=ComputeExecutor::statistics();
    near(native_plan->evaluate(23),native_expected[23]);
    if(is_gpu_backend(ComputeExecutor::selected())) {
        const auto native_after=ComputeExecutor::statistics();
        CHECK(native_after.dispatches-native_before.dispatches==9);
        CHECK(native_after.download_bytes-native_before.download_bytes==sizeof(Complex));
    }
    const auto native_values=AmplitudePlan(native_source).evaluate_many(keys);
    for(std::size_t k=0;k<keys.size();++k) near(native_values[k],native_expected[detail::index(keys[k])]);
    const auto native_distribution=ContractionEngine().distribution(native_source);
    CHECK(native_distribution.sampling_table());
    Real native_norm=0,native_left=0;
    for(std::size_t k=0;k<64;++k) {
        const auto z=native_expected[k].complex();const Real mass=z.real*z.real+z.imag*z.imag;
        native_norm+=mass;if((k&4)==0) native_left+=mass;
    }
    near(Number(native_distribution.marginal(4,0)),Number(Real(native_left/native_norm)));
    // A residual CX at the end or before a mixer is not a diagonal block.
    CHECK(!compile_slice_execution(native_source.appended(Gate::cx(5,0))));
    auto open_native=native;open_native.insert(open_native.end()-6,Gate::cx(5,0));
    CHECK(!compile_slice_execution(QuantumCircuit(6).appended_many(open_native)));
    auto broken=native;
    const auto first_cx=std::find_if(broken.begin(),broken.end(),[](const auto& op) {
        const auto* g=std::get_if<Gate>(&op);return g && g->targets().size()==2 && g->matrix()==Gate::cx(0,1).matrix();
    });
    broken.insert(first_cx+1,Gate::h(0));
    CHECK(!compile_slice_execution(QuantumCircuit(6).appended_many(broken)));
    CHECK(!compile_slice_execution(native_source.appended(QuantumFilter{Predicate::subcube(1,0)})));
    CHECK(!compile_slice_execution(QuantumCircuit(6).appended_many({Gate::h(0),Gate::phase(0,decimal("0.1")),Gate::h(0)})));
    // Existing polynomial input also supports repeated mixers and an identity
    // final mixer (for beta=0 or a cost block at the end).
    auto repeated=circuit.appended(std::get<PhasePolynomial>(circuit.operations()[6]));
    const auto repeated_plan=compile_slice_execution(repeated);CHECK(repeated_plan);
    CHECK(repeated_plan->layer_count()==2);
    const auto repeated_expected=reference(repeated);
    const auto repeated_values=repeated_plan->evaluate_many(keys);
    for(std::size_t k=0;k<keys.size();++k) near(repeated_values[k],repeated_expected[detail::index(keys[k])]);
    // A wider product prefix used to be partially absorbed into a TT, which
    // disabled the phase plan despite a cheap local Walsh representation.
    std::vector<QuantumOperation> wide_ops;
    for(Integer q=0;q<11;++q) wide_ops.emplace_back(Gate::h(q));
    for(Integer mask=1;mask<64;++mask)
        wide_ops.emplace_back(PhasePolynomial{{{mask,decimal("0.013")}}});
    for(Integer q=0;q<11;++q)
        wide_ops.emplace_back(GateLibrary::make("rx",{q},{decimal("0.43")}));
    const auto wide_source=QuantumCircuit(11).appended_many(std::move(wide_ops));
    const auto wide_circuit=wide_source.compile();
    CHECK(!wide_circuit.initial_state());CHECK(compile_slice_execution(wide_circuit));
    const auto wide_expected=reference(wide_source);
    std::vector<Integer> wide_keys;for(Integer k=0;k<2048;++k) wide_keys.push_back(k);
    const auto wide_actual=AmplitudePlan(wide_circuit).evaluate_many(wide_keys);
    for(std::size_t k=0;k<2048;++k) near(wide_actual[k],wide_expected[k]);
    const auto distribution=ContractionEngine().distribution(wide_circuit);
    CHECK(distribution.sampling_table());
    Real norm=0,left=0;
    for(std::size_t k=0;k<2048;++k) {
        const auto z=wide_expected[k].complex();const Real p=z.real*z.real+z.imag*z.imag;
        norm+=p;if((k&1024)==0) left+=p;
    }
    near(Number(distribution.marginal(1024,0)),Number(Real(left/norm)));
    const auto halves=distribution.probability_split(0,2048);
    near(Number(halves[0]+halves[1]),Number(1));
    const auto conditioned=distribution.conditioned(Predicate::subcube(1024,0));
    near(Number(conditioned.marginal(1024,0)),Number(1));
    near(Number(distribution.probability(Predicate::between(0,1024))),Number(Real(left/norm)));
    Real interval=0;
    for(std::size_t k=3;k<519;++k) {const auto z=wide_expected[k].complex();interval+=z.real*z.real+z.imag*z.imag;}
    near(Number(distribution.probability(Predicate::between(3,519))),Number(Real(interval/norm)));
    ConditionalSampler sampler(conditioned,Integer(42));
    const auto shots=sampler.sample(1000);Integer shot_count=0;
    for(const auto& [key,count]:shots.counts) {CHECK(key<1024);shot_count+=count;}
    CHECK(shot_count==1000);
    throws<std::domain_error>([&]{distribution.conditioned(Predicate::subcube(2048,2048));});
    // The fast path must operate beyond the former 10-qubit distribution cap.
    ProbabilityContraction shared(wide_circuit,{});
    std::vector<Real> concurrent_mass(8);
    Parallel::for_each_cooperative(8,1,[&](std::size_t i) {
        concurrent_mass[i]=shared.mass(Predicate::subcube(1024,0));
    });
    for(const auto& m:concurrent_mass) near(Number(m),Number(left));
    CHECK(shared.decision_nodes()==4095);
    const auto forced=shared.split(Predicate::subcube(1024,1024),Integer(10));
    CHECK(forced[0]==0);near(Number(forced[1]),Number(Real(norm-left)));
    const auto phase_mass=PhaseMassPlan::compile(wide_circuit,{});CHECK(phase_mass);
    CHECK(phase_mass->nodes()==4095);
    CHECK(!compile_slice_execution(wide_circuit,std::numeric_limits<std::size_t>::max()));
    // Unequal complex product factors cross the 8-bit product table boundary.
    std::vector<QuantumOperation> product_ops;
    for(Integer q=0;q<10;++q)
        product_ops.emplace_back(GateLibrary::make("rx",{q},{decimal("0.37")*Real(detail::index(q)+1)}));
    PhasePolynomial product_phase;
    for(Integer mask=1;mask<48;++mask) product_phase.angles[mask|Integer(512)]=decimal("0.002");
    product_ops.emplace_back(std::move(product_phase));
    for(Integer q=0;q<10;++q) product_ops.emplace_back(GateLibrary::make("ry",{q},{decimal("-0.21")}));
    const auto product_circuit=QuantumCircuit(10,257).appended_many(std::move(product_ops));
    const auto product_expected=reference(product_circuit);
    const auto product_plan=compile_slice_execution(product_circuit.compile());CHECK(product_plan);
    const auto& product_actual=product_plan->amplitudes();
    for(std::size_t key=0;key<product_actual.size();++key) near(Number(product_actual[key]),product_expected[key]);
    // Independent gate-by-gate oracle for the quadratic-only phase path.
    std::vector<QuantumOperation> quadratic_ops;
    for(Integer q=0;q<12;++q) quadratic_ops.emplace_back(GateLibrary::make("rx",{q},{decimal("0.71")}));
    PhasePolynomial quadratic_phase;
    for(unsigned i=0;i<12;++i) {
        quadratic_phase.angles[Integer(1)<<i]=decimal("-0.007")*Real(i+1);
        for(unsigned j=i+1;j<12;++j) quadratic_phase.angles[(Integer(1)<<i)|(Integer(1)<<j)]=decimal("0.003")*Real(j-i);
    }
    quadratic_phase.exact_angles[257]=SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/113);
    quadratic_ops.emplace_back(std::move(quadratic_phase));
    for(Integer q=0;q<12;++q) quadratic_ops.emplace_back(GateLibrary::make("rx",{q},{decimal("-0.43")}));
    const auto quadratic_circuit=QuantumCircuit(12,129).appended_many(std::move(quadratic_ops));
    const auto quadratic_expected=reference(quadratic_circuit);
    const auto quadratic_plan=compile_slice_execution(quadratic_circuit.compile());CHECK(quadratic_plan);
    const auto& quadratic_actual=quadratic_plan->amplitudes();
    for(std::size_t key=0;key<quadratic_actual.size();++key) near(Number(quadratic_actual[key]),quadratic_expected[key]);
    // A cold two-key query shares a compensated state scan; duplicates/order
    // are preserved, and a later larger batch may switch to full butterflies.
    const auto point_plan=compile_slice_execution(quadratic_circuit.compile());CHECK(point_plan);
    const auto points=point_plan->evaluate_many({5,1,5});
    near(points[0],quadratic_expected[5]);near(points[1],quadratic_expected[1]);near(points[2],points[0]);
    const auto wider_points=point_plan->evaluate_many({7,3,9,17,7});
    for(std::size_t i=0;i<wider_points.size();++i) near(wider_points[i],quadratic_expected[std::array<std::size_t,5>{7,3,9,17,7}[i]]);
#ifndef _WIN32
    // Uniform product input takes the fused phase path. Compare both
    // CPU optimizations against the original product/table route and gate oracle.
    if(ComputeExecutor::selected()==ComputeBackend::cpu) {
        const char* rx_old=std::getenv("CARRIER_PHASE_RX_DISTANCE");
        const char* fuse_old=std::getenv("CARRIER_PHASE_FUSE_INPUT");
        const std::optional<std::string> saved_rx=rx_old?std::optional<std::string>(rx_old):std::nullopt;
        const std::optional<std::string> saved_fuse=fuse_old?std::optional<std::string>(fuse_old):std::nullopt;
        std::vector<QuantumOperation> uniform_ops;
        for(Integer q=0;q<12;++q) uniform_ops.emplace_back(Gate::h(q));
        uniform_ops.emplace_back(quadratic_circuit.operations()[12]);
        for(Integer q=0;q<12;++q) uniform_ops.emplace_back(GateLibrary::make("rx",{q},{decimal("-0.43")}));
        auto uniform=QuantumCircuit(12).appended_many(uniform_ops);
        const std::vector<Integer> requested{4095,0,2048,17,17};
        const auto oracle=reference(uniform);
        setenv("CARRIER_PHASE_RX_DISTANCE","0",1);setenv("CARRIER_PHASE_FUSE_INPUT","0",1);
        const auto baseline=compile_slice_execution(uniform.compile())->evaluate_many(requested);
        setenv("CARRIER_PHASE_RX_DISTANCE","1",1);setenv("CARRIER_PHASE_FUSE_INPUT","1",1);
        const auto optimized=compile_slice_execution(uniform.compile())->evaluate_many(requested);
        for(std::size_t i=0;i<requested.size();++i) {
            near(optimized[i],oracle[detail::index(requested[i])]);
            const auto delta=(optimized[i]-baseline[i]).complex();using std::abs;
            const auto tolerance=sizeof(Complex)==8?decimal("0.0000001"):decimal("1e-70");
            CHECK(abs(delta.real)<tolerance);CHECK(abs(delta.imag)<tolerance);
        }
        const char* mode_old=std::getenv("CARRIER_PHASE_CPU_MODE");
        const std::optional<std::string> saved_mode=mode_old?std::optional<std::string>(mode_old):std::nullopt;
        for(const char* mode:{"points","full","auto"}) {
            setenv("CARRIER_PHASE_CPU_MODE",mode,1);
            const auto selected=compile_slice_execution(uniform.compile())->evaluate_many(requested);
            for(std::size_t i=0;i<requested.size();++i) near(selected[i],oracle[detail::index(requested[i])]);
        }
        setenv("CARRIER_PHASE_CPU_MODE","invalid",1);
        throws<std::invalid_argument>([&]{compile_slice_execution(uniform.compile())->evaluate_many(requested);});
        if(saved_mode) setenv("CARRIER_PHASE_CPU_MODE",saved_mode->c_str(),1);else unsetenv("CARRIER_PHASE_CPU_MODE");
        // Unequal RX angles must retain the general boundary product path.
        uniform=uniform.appended(GateLibrary::make("rx",{0},{decimal("0.17")}));
        const auto unequal_expected=reference(uniform);
        const auto unequal=compile_slice_execution(uniform.compile())->evaluate_many(requested);
        for(std::size_t i=0;i<requested.size();++i) near(unequal[i],unequal_expected[detail::index(requested[i])]);
        if(saved_rx) setenv("CARRIER_PHASE_RX_DISTANCE",saved_rx->c_str(),1);else unsetenv("CARRIER_PHASE_RX_DISTANCE");
        if(saved_fuse) setenv("CARRIER_PHASE_FUSE_INPUT",saved_fuse->c_str(),1);else unsetenv("CARRIER_PHASE_FUSE_INPUT");
    }
#endif
    // Compile eligibility itself allocates no exponential state. This tests
    // removal of the old amplitude cap without a large multiprecision run.
    std::vector<QuantumOperation> larger_ops;
    for(Integer q=0;q<21;++q) larger_ops.emplace_back(Gate::h(q));
    PhasePolynomial larger_phase;for(Integer mask=1;mask<64;++mask) larger_phase.angles[mask]=decimal("0.001");
    larger_ops.emplace_back(std::move(larger_phase));
    for(Integer q=0;q<21;++q) larger_ops.emplace_back(GateLibrary::make("rx",{q},{decimal("0.43")}));
    const auto larger=QuantumCircuit(21).appended_many(std::move(larger_ops));
    // Account for precision-specific workspace: float builds fit in the
    // default budget; the 100-digit build may need an explicit larger budget.
    if((Integer(1)<<21)*(3*sizeof(Complex))<=Integer(WorkspaceBudget::automatic()))
        CHECK(compile_slice_execution(larger));
    // Layer metadata must not force rebuilding the large factor graph.
    const AmplitudePlan layered(source.end_layer());
    const auto values=layered.evaluate_many(keys);for(std::size_t i=0;i<keys.size();++i) near(values[i],actual[i]);
    if constexpr(sizeof(Complex)==8) {
        // Cold point evaluation must agree with the independent butterfly path.
        // The former float sequential reduction drifted across millions of terms.
        std::vector<QuantumOperation> ops20;
        for(Integer q=0;q<20;++q) ops20.emplace_back(Gate::h(q));
        PhasePolynomial diagonal;
        for(Integer i=0;i<20;++i) for(Integer j=i+1;j<20;++j)
            diagonal.angles[(Integer(1)<<detail::index(i))|(Integer(1)<<detail::index(j))]=decimal("0.0007");
        ops20.emplace_back(diagonal);
        for(Integer q=0;q<20;++q) ops20.emplace_back(GateLibrary::make("rx",{q},{decimal("-1")}));
        const auto circuit20=QuantumCircuit(20).appended_many(std::move(ops20)).compile();
        const auto cold=compile_slice_execution(circuit20);CHECK(cold);
        const auto point=cold->evaluate(0).complex();
        const auto full=compile_slice_execution(circuit20)->amplitudes()[0];
        CHECK(abs(point.real-full.real)<decimal("0.00000002"));
        CHECK(abs(point.imag-full.imag)<decimal("0.00000002"));
    }

}
