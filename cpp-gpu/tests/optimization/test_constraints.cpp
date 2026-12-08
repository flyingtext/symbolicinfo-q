#include "carrier/contraction/individual/middle/query_peeler.hpp"
#include "carrier/contraction/individual/back/point_evaluator.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include "carrier/carrier.hpp"
#include "carrier/contraction/deferred/middle/support_reducer.hpp"
#include "carrier/contraction/deferred/middle/equivalence_reducer.hpp"
#include "carrier/contraction/deferred/middle/functional_reducer.hpp"
#include "carrier/contraction/deferred/middle/lifting/factor_network_compiler.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/dynamics/deferred/front/carrier_session.hpp"
#include "carrier/dynamics/deferred/front/factor_network_session.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <future>
#include <iostream>
#include <source_location>
using namespace carrier;
using optimization::Policy;
void check(bool value,std::source_location where=std::source_location::current()) {
    if(!value) throw std::runtime_error("constraint module check at line "+std::to_string(where.line()));
}
void near(const Number& a,const Number& b) {
    const auto delta=(a-b).complex(), ref=b.complex();
    using std::abs;
    const Real tolerance=std::max(Number::decimal("1e-60").real(),Real(512)*std::numeric_limits<Real>::epsilon());
    check(abs(delta.real)+abs(delta.imag)<=tolerance*(1+abs(ref.real)+abs(ref.imag)));
}
bool same(const std::vector<Factor>& a,const std::vector<Factor>& b) {
    return a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin(),[](const auto& x,const auto& y){
        return x.variables==y.variables && x.entries==y.entries && x.spectrum==y.spectrum;
    });
}
// Exhaustive original tensor definition, independent of reducers and contraction.
Number oracle(const std::vector<Factor>& factors,const std::map<Integer,bool>& fixed={}) {
    std::set<Integer> axes;
    for(const auto& f:factors)axes.insert(f.variables.begin(),f.variables.end());
    for(const auto& [v,bit]:fixed) { (void)bit;axes.insert(v); }
    std::vector<Integer> variables(axes.begin(),axes.end());
    check(variables.size()<12);
    Number total=0;
    for(std::size_t assignment=0;assignment<(std::size_t(1)<<variables.size());++assignment) {
        auto bit=[&](const Integer& v){return bool((assignment>>(std::lower_bound(variables.begin(),variables.end(),v)-variables.begin()))&1);};
        bool allowed=true;for(const auto& [v,value]:fixed)allowed &= bit(v)==value;
        if(!allowed)continue;
        Number product=1;
        for(const auto& f:factors) {
            Integer key=0;for(std::size_t p=0;p<f.variables.size();++p)if(bit(f.variables[p]))key|=Integer(1)<<p;
            Number value=0;
            if(f.spectrum)for(const auto& [mask,coefficient]:*f.spectrum) {
                Integer active=key&mask;bool odd=false;
                while(active!=0){active&=active-1;odd=!odd;}
                value=value+(odd?-coefficient:coefficient);
            } else if(auto it=f.entries.find(key);it!=f.entries.end())value=it->second;
            product=product*value;
        }
        total=total+product;
    }
    return total;
}
Policy switches(unsigned mask) {
    return Policy{}.with("0041",mask&4).with("0037",mask&1).with("0136",mask&4).with("0046",mask&2).with("0134",mask&1).with("0050",mask&4).with("0052",mask&2).with("0169",mask&1).with("0079",mask&2).with("0078",mask&4).with("0159",mask&1).with("0156",mask&2).with("0157",mask&4).with("0158",mask&1).with("0155",mask&2).with("0163",mask&4).with("0003",mask&2).with("0001",mask&1).with("0000",mask&1).with("0005",mask&2).with("0027",mask&4).with("0006",mask&1).with("0047",mask&2).with("0049",mask&2).with("0140",mask&4).with("0107",mask&1).with("0108",mask&2).with("0048",mask&1).with("0164",mask&4);
}
std::vector<Factor> reduce(std::vector<Factor> input,const std::set<Integer>& kept,const Policy& policy) {
    return SupportReducer::reduce(FunctionalReducer::reduce(EquivalenceReducer::reduce(input,kept,policy),kept,policy),policy);
}
int main() {
 try {
    // Consumer plans own the policy after construction; alternate snapshots.
    for (bool enabled : {true,false,true}) {
        auto policy = Policy{}.with("0004",enabled);
        CarrierMap map;
        for (unsigned key=0;key<8;++key) map.set(key,1);
        map = map.with_optimizations(policy);
        map.modulate(Predicate::modulo(4,1),2,Arithmetic::multiply);
        for (unsigned key=0;key<8;++key) near(map.at(key),Number(key%4==1?2:1));
        for (const auto& [key,value]:map.items()) near(value,Number(key%4==1?2:1));
        auto materialized=map.materialize();
        for (unsigned key=0;key<8;++key) near(materialized.at(key),map.at(key));
        ContractionEngine engine(policy);
        near(engine.sum(map,Predicate::modulo(4,1)),4);
        near(Number(engine.mass(map,WeightSemantics::nonnegative_weights,{Predicate::modulo(-4,-3)})),4);
        auto distribution=engine.distribution(map,WeightSemantics::nonnegative_weights);
        near(Number(distribution.probability(Predicate::modulo(4,1))),Number(4)/Number(10));
        auto circuit=QuantumCircuit(3).appended(QuantumFilter{Predicate::modulo(4,1)});
        QueryPeeler peeler(circuit,policy);
        check(peeler.removed()==1);
        for(unsigned key=0;key<8;++key) near(peeler.resolve(key).factor,key%4==1?1:0);
    }

    // Scalar predicate reference uses signed floor-remainder, including wide keys.
    for (bool enabled : {true, false, true}) {
        const auto policy = Policy{}.with("0004", enabled);
        const Integer huge = Integer(1) << 140;
        for (const Integer& modulus : std::vector<Integer>{1,-1,2,-2,3,-3,8,-8,huge,-huge}) {
            for (const Integer& key : std::vector<Integer>{-huge-1,-huge,-9,-1,0,1,9,huge,huge+1}) {
                Integer expected = key % modulus;
                if (expected != 0 && ((expected < 0) != (modulus < 0))) expected += modulus;
                for (const Integer& remainder : std::vector<Integer>{expected,expected-1,expected+1}) {
                    auto event = Predicate::modulo(modulus,remainder);
                    check(event.matches(key,policy) == (remainder == expected));
                    std::vector<Operation> ops{ValueTransform{event,2,3}};
                    auto forward = PointEvaluator::forward(ops,key,5,policy);
                    near(forward.second,remainder == expected ? Number(13) : Number(5));
                    auto reverse = PointEvaluator::resolve(ops,key,policy);
                    near(reverse.scale*5+reverse.offset,forward.second);
                    check(ContractionEngine::matches(key,{event},policy) == (remainder == expected));
                }
            }
        }
    }

    // 0004: graph lowering must really choose unary bits or remainder states.
    for (bool enabled : {true, false, true}) {
        const auto policy = Policy{}.with("0004", enabled);
        for (int modulus : {1, 2, 4, 3, -1, -2, -4, -3, 8, -8, 16, -16}) {
            for (int residue = -9; residue <= 9; ++residue) {
                const auto event = Predicate::modulo(modulus, residue);
                const auto base = FactorGraph::ket_open(QuantumCircuit(3), policy);
                const auto observation = base.observations({event});
                const bool normalized = modulus > 0 ? residue >= 0 && residue < modulus
                                                    : residue <= 0 && residue > modulus;
                if (normalized && (modulus == 2 || modulus == -2 || modulus == 4 || modulus == -4)) {
                    if (enabled) {
                        check(observation.factors().size() == (std::abs(modulus) == 2 ? 1u : 2u));
                        for (const auto& f : observation.factors()) check(f.variables.size() == 1);
                    } else {
                        check(observation.factors().size() == (std::abs(modulus) == 2 ? 5u : 7u));
                    }
                }
                for (unsigned key = 0; key < 8; ++key) {
                    int remainder = int(key) % modulus;
                    if (remainder && ((remainder < 0) != (modulus < 0))) remainder += modulus;
                    std::map<Integer, bool> fixed;
                    for (unsigned q = 0; q < 3; ++q) fixed.emplace(base.outputs()[q], bool(key & (1u << q)));
                    near(oracle(observation.factors(), fixed), Number(remainder == residue));
                }
            }
        }
        // Modulus wider than the register stays on the bounded equality path.
        const auto wide = FactorGraph::ket_open(QuantumCircuit(3), policy);
        for (const Integer modulus : {Integer(Integer(1) << 140), Integer(-(Integer(1) << 140))}) {
            const auto event = Predicate::modulo(modulus, 0);
            auto observation = wide.observations({event});
            check(observation.factors().size() == 3);
            near(oracle(observation.factors()), 1);
        }
    }

    const Integer a=(Integer(1)<<90),b=a+1,c=a+2,d=a+3;
    const std::vector<Factor> support={{{a},{{1,1}}},{{a,b},{{0,2},{1,3},{2,5},{3,7}}},{{a,b},{},std::map<Integer,Number>{{0,4},{1,2},{3,1}}}};
    const std::vector<Factor> equality={{{a,b},{{0,1},{3,1}}},{{a},{{0,2},{1,5}}}};
    const std::vector<Factor> functional={{{a,b,c},{{0,1},{3,1},{5,1},{6,1}}},{{c},{{0,2},{1,5}}}};
    check(same(SupportReducer::reduce(support,switches(0)),support));
    check(!same(SupportReducer::reduce(support,switches(1)),support));
    check(same(EquivalenceReducer::reduce(equality,{b},switches(0)),equality));
    check(!same(EquivalenceReducer::reduce(equality,{b},switches(2)),equality));
    check(same(FunctionalReducer::reduce(functional,{a,b},switches(0)),functional));
    check(!same(FunctionalReducer::reduce(functional,{a,b},switches(4)),functional));
    const auto defaults=switches(0),overrides=Policy{}.with("0005",true).with_defaults(defaults);
    check(!overrides.enabled("0000") && overrides.enabled("0005") && !overrides.enabled("0027"));
    check(defaults==switches(0));
    for(bool search:{false,true})for(bool cached:{false,true}) {
        const auto policy=Policy{}.with("0006",search).with("0047",cached);
        const auto compacted=ContractionPlan::compact({AdaptiveFactor(Factor{{a},{{0,Number(Real(0.25))},{1,Number(Real(0.5))}}})},3,policy);
        Number value=1;for(const auto& factor:compacted)value=value*factor.at(0);
        near(value,Number(Real(0.75)));
    }
    // Contradictions, isolated equality components, retained endpoints, Walsh,
    // partial functions, nonfunctional relations and wide semantic variable IDs.
    std::vector<std::pair<std::vector<Factor>,std::set<Integer>>> cases={
      {support,{b}}, {equality,{b}}, {equality,{a,b}}, {functional,{a,b}},
      {{{{a},{{0,1}}},{{a},{{1,1}}}},{}},
      {{{{a,b},{{0,1},{3,1}}},{{a,b},{{1,1},{2,1}}}},{}},
      {{{{a,b},{{0,1},{3,1}}}},{}},
      {{{{a,b,c},{{0,1},{5,1}}},{{c},{{0,2},{1,5}}}},{a,b}},
      {{{{a,b,c},{{0,1},{4,1},{5,2}}},{{c,d},{{0,1},{1,2},{2,3},{3,4}}}},{a,b}}
    };
    for(bool direct:{true,false,true})for(const auto& [input,kept]:cases)for(unsigned choice=0;choice<8;++choice) {
        const auto policy=switches(choice).with("0024",direct);
        const auto result=reduce(input,kept,policy);
        for(unsigned key=0;key<(1u<<kept.size());++key) {
            std::map<Integer,bool> fixed;unsigned position=0;for(const auto& v:kept)fixed[v]=(key>>(position++))&1;
            near(oracle(result,fixed),oracle(input,fixed));
        }
        const auto graph=FactorGraph::from_factors(input,{kept.begin(),kept.end()});
        FactorContraction contraction(graph,RepresentationPolicy{.optimizations=policy});
        near(contraction.contracted().result(),oracle(input));
        const auto frontier=FactorContraction::prepare_queries(graph,2,false,policy);
        near(frontier.contracted().result(),oracle(input));
        std::vector<AdaptiveFactor> raw;for(const auto& factor:input)raw.emplace_back(factor);
        FactorNetworkOptions options;options.mode=FactorNetworkMode::enabled;options.force_conditioning=true;options.max_depth=2;
        const auto sliced=FactorNetworkCompiler::compile(FactorNetwork(raw,{},policy),{},options,{});
        near(sliced.amplitude(),oracle(input));
    }
    // Prove that the constructor selects OFF before adaptive/elimination passes.
    const auto graph=FactorGraph::from_factors(equality,{b});
    const auto before=FactorContraction(graph,RepresentationPolicy{false,false,0,4,switches(0)});
    const auto after=FactorContraction(graph,RepresentationPolicy{false,false,0,4,switches(2)});
    check(before.factors()[0].variables().size()==2);
    check(std::none_of(after.factors().begin(),after.factors().end(),[&](const auto& f){return std::find(f.variables().begin(),f.variables().end(),a)!=f.variables().end();}));
    // Enter the float-specific recursive route (the former policy reset).
    Factor wide;for(unsigned q=0;q<17;++q)wide.variables.push_back(a+q);
    for(unsigned key=0;key<64;++key)wide.entries.emplace(Integer(key),Number(Real(0.5)));
    std::vector<AdaptiveFactor> numeric_input{AdaptiveFactor(wide),AdaptiveFactor(Factor{{a},{{0,1}}})};
    for(unsigned choice=0;choice<8;++choice) {
        const auto policy=switches(choice).with("0007",bool(choice&1));
        ContractionPlan::FloatSession numeric(policy);check(numeric.optimizations()==policy);
        ContractionPlan::FloatStats stats;
        const auto value=ContractionPlan::floating_sum(numeric_input,2,16*1024*1024,&stats,&numeric,nullptr);
        if(!value || !stats.granular_splits)std::cerr<<"granular fixture choice="<<choice<<" has_value="<<bool(value)<<" splits="<<stats.granular_splits<<"\n";
        check(bool(value) && stats.granular_splits>0);near(*value,Number(16));
    }
    // Twenty physical qubits enter the wide boundary/scalar/batch fallback.
    auto wide_carrier=Carrier::quantum(20);auto wide_session=wide_carrier.session();
    for(unsigned q=0;q<10;++q)wide_session.gate(Gate::h(q));
    for(unsigned q=0;q<10;++q)wide_session.gate(Gate::cx(q,q+10));
    wide_session.gate("s",{0});
    wide_session.compile();const auto wide_state=wide_session.snapshot();
    check(!compile_slice_execution(wide_state.circuit()));
    check(!ProductStateSum::compile(wide_state.circuit()));
    const std::vector<Integer> wide_keys{0,(Integer(1)<<20)-1,1,(Integer(1)<<10)|1,0};
    for(bool identities:{true,false,true})for(unsigned choice:{0u,7u})for(bool cache:{false,true}) {
        const auto selected=wide_state.with_optimizations(switches(choice).with("0007",cache).with("0028",identities));
        const auto result=selected.amplitudes(wide_keys);
        for(unsigned i=0;i<wide_keys.size();++i) {
            const Number expected=i==2?Number(0):((wide_keys[i]&1)!=0?Number(Complex{0,Real(0.03125)}):Number(Real(0.03125)));
            near(result[i],expected);near(selected.amplitude(wide_keys[i]),expected);
        }
    }
    // Circuit oracle uses original gate matrices rather than any compiler.
    std::vector<Gate> gates={Gate::h(0),Gate::h(1),Gate::cx(0,2),GateLibrary::make("ry",{1},{Real(0.37)}),Gate::cx(1,2),Gate::h(0)};
    std::vector<Number> amplitudes(8);amplitudes[0]=1;
    auto state=Carrier::quantum(3);auto session=state.session();
    for(const auto& gate:gates) {
        session.gate(gate);
        const auto& targets=gate.targets();const auto matrix=gate.matrix();
        std::vector<Number> next(8);
        for(unsigned input=0;input<8;++input) {
            unsigned column=0,base=input;
            for(unsigned p=0;p<targets.size();++p){unsigned q=targets[p].convert_to<unsigned>();column|=((input>>q)&1)<<p;base&=~(1u<<q);}
            const unsigned width=1u<<targets.size();
            for(unsigned row=0;row<width;++row){unsigned output=base;for(unsigned p=0;p<targets.size();++p)output|=((row>>p)&1)<<targets[p].convert_to<unsigned>();next[output]=next[output]+matrix[row*width+column]*amplitudes[input];}
        }
        amplitudes=std::move(next);
    }
    session.compile();const auto snapshot=session.snapshot();
    auto run=[&](unsigned choice) {
        const auto policy=switches(choice);const auto selected=snapshot.with_optimizations(policy);
        const auto distribution=selected.distribution();
        check(selected.factor_network(0).optimizations()==policy);
        for(unsigned key=0;key<8;++key) {
            near(selected.amplitude(key),amplitudes[key]);
            auto slices=selected.factor_network(key).session();near(slices.compile().amplitude(),amplitudes[key]);
            const auto z=amplitudes[key].complex();near(Number(distribution.marginal(7,key)),Number(Real(z.real*z.real+z.imag*z.imag)));
            near(Number(FactorContraction::mass(snapshot.circuit(),{Predicate::subcube(7,key)},policy)),Number(Real(z.real*z.real+z.imag*z.imag)));
        }
    };
    for(unsigned choice=0;choice<8;++choice)run(choice);
    auto left=std::async(std::launch::async,[&]{run(0);});auto right=std::async(std::launch::async,[&]{run(7);});left.get();right.get();
    // Exercise the dedicated phase-trace frontier with each policy.
    QuantumCircuit phase(3);for(unsigned q=0;q<3;++q)phase=phase.appended(Gate::h(q));
    PhasePolynomial polynomial;polynomial.angles[3]=Real(0.17);polynomial.angles[6]=Real(-0.31);phase=phase.appended(polynomial);
    for(unsigned q=0;q<3;++q)phase=phase.appended(GateLibrary::make("rx",{q},{Real(0.23)}));
    std::array<Number,4> expected_mass{};
    const auto rx=GateLibrary::make("rx",{0},{Real(0.23)}).matrix();
    const Number normalization=Gate::h(0).matrix()[0]*Gate::h(0).matrix()[0]*Gate::h(0).matrix()[0];
    for(unsigned output=0;output<8;++output) {
        Number value=0;
        for(unsigned input=0;input<8;++input) {
            const Real angle=Real(((input&1)!=((input>>1)&1))?-0.17:0.17)+Real((((input>>1)&1)!=((input>>2)&1))?0.31:-0.31);
            Number term=normalization*Number(Complex{Real(cos(angle)),Real(sin(angle))});
            for(unsigned q=0;q<3;++q)term=term*rx[((output>>q)&1)*2+((input>>q)&1)];
            value=value+term;
        }
        const auto z=value.complex();expected_mass[output&3]=expected_mass[output&3]+Number(Real(z.real*z.real+z.imag*z.imag));
    }
    for(unsigned choice=0;choice<8;++choice){const auto trace=PhaseTracePlan::compile(phase,switches(choice));check(bool(trace));for(unsigned key=0;key<4;++key)near(Number(trace->mass(3,key)),expected_mass[key]);}
    std::cout<<"constraint modules: 8 policies, independent tensor/gate oracles, slices and concurrent snapshots passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
