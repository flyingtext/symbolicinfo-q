#include "carrier/common/execution/compute_backend.hpp"
#include "../../test_support.hpp"
#include "carrier/contraction/distribution/back/chain_phase_plan.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <iostream>
#include <numeric>
#include <random>
#include <cstdlib>
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
using namespace carrier;
namespace {
Real real(const char* s){return Number::decimal(s).real();}
void near(Real a,Real b){CHECK(abs(a-b)<Real(4096)*std::numeric_limits<Real>::epsilon()*(1+abs(b)));}
std::vector<Complex> dense(const QuantumCircuit& circuit) {
    const auto size=std::size_t(1)<<detail::index(circuit.qubits());
    std::vector<Complex> state(size);state[detail::index(circuit.basis())]={1,0};
    auto multiply=[](Complex a,Complex b){return Complex{Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};};
    for(const auto& op:circuit.operations()) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            CHECK(gate->targets().size()==1);const auto bit=std::size_t(1)<<detail::index(gate->targets()[0]);
            for(std::size_t key=0;key<size;++key)if(!(key&bit)) {
                const auto a=state[key],b=state[key|bit];
                for(std::size_t out=0;out<2;++out) {
                    const auto x=multiply(gate->matrix()[out*2].complex(),a),y=multiply(gate->matrix()[out*2+1].complex(),b);
                    state[out?key|bit:key]={Real(x.real+y.real),Real(x.imag+y.imag)};
                }
            }
        } else {
            const auto& phase=std::get<PhasePolynomial>(op);
            for(std::size_t key=0;key<size;++key) {
                Real angle=0;
                for(const auto& [mask,a]:phase.angles){Integer x=Integer(key)&mask;bool odd=false;while(x!=0){odd=!odd;x&=x-1;}angle+=odd?Real(-a):a;}
                state[key]=multiply(state[key],{Real(cos(angle)),Real(sin(angle))});
            }
        }
    }
    return state;
}
QuantumCircuit circuit(std::size_t n,const std::vector<std::size_t>& mapping,bool hyper=false) {
    auto result=QuantumCircuit(Integer(n));
    for(auto q:mapping)result=result.appended(Gate::h(Integer(q))).appended(Gate::phase(Integer(q),real("0.13")));
    PhasePolynomial p;
    for(std::size_t i=0;i<n;++i) {
        p.angles[Integer(1)<<mapping[i]]=real("0.17")*Real(i+1);
        if(i+1<n)p.angles[(Integer(1)<<mapping[i])|(Integer(1)<<mapping[i+1])]=real("0.21");
    }
    if(hyper)p.angles[(Integer(1)<<mapping[0])|(Integer(1)<<mapping[1])|(Integer(1)<<mapping[2])]=real("-0.37");
    result=result.appended(p);
    for(std::size_t i=0;i<n;++i)result=result.appended(GateLibrary::make(i%2?"rx":"ry",{Integer(mapping[i])},{real("0.63")}));
    return result;
}
void layered_components() {
    auto local=QuantumCircuit(2);auto source=QuantumCircuit(18);
    for(unsigned q=0;q<18;++q)source=source.appended(Gate::h(q));
    for(unsigned q=0;q<2;++q)local=local.appended(Gate::h(q));
    for(unsigned layer=0;layer<2;++layer) {
        PhasePolynomial phase;for(unsigned q=0;q<18;q+=2)phase.angles[Integer(3)<<q]=real("0.31");
        source=source.appended(phase);local=local.appended(PhasePolynomial{{{3,real("0.31")}}});
        for(unsigned q=0;q<18;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("0.47")}));
        for(unsigned q=0;q<2;++q)local=local.appended(GateLibrary::make("rx",{Integer(q)},{real("0.47")}));
    }
    const auto plan=ChainPhasePlan::compile(source);CHECK(plan);CHECK(plan->blocks()==9);
    CHECK(!ChainPhasePlan::compile(source,optimization::Policy{}.with("0177",false)));
    const auto batched=plan->sample_batch(std::min(std::size_t(4),plan->parallelism()),[](std::size_t,std::size_t,const Real& p){return p!=1 && (p==0 || Real(0.4)>=p);});
    const auto single=plan->sample([](std::size_t,const Real& p){return p!=1 && (p==0 || Real(0.4)>=p);});
    for(const auto& key:batched)CHECK(key==single);
    const auto state=dense(local);
    for(unsigned sample=0;sample<32;++sample) {
        const unsigned key=(sample*7919)%262144;Real probability=1,reference=1;
        const auto result=plan->sample([&](std::size_t q,const Real& p){const bool high=(key>>q)&1;probability*=high?Real(1-p):p;return high;});
        for(unsigned q=0;q<18;q+=2){const auto& z=state[(key>>q)&3];reference*=z.real*z.real+z.imag*z.imag;}
        CHECK(result==Integer(key));near(probability,reference);
    }
}
void shared_frontier_shots() {
    auto source=QuantumCircuit(18);for(unsigned q=0;q<18;++q)source=source.appended(Gate::h(q));
    PhasePolynomial phase;for(unsigned q=1;q<18;++q)phase.angles[(Integer(1)<<q)|1]=real("0.31");
    source=source.appended(phase);
    for(unsigned q=0;q<18;++q)source=source.appended(GateLibrary::make("rx",{Integer(q)},{real("0.47")}));
    const auto distribution=ContractionEngine().distribution(source);
    const auto plan=distribution.chain_sampling_plan();CHECK(plan);CHECK(plan->uses_vertex_frontier());
    auto copy=distribution;CHECK(copy.chain_sampling_plan()==plan);
    const auto count=std::min(std::size_t(8),plan->parallelism());
    std::vector<Integer> expected;
    std::vector<std::vector<std::pair<std::size_t,Real>>> probabilities(count);
    auto high=[](std::size_t shot,std::size_t q,const Real& p) {return p!=1 && (p==0 || Real(((shot*17+q*13)%101))/101>=p);};
    for(std::size_t i=0;i<count;++i)expected.push_back(plan->sample([&](std::size_t q,const Real& p) {
        probabilities[i].emplace_back(q,p);return high(i,q,p);
    }));
    std::vector<std::size_t> cursor(count);
    const auto actual=plan->sample_batch(count,[&](std::size_t i,std::size_t q,const Real& p) {
        const auto& saved=probabilities[i].at(cursor[i]++);
        if(saved.first!=q || saved.second!=p)throw std::runtime_error("shared frontier changed conditional probability");
        return high(i,q,p);
    });
    CHECK(actual==expected);for(auto n:cursor)CHECK(n==18);
    CHECK(plan->sample_batch(0,{}).empty());
    ConditionalSampler all(distribution,Integer(19)),chunked(distribution,Integer(19));
    const auto samples=all.sample(19).counts;
    auto pieces=chunked.sample(1).counts;for(const auto& [key,n]:chunked.sample(18).counts)pieces[key]+=n;
    CHECK(samples==pieces);
}
void probabilities() {
    for(bool hyper:{false,true}) {
        auto source=circuit(6,{4,0,5,2,1,3},hyper);auto plan=ChainPhasePlan::compile(source);CHECK(plan);
        const auto reference=dense(source);Real total=0;
        for(std::size_t key=0;key<reference.size();++key) {
            Real probability=1;
            const auto selected=plan->sample([&](std::size_t bit,const Real& zero) {bool high=(key>>bit)&1;probability*=high?Real(1-zero):zero;return high;});
            CHECK(selected==Integer(key));const auto z=reference[key];near(probability,Real(z.real*z.real+z.imag*z.imag));total+=probability;
        }
        near(total,1);
        CHECK(!ChainPhasePlan::compile(source.appended(Gate::cx(0,1))));
        CHECK(!ChainPhasePlan::compile(source.appended(PhasePolynomial{{{1,real("0.2")}}})));
    }
    // Disconnected components, isolated qubits, and unequal block widths.
    auto source=QuantumCircuit(5);for(int q=0;q<5;++q)source=source.appended(Gate::h(q));
    source=source.appended(PhasePolynomial{{{3,real("0.2")},{24,real("0.4")}}});
    for(int q=0;q<5;++q)source=source.appended(GateLibrary::make("ry",{Integer(q)},{real("0.42")}));
    auto plan=ChainPhasePlan::compile(source);CHECK(plan);CHECK(plan->blocks()>1);
    const auto reference=dense(source);
    for(std::size_t key=0;key<reference.size();++key) {
        Real probability=1;
        CHECK(plan->sample([&](std::size_t bit,const Real& zero){const bool high=(key>>bit)&1;probability*=high?Real(1-zero):zero;return high;})==Integer(key));
        const auto z=reference[key];near(probability,Real(z.real*z.real+z.imag*z.imag));
    }
    PhasePolynomial dense_phase;
    for(int a=0;a<40;++a)for(int b=a+1;b<40;++b)dense_phase.angles[(Integer(1)<<a)|(Integer(1)<<b)]=real("0.01");
    CHECK(!ChainPhasePlan::compile(QuantumCircuit(40).appended(dense_phase)));
    CHECK(!ChainPhasePlan::compile(QuantumCircuit(20)));
}
void vertex_frontier_probabilities() {
    bool used_frontier=false;
    for(bool hyper:{false,true})for(const std::vector<std::size_t> labels:{std::vector<std::size_t>{0,1,2,3,4,5,6,7},std::vector<std::size_t>{5,1,7,0,6,3,2,4}}) {
        auto source=QuantumCircuit(8);
        for(auto q:labels)source=source.appended(GateLibrary::make("ry",{Integer(q)},{real("0.8")})).appended(Gate::phase(Integer(q),real("0.13")));
        PhasePolynomial phase;
        for(int q=0;q<7;++q)phase.angles[(Integer(1)<<labels[q])|(Integer(1)<<labels[7])]=Real(q+1)*real("0.07");
        phase.angles[Integer(1)<<labels[7]]=real("-0.2");
        if(hyper)phase.angles[(Integer(1)<<labels[0])|(Integer(1)<<labels[1])|(Integer(1)<<labels[7])]=real("0.17");
        auto numeric=phase;numeric.angles[Integer(1)<<labels[0]]+=real("0.2");
        auto reference_source=source.appended(numeric);
        phase.exact_angles[Integer(1)<<labels[0]]=SymbolicReal::rational(Rational(1)/5);
        source=source.appended(phase);
        for(int q=0;q<8;++q) {
            const auto gate=GateLibrary::make(q%2?"rx":"ry",{Integer(labels[q])},{real("0.63")});
            source=source.appended(gate);reference_source=reference_source.appended(gate);
        }
        const auto reference=dense(reference_source);
        for(bool enabled:{false,true}) {
            const auto plan=ChainPhasePlan::compile(source,carrier::optimization::Policy{}.with("0177",enabled));CHECK(plan);
            if(!enabled)CHECK(!plan->uses_vertex_frontier());else used_frontier|=plan->uses_vertex_frontier();
            Real total=0;
            for(std::size_t key=0;key<reference.size();++key) {
                Real probability=1;
                CHECK(plan->sample([&](std::size_t bit,const Real& zero){const bool high=(key>>bit)&1;probability*=high?Real(1-zero):zero;return high;})==Integer(key));
                const auto z=reference[key];const Real expected=z.real*z.real+z.imag*z.imag;
                CHECK(abs(probability-expected)<Real(2048)*std::numeric_limits<Real>::epsilon()*std::max(real("0.0001"),expected));
                total+=probability;
            }
            near(total,1);
        }
    }
    CHECK(used_frontier);
    // A 70-bit star cannot fit the old bounded block layouts. Its Z-basis
    // distribution is analytically uniform, including logical keys above 64 bits.
    auto star=QuantumCircuit(70);PhasePolynomial star_phase;
    for(unsigned q=0;q<70;++q)star=star.appended(Gate::h(Integer(q)));
    for(unsigned q=0;q<69;++q)star_phase.angles[(Integer(1)<<q)|(Integer(1)<<69)]=real("0.11");
    star=star.appended(star_phase);
    const auto star_plan=ChainPhasePlan::compile(star);CHECK(star_plan);CHECK(star_plan->uses_vertex_frontier());
    const Integer high_key=(Integer(1)<<69)|(Integer(1)<<65)|Integer(5);
    CHECK(star_plan->sample([&](std::size_t bit,const Real& zero){near(zero,real("0.5"));return (high_key&(Integer(1)<<bit))!=0;})==high_key);

    auto wide=QuantumCircuit(18);PhasePolynomial phase;
    for(int q=0;q<18;++q)wide=wide.appended(Gate::h(q));
    for(int q=0;q<17;++q)phase.angles[(Integer(1)<<q)|(Integer(1)<<17)]=real("0.03");
    wide=wide.appended(phase);
    for(int q=0;q<18;++q)wide=wide.appended(GateLibrary::make("rx",{Integer(q)},{real("0.63")}));
    for(bool enabled:{false,true}) {
        const auto policy=carrier::optimization::Policy{}.with("0104",true).with("0177",enabled);
        auto distribution=ContractionEngine(policy).distribution(wide);
        const auto plan=distribution.chain_sampling_plan();CHECK(plan);CHECK(plan->uses_vertex_frontier()==enabled);
        if(enabled) {
            ConditionalSampler sampler(distribution,Integer(37));const auto samples=sampler.sample(8);
            Integer count=0;for(const auto& [key,value]:samples.counts){CHECK(key>=0 && key<(Integer(1)<<18));count+=value;}CHECK(count==8);
        }
    }
}
void relabelled_wide_graph() {
    std::vector<std::size_t> labels(81);std::iota(labels.begin(),labels.end(),0);
    std::mt19937 random(87);std::shuffle(labels.begin(),labels.end(),random);
    auto source=QuantumCircuit(81);for(std::size_t q=0;q<81;++q)source=source.appended(Gate::h(Integer(q)));
    PhasePolynomial phase;
    for(std::size_t col=0;col<8;++col)for(std::size_t a=0;a<9;++a)for(std::size_t b=0;b<9;++b)if(a!=b)
        phase.angles[(Integer(1)<<labels[a*9+col])|(Integer(1)<<labels[b*9+col+1])]=real("0.001");
    source=source.appended(phase);
    auto plan=ChainPhasePlan::compile(source);CHECK(plan);CHECK(plan->block_width()==9);CHECK(plan->blocks()==9);
    const auto disconnected=ChainPhasePlan::compile(QuantumCircuit(83).appended_many(source.operations()));
    CHECK(disconnected);CHECK(disconnected->block_width()==9);CHECK(disconnected->blocks()==11);
}
void dense_sampling_choice() {
    auto source=QuantumCircuit(6),reference_source=QuantumCircuit(6);
    for(unsigned q=0;q<6;++q){source=source.appended(Gate::h(q));reference_source=reference_source.appended(Gate::h(q));}
    PhasePolynomial phase,numeric;
    for(unsigned mask=1;mask<64;++mask){
        const Real angle=Real(mask)/4096;numeric.angles.emplace(mask,angle);
        if(mask&1)phase.angles.emplace(mask,angle);
        else phase.exact_angles.emplace(mask,SymbolicReal::rational(Rational(mask)/4096));
    }
    source=source.appended(phase);reference_source=reference_source.appended(numeric);
    for(unsigned q=0;q<6;++q){auto gate=GateLibrary::make("rx",{Integer(q)},{real("-0.7")});source=source.appended(gate);reference_source=reference_source.appended(gate);}
    ProbabilityContraction contraction(source,{});
    CHECK(contraction.prefer_phase_mass_sampling());CHECK(contraction.prefer_phase_mass_sampling());
    const auto reference=dense(reference_source);
    for(unsigned key=0;key<64;++key){const auto z=reference[key];near(contraction.mass(Predicate::subcube(63,key)),Real(z.real*z.real+z.imag*z.imag));}
    for(const auto* id:{"0101","0103"})CHECK(!ProbabilityContraction(source,{},optimization::Policy{}.with(id,false)).prefer_phase_mass_sampling());
    CHECK(!ProbabilityContraction(source.appended(Gate::cx(0,1)),{}).prefer_phase_mass_sampling());
    // Exercise the actual >16-qubit dispatch, including a declined dense backend.
    auto wide=QuantumCircuit(17);for(unsigned q=0;q<17;++q)wide=wide.appended(Gate::h(q));
    PhasePolynomial wide_phase;for(unsigned mask=1;mask<8192;++mask)wide_phase.angles.emplace(mask,Real((mask%31)+1)/65536);
    wide=wide.appended(wide_phase);for(unsigned q=0;q<17;++q)wide=wide.appended(GateLibrary::make("rx",{Integer(q)},{real("-0.7")}));
    // The estimate must not allocate a full-register alternative beyond budget.
    const char* previous=std::getenv("CARRIER_WORKSPACE_MIB");const std::optional<std::string> saved=previous?std::optional<std::string>(previous):std::nullopt;
    setenv("CARRIER_WORKSPACE_MIB","1",1);
    CHECK(!ProbabilityContraction(wide,{}).prefer_phase_mass_sampling());
    if(saved)setenv("CARRIER_WORKSPACE_MIB",saved->c_str(),1);else unsetenv("CARRIER_WORKSPACE_MIB");
    auto distribution=ContractionEngine().distribution(wide);
    CHECK(!distribution.chain_sampling_plan());CHECK(distribution.sampling_table());
    auto fallback=ContractionEngine(optimization::Policy{}.with("0103",false)).distribution(wide);
    CHECK(fallback.chain_sampling_plan());
    setenv("CARRIER_CHAIN_PHASE","invalid",1);
    throws<std::invalid_argument>([&]{distribution.chain_sampling_plan();});
    unsetenv("CARRIER_CHAIN_PHASE");
    ConditionalSampler sampler(distribution,Integer(123));
    const auto samples=sampler.sample(8);CHECK(samples.shots==8);
    Integer total=0;for(const auto& [key,count]:samples.counts){CHECK(key>=0 && key<(Integer(1)<<17));total+=count;}CHECK(total==8);
}
void integration() {
    std::vector<std::size_t> labels(18);std::iota(labels.begin(),labels.end(),0);
    auto source=circuit(18,labels);auto distribution=ContractionEngine().distribution(source);
    CHECK(distribution.chain_sampling_plan());
    CHECK(!distribution.conditioned(Predicate::subcube(1,0)).chain_sampling_plan());
    ConditionalSampler all(distribution,Integer(8)),chunked(distribution,Integer(8)),callbacks(distribution,Integer(8));
    const auto expected=all.sample(100).counts;
    auto first=chunked.sample(1).counts;for(const auto& [key,count]:chunked.sample(99).counts)first[key]+=count;
    CHECK(first==expected);
    Integer seen=0;const auto observed=callbacks.sample(100,[&](const Integer& count,const Integer& key){CHECK(count==++seen);CHECK(key>=0 && key<(Integer(1)<<18));});
    CHECK(observed.counts==expected);CHECK(seen==100);
    CHECK(all.sample(0).counts.empty());throws<std::invalid_argument>([&]{all.sample(-1);});
}
}
int main(int argc,char**){try{if(argc>1)ComputeExecutor::select(ComputeBackend::gpu);layered_components();shared_frontier_shots();probabilities();vertex_frontier_probabilities();relabelled_wide_graph();integration();dense_sampling_choice();std::cout<<checks<<" chain phase checks passed\n";}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
