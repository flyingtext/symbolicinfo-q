#include "carrier/contraction/deferred/middle/lifting/gauss_phase.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include "carrier/contraction/distribution/back/contraction_engine.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include "carrier/sampling/distribution/back/conditional_sampler.hpp"
#include <bit>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace carrier;
const std::array<std::pair<int,int>,8> octants{{{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1},{0,-1},{1,-1}}};
const Real tolerance=std::is_same_v<Real,float>?Number::decimal("1e-5").real():Number::decimal("1e-50").real();

void require(bool test,const char* label) {
    if(!test)throw std::runtime_error(label);
}
void close(Number got,Number expected) {
    const auto a=(got-expected).complex(),b=expected.complex();
    const Real error=std::max(abs(a.real),abs(a.imag)),reference=std::max(abs(b.real),abs(b.imag));
    if(error>tolerance*(reference==0?Real(1):reference)) {
        std::cerr<<"got "<<got.complex().real<<','<<got.complex().imag
                 <<" expected "<<b.real<<','<<b.imag<<'\n';
        throw std::runtime_error("statevector comparison");
    }
}
void integer_oracle(std::mt19937& rng) {
    for(int trial=0;trial<1000;++trial) {
        const unsigned n=rng()%13;
        GaussQuadratic q(n);
        q.constant=rng()%4;
        for(unsigned i=0;i<n;++i) {
            q.linear[i]=rng()%4;
            for(unsigned j=0;j<i;++j)if(rng()%2) {
                q.edges[i]|=Integer(1)<<j;q.edges[j]|=Integer(1)<<i;
            }
        }
        int re=0,im=0;
        for(unsigned x=0;x<(1U<<n);++x) {
            unsigned p=q.constant;
            for(unsigned i=0;i<n;++i)if((x>>i)&1) {
                p+=q.linear[i];
                for(unsigned j=0;j<i;++j)if(((x>>j)&1) && boost::multiprecision::bit_test(q.edges[i],j))p+=2;
            }
            const auto [a,b]=octants[2*(p&3)];re+=a;im+=b;
        }
        const auto result=q.sum();
        if(result.zero) require(re==0 && im==0,"zero integer sum");
        else {
            const auto [a,b]=octants[result.phase8];
            const auto scale=1<<(result.sqrt2_exponent/2);
            require((result.sqrt2_exponent&1)==(result.phase8&1) && a*scale==re && b*scale==im,"integer sum");
        }
    }
}

// Dense oracle applies the original gate matrices in circuit order and never
// uses the Walsh form, reducer, or affine rewriting.
std::vector<Number> dense(const QuantumCircuit& circuit) {
    const auto n=detail::index(circuit.qubits());
    std::vector<Number> state(std::size_t(1)<<n);
    state[detail::index(circuit.basis())]=1;
    for(const auto& op:circuit.operations()) {
        const auto& gate=std::get<Gate>(op);
        const auto d=std::size_t(1)<<gate.targets().size();
        std::vector<std::size_t> addresses(d);
        for(std::size_t i=0;i<d;++i)for(std::size_t bit=0;bit<gate.targets().size();++bit)
            if((i>>bit)&1)addresses[i]|=std::size_t(1)<<detail::index(gate.targets()[bit]);
        for(std::size_t k=0;k<state.size();++k)if((k&addresses.back())==0) {
            std::vector<Number> block(d);
            for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)
                block[i]=block[i]+gate.matrix()[i*d+j]*state[k|addresses[j]];
            for(std::size_t i=0;i<d;++i)state[k|addresses[i]]=std::move(block[i]);
        }
    }
    return state;
}

void iqp(std::mt19937& rng) {
    const auto off=optimization::Policy{}.with("0187",false);
    const auto on=optimization::Policy{}.with("0187",true);
    for(unsigned r=0;r<=6;++r) {
        // A full-rank bipartite base graph keeps reference amplitudes nonzero
        // even when a single character is shifted by a non-Clifford angle.
        const unsigned n=10;
        QuantumCircuit circuit(n,rng()%(1U<<n));
        for(unsigned q=0;q<n;++q)circuit=circuit.appended(Gate::h(q));
        for(unsigned q=0;q<n/2;++q) {
            circuit=circuit.appended(GateLibrary::make("cz",{q,q+n/2},{}));
            for(unsigned j=q+1;j<n/2;++j) if(rng()%2)
                circuit=circuit.appended(GateLibrary::make("cz",{q,j+n/2},{}));
        }
        for(unsigned q=0;q<r;++q)circuit=circuit.appended(GateLibrary::make(rng()%2?"t":"tdg",{q},{}));
        for(unsigned q=0;q<n;++q)circuit=circuit.appended(Gate::h(q));
        const auto reference=dense(circuit);
        const auto gauss=GaussPhasePlan::compile(circuit,on,GaussPhasePlan::Use::probability,false);
        require(gauss && gauss->rank()==r && gauss->terms()==r+(r&1),"IQP recognition and rank");
        const AmplitudePlan explicit_off(circuit,off),explicit_on(circuit,on);
        const auto probability_off=ContractionEngine(off).distribution(circuit);
        const auto probability_on=ContractionEngine(on).distribution(circuit);
        for(const unsigned width:{1U,3U,n}) {
            unsigned mask=0;
            while(std::popcount(mask)<int(width))mask|=1U<<(rng()%n);
            const unsigned key=rng()%(1U<<n),pattern=key&mask;
            close(gauss->amplitude(key),reference[key]);
            close(explicit_on.evaluate(key),reference[key]);
            close(explicit_off.evaluate(key),reference[key]);
            Real expected=0;
            for(unsigned y=0;y<(1U<<n);++y)if((y&mask)==pattern) {
                const auto z=reference[y].complex();expected+=z.real*z.real+z.imag*z.imag;
            }
            close(gauss->marginal(mask,pattern),expected);
            close(probability_on.marginal(mask,pattern),expected);
            close(probability_off.marginal(mask,pattern),expected);
        }
    }

    auto dependent=QuantumCircuit(4);
    for(unsigned bit=0;bit<4;++bit)dependent=dependent.appended(Gate::h(bit));
    dependent=dependent.appended(GateLibrary::make("t",{0},{})).appended(GateLibrary::make("t",{1},{}))
        .appended(Gate::cx(0,1)).appended(GateLibrary::make("t",{1},{})).appended(Gate::cx(0,1));
    for(unsigned bit=0;bit<4;++bit)dependent=dependent.appended(Gate::h(bit));
    const auto reduced=GaussPhasePlan::compile(dependent,on,GaussPhasePlan::Use::amplitude,false);
    require(reduced && reduced->rank()==2 && reduced->terms()==4,"dependent T characters");
    const auto dependent_reference=dense(dependent);
    for(unsigned key=0;key<dependent_reference.size();++key)
        close(reduced->amplitude(key),dependent_reference[key]);

    // Partial Hadamards, nonzero basis, and affine operations on both sides.
    auto circuit=QuantumCircuit(5,18).appended(Gate::cx(4,0)).appended(Gate::h(0))
        .appended(Gate::h(1)).appended(Gate::h(3)).appended(Gate::cx(1,2))
        .appended(Gate::x(3)).appended(GateLibrary::make("cz",{2,3},{}))
        .appended(GateLibrary::make("t",{3},{})).appended(Gate::cx(0,3))
        .appended(Gate::h(3)).appended(Gate::h(2)).appended(Gate::cx(3,4));
    const auto reference=dense(circuit);
    const auto gauss=GaussPhasePlan::compile(circuit,on,GaussPhasePlan::Use::probability,false);
    require(bool(gauss),"affine IQP recognition");
    for(unsigned key=0;key<reference.size();++key)close(gauss->amplitude(key),reference[key]);
    for(const unsigned mask:{1U,10U,21U,31U})for(unsigned key=0;key<32;++key)if((key&mask)==key) {
        Real expected=0;
        for(unsigned y=0;y<32;++y)if((y&mask)==key) {
            const auto z=reference[y].complex();expected+=z.real*z.real+z.imag*z.imag;
        }
        close(gauss->marginal(mask,key),expected);
    }
}
void sampling(std::size_t count) {
    const auto on=optimization::Policy{}.with("0187",true);
    const auto off=optimization::Policy{}.with("0187",false);
    constexpr unsigned n=10;
    QuantumCircuit circuit(n);
    for(unsigned q=0;q<n;++q)circuit=circuit.appended(Gate::h(q));
    for(unsigned q=0;q<4;++q)circuit=circuit.appended(GateLibrary::make("cz",{q,q+4},{}));
    for(unsigned q:{0U,8U,9U})circuit=circuit.appended(GateLibrary::make("t",{q},{}));
    for(unsigned q=0;q<n;++q)circuit=circuit.appended(Gate::h(q));
    const auto selected=GaussPhasePlan::compile(circuit,on,GaussPhasePlan::Use::probability);
    require(selected && selected->rank()==3,"sampler Gauss candidate");
    const auto reference=dense(circuit);
    auto error=[&](optimization::Policy policy,std::size_t shots) {
        ConditionalSampler sampler(ContractionEngine(policy).distribution(circuit),Integer(187));
        const auto sample=sampler.sample(Integer(shots));
        Real tv=0;
        for(std::size_t key=0;key<reference.size();++key) {
            const auto found=sample.counts.find(Integer(key));
            const Real weight=found==sample.counts.end()?Real(0):Real(found->second)/Real(shots);
            const auto z=reference[key].complex();
            tv+=abs(Real(weight-(z.real*z.real+z.imag*z.imag)))/2;
        }
        return tv;
    };
    const auto a=error(on,count),b=error(off,count);
    const auto limit=Real(2)*sqrt(Real(1U<<n)/Real(count));
    require(a<limit && b<limit,"sampled total variation");
    std::cout<<"samples per policy="<<count<<" TV on="<<a<<" off="<<b<<" limit="<<limit<<'\n';
}
} // namespace

int main(int argc,char** argv) {
    try {
        std::mt19937 rng(187);
        if(argc==2) {sampling(std::stoul(argv[1]));return 0;}
        integer_oracle(rng);
        iqp(rng);
        sampling(16384);
        std::cout<<"1000 integer Gauss sums, IQP ranks 0–6, and affine partial boundaries passed\n";
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
