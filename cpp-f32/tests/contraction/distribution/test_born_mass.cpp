#include "../../test_support.hpp"
#include "carrier/common/numeric/born_mass.hpp"
#include "carrier/contraction/distribution/back/probability_contraction.hpp"
#include "carrier/representation/deferred/middle/product_state_sum.hpp"
#include <future>
#include <iostream>
#include <random>
using namespace carrier;
namespace {
void near(Real actual,Real expected) {
    const Real tolerance=std::numeric_limits<Real>::epsilon()*Real(1024)*(1+abs(expected));
    CHECK(abs(actual-expected)<=tolerance);
}
Real norm(const Number& value) {const auto z=value.complex();return z.real*z.real+z.imag*z.imag;}
void cancellation() {
    // The two Walsh terms interfere destructively at zero. The answer is 1/2,
    // although individual Gram entries are much larger than working precision.
    const Integer large=boost::multiprecision::pow(Integer(10),std::numeric_limits<Real>::digits10/2+10);
    auto circuit=QuantumCircuit(1).appended(Gate::h(0)).appended(
        WalshDiagonal{{{0,Number(large)},{1,Number(Integer(1-large))}}});
    const auto product=ProductStateSum::compile(circuit); CHECK(product.has_value());
    const Real expected=norm(Gate::h(0).matrix()[0]);
    near(product->mass(1,0).real(),expected);
    const Integer overflow_scale=boost::multiprecision::pow(Integer(10),25);
    const auto overflow=ProductStateSum::compile(QuantumCircuit(1).appended(Gate::h(0)).appended(
        WalshDiagonal{{{0,Number(overflow_scale)},{1,Number(Integer(1-overflow_scale))}}}));
    CHECK(overflow.has_value());near(overflow->mass(1,0).real(),expected);
    // Exact zeros also need cancellation recovery rather than signed roundoff.
    circuit=QuantumCircuit(1).appended(Gate::h(0)).appended(
        WalshDiagonal{{{0,Number(large)},{1,Number(-large)}}});
    const auto zero=ProductStateSum::compile(circuit); CHECK(zero.has_value());
    CHECK(zero->mass(1,0).is_zero());
    CHECK(zero->mass(1,2).is_zero());
}
void complex_cancellation() {
    // On binary32 the old Gram sum returned (-512,128) for a mass near 1/4.
    const auto circuit=QuantumCircuit(2).appended(Gate::h(0)).appended(Gate::h(1)).appended(
        WalshDiagonal{{{0,Complex{84000,52000}}, {1,Complex{11000,-91000}},
                       {2,Complex{38000,-72000}}, {3,Complex{-132999,111000}}}});
    const auto product=ProductStateSum::compile(circuit);CHECK(product.has_value());
    const Real h2=norm(Gate::h(0).matrix()[0]),expected=h2*h2;
    const auto mass=product->mass(3,0).complex();CHECK(mass.imag==0);near(mass.real,expected);
    ProbabilityContraction plan(circuit,{});
    near(plan.mass(Predicate::subcube(3,0)),expected);
    const auto split=plan.split(Predicate::subcube(3,0),0);
    near(split[0],expected);CHECK(split[1]==0);
    const auto conditional=plan.conditional_split(Predicate::subcube(3,0),0);
    CHECK(conditional[0]>0);CHECK(conditional[1]==0);
}

void tiny_prefix() {
    auto circuit=QuantumCircuit(200);
    for(int bit=0;bit<200;++bit) circuit=circuit.appended(Gate::h(bit));
    const auto product=ProductStateSum::compile(circuit);CHECK(product.has_value());
    const Integer mask=(Integer(1)<<198)-1;
    const auto pair=product->exact_conditional_split(mask,0,198);
    near(pair[0],Number::decimal("0.5").real());near(pair[1],Number::decimal("0.5").real());
    throws<std::out_of_range>([&]{product->exact_conditional_split(mask,0,200);});
}

void queries() {
    std::mt19937 rng(1977);
    for(int trial=0;trial<12;++trial) {
        auto circuit=QuantumCircuit(3);
        std::vector<Number> state(8);state[0]=1;
        auto apply=[&](Gate gate) {
            std::vector<Number> next(8);
            const std::size_t dim=std::size_t(1)<<gate.targets().size();
            std::size_t mask=0;for(const auto& q:gate.targets())mask|=std::size_t(1)<<q.convert_to<std::size_t>();
            for(std::size_t in=0;in<8;++in) for(std::size_t row=0;row<dim;++row) {
                std::size_t col=0,out=in&~mask;
                for(std::size_t j=0;j<gate.targets().size();++j) {
                    const auto q=gate.targets()[j].convert_to<std::size_t>();
                    col|=((in>>q)&1)<<j;out|=((row>>j)&1)<<q;
                }
                next[out]=next[out]+gate.matrix()[row*dim+col]*state[in];
            }
            state=std::move(next);circuit=circuit.appended(std::move(gate));
        };
        for(int layer=0;layer<8;++layer) {
            for(int q=0;q<3;++q) {
                apply(Gate::h(q));
                apply(Gate::phase(q,Number::decimal(std::to_string(int(rng()%200)-100)).real()/Real(37)));
            }
            apply(Gate::cx(layer%3,(layer+1)%3));
        }
        // Filtered and unfiltered circuits exercise different graph reductions.
        std::vector<Predicate> conditions;
        if(trial%2) conditions.push_back(Predicate::subcube(1,trial%4==1?0:1));
        ProbabilityContraction plan(circuit,conditions);
        auto oracle=[&](Integer mask,Integer pattern) {
            Real result=0;
            for(int key=0;key<8;++key) if((Integer(key)&mask)==pattern &&
                (conditions.empty() || conditions[0].matches(key))) result+=norm(state[key]);
            return result;
        };
        near(plan.mass(Predicate::every()),oracle(0,0));
        for(int mask=0;mask<8;++mask) for(int pattern=0;pattern<8;++pattern) if((pattern&mask)==pattern) {
            const auto parent=Predicate::subcube(mask,pattern);
            near(plan.mass(parent),oracle(mask,pattern));
            const int bit=trial%3,flag=1<<bit;
            const Real left=(mask&flag)&&(pattern&flag)?Real(0):oracle(mask|flag,pattern&~flag);
            const Real right=(mask&flag)&&!(pattern&flag)?Real(0):oracle(mask|flag,pattern|flag);
            const auto split=plan.split(parent,bit);near(split[0],left);near(split[1],right);
            const auto conditional=plan.conditional_split(parent,bit);
            if(left+right>Real(0)) {
                CHECK(conditional[0]+conditional[1]>0);
                near(conditional[0]/(conditional[0]+conditional[1]),left/(left+right));
            } else {near(conditional[0],0);near(conditional[1],0);}
        }
        for(const auto& event:{Predicate::parity(3),Predicate::between(1,6),Predicate::modulo(3,1)}) {
            Real expected=0;std::array<Real,2> branches{0,0};
            for(int key=0;key<8;++key) if(event.matches(key) &&
                (conditions.empty() || conditions[0].matches(key))) {
                expected+=norm(state[key]);branches[key&1]+=norm(state[key]);
            }
            near(plan.mass(event),expected);
            const auto split=plan.split(event,0);near(split[0],branches[0]);near(split[1],branches[1]);
        }
        auto concurrent=std::async(std::launch::async,[&]{return plan.mass(Predicate::subcube(3,1));});
        near(plan.mass(Predicate::subcube(3,2)),oracle(3,2));near(concurrent.get(),oracle(3,1));
        throws<std::out_of_range>([&]{plan.conditional_split(Predicate::every(),3);});
    }
}
}
int main() {
    try {
        cancellation();complex_cancellation();tiny_prefix();queries();
        throws<InvalidBornMass>([]{checked_born_mass(Number(-1),"test");});
        throws<InvalidBornMass>([]{checked_born_mass(Number(Complex{0,1}),"test");});
        std::cout<<checks<<" Born mass checks passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
