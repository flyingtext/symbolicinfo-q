#include "carrier/contraction/deferred/middle/lifting/diagonal-accumulation/strategy.hpp"
#include "carrier/contraction/deferred/back/slice_reference_evaluator.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/individual/back/amplitude_evaluator.hpp"
#include <bit>
#include <complex>
#include <iostream>
#include <source_location>
using namespace carrier;
namespace {
void check(bool ok,std::source_location at=std::source_location::current()) {
    if(!ok)throw std::runtime_error("diagonal accumulation check at "+std::to_string(at.line()));
}
std::complex<double> number(const Number& n) {
    const auto c=n.complex();return {static_cast<double>(c.real),static_cast<double>(c.imag)};
}
// Independent dense gate/diagonal evaluator: no compiler or Walsh conversion.
std::vector<std::complex<double>> reference(const std::vector<QuantumOperation>& ops,unsigned width,unsigned input) {
    const unsigned n=1u<<width;
    std::vector<std::complex<double>> state(n);state[input]=1;
    for(const auto& op:ops) {
        if(const auto* gate=std::get_if<Gate>(&op)) {
            std::vector<std::complex<double>> next(n);
            const unsigned dim=1u<<gate->targets().size();
            for(unsigned x=0;x<n;++x) {
                unsigned column=0,cleared=x;
                for(unsigned j=0;j<gate->targets().size();++j) {
                    const auto q=gate->targets()[j].convert_to<unsigned>();
                    column|=((x>>q)&1u)<<j;cleared&=~(1u<<q);
                }
                for(unsigned row=0;row<dim;++row) {
                    unsigned y=cleared;
                    for(unsigned j=0;j<gate->targets().size();++j)
                        y|=((row>>j)&1u)<<gate->targets()[j].convert_to<unsigned>();
                    next[y]+=number(gate->matrix()[row*dim+column])*state[x];
                }
            }
            state=std::move(next);
        } else for(unsigned x=0;x<n;++x) {
            if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
                double angle=0;
                for(const auto& [mask,a]:phase->angles)angle+=(std::popcount((mask&x).convert_to<unsigned>())%2?-1:1)*static_cast<double>(a);
                for(const auto& [mask,a]:phase->exact_angles)angle+=(std::popcount((mask&x).convert_to<unsigned>())%2?-1:1)*static_cast<double>(a.evaluate());
                state[x]*=std::polar(1.0,angle);
            } else if(const auto* walsh=std::get_if<WalshDiagonal>(&op)) {
                std::complex<double> multiplier=0;
                for(const auto& [mask,c]:walsh->coefficients)multiplier+=(std::popcount((mask&x).convert_to<unsigned>())%2?-1.0:1.0)*number(c);
                state[x]*=multiplier;
            } else if(!std::get<QuantumFilter>(op).event.matches(x))state[x]=0;
        }
    }
    return state;
}
void equivalent(const std::vector<QuantumOperation>& source,const std::vector<QuantumOperation>& result,unsigned width) {
    for(unsigned x=0;x<(1u<<width);++x) {
        auto a=reference(source,width,x),b=reference(result,width,x);
        for(unsigned y=0;y<a.size();++y)check(std::abs(a[y]-b[y])<3e-5*(1+std::abs(a[y])));
    }
}
}
int main() {try {
    const auto on=optimization::Policy{},off=on.with("0178",false);
    auto run=[&](const std::vector<QuantumOperation>& ops,std::size_t budget=65536) {
        return optimization::AccumulateDiagonalOperations{}.execute({ops,on,budget});
    };
    const WalshDiagonal character{{{3,1}}};
    std::vector<QuantumOperation> repeated(128,character);
    check(run(repeated).empty());
    check(optimization::AccumulateDiagonalOperations{}.execute({repeated,off})==repeated);
    check(run(repeated,0)==repeated);
    check(run(repeated,1)==repeated);
    check(repeated.size()==128);
    const WalshDiagonal a{{{0,Real(0.5)},{1,Real(0.5)},{2,Real(0.5)},{3,Real(-0.5)}}};
    const WalshDiagonal other{{{0,Real(0.5)},{4,Real(0.5)},{8,Real(0.5)},{12,Real(-0.5)}}};
    // A*B expands to 16 coefficients before A*B*A*B contracts to identity.
    std::vector<QuantumOperation> expanding{a,other,a,other};
    check(run(expanding).empty());equivalent(expanding,run(expanding),4);
    std::vector<QuantumOperation> unprofitable{a,other};
    check(run(unprofitable)==unprofitable);
    for(std::size_t budget: {8u,32u,64u,128u})
        equivalent(expanding,run(expanding,budget),4);
    const auto theta=SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/8);
    std::vector<QuantumOperation> exact_single{Gate::phase(2,theta)};
    equivalent(exact_single,run(exact_single),3);
    for(const auto policy:{on.with("0075",false),on.with("0025",false),on.with("0052",false)})
        equivalent(exact_single,optimization::AccumulateDiagonalOperations{}.execute({exact_single,policy}),3);
    PhasePolynomial global;global.exact_angles[0]=SymbolicReal::pi();
    std::vector<QuantumOperation> global_only{global};
    check(!run(global_only).empty());equivalent(global_only,run(global_only),1);
    std::vector<QuantumOperation> exact_gates{Gate::phase(2,theta),Gate::z(0),Gate::phase(2,-theta),Gate::z(0)};
    check(run(exact_gates).empty());equivalent(exact_gates,run(exact_gates),3);
    std::vector<Number> diagonal(16,Number(0));
    diagonal[0]=1;diagonal[5]=-1;diagonal[10]=Number(Complex{0,1});diagonal[15]=Number(Complex{0,-1});
    std::vector<QuantumOperation> ordered{Gate({2,0},diagonal)};
    equivalent(ordered,run(ordered),3);
    PhasePolynomial phase;phase.exact_angles[1]=SymbolicReal::pi()*SymbolicReal::rational(Rational(1)/8);
    PhasePolynomial inverse;inverse.exact_angles[1]=-phase.exact_angles[1];
    std::vector<QuantumOperation> mixed{phase,character,Gate::z(2),inverse,character};
    auto reduced=run(mixed);check(reduced.size()<mixed.size());equivalent(mixed,reduced,3);
    check(run(reduced)==reduced);
    // A sum of Walsh coefficients must never replace a product of multipliers.
    std::vector<QuantumOperation> product{WalshDiagonal{{{0,1},{1,1}}},WalshDiagonal{{{0,1},{1,-1}}}};
    auto zero=run(product);check(zero.size()==1);check(std::get<WalshDiagonal>(zero[0]).coefficients.empty());
    equivalent(product,zero,1);
    // General complex nonunitary weights and global phase survive.
    std::vector<QuantumOperation> complex_ops{WalshDiagonal{{{0,Number(Complex{0,1})},{1,1}}},
        WalshDiagonal{{{0,2},{2,-1}}},PhasePolynomial{{{0,Real(0.25)}}}};
    equivalent(complex_ops,run(complex_ops),2);
    for(const QuantumOperation barrier:std::vector<QuantumOperation>{Gate::h(0),Gate::x(0),Gate::cx(0,1),QuantumFilter{Predicate::subcube(1,1)}}) {
        std::vector<QuantumOperation> ops{character,barrier,character};
        check(run(ops)==ops);equivalent(ops,run(ops),2);
    }
    auto layered=QuantumCircuit(2).appended(character).end_layer().appended(character).end_layer();
    auto layered_result=optimization::accumulate_diagonals(layered,on);
    check(layered_result.operations()==layered.operations());check(layered_result.layer_ends()==layered.layer_ends());
    // Arbitrary-width masks are never truncated to native integers.
    const Integer mask=(Integer(1)<<130)|1;
    std::vector<QuantumOperation> wide{WalshDiagonal{{{mask,1}}},WalshDiagonal{{{mask,1}}}};
    check(run(wide).empty());
    // Open operator, scale, residual, origin, and immutable source are preserved.
    SliceBoundary b;for(unsigned q=0;q<3;++q){b.inputs.push_back({Integer(q)});b.outputs.push_back({Integer(q+3)});}
    auto source=CarrierSlice::operations(b,mixed,{on},Number(Complex{0,1}),{Gate::x(1)},{99,{7,8}});
    auto rewrite=lift_diagonal_accumulation(source,65536);check(rewrite.replacement.has_value());
    check(rewrite.replacement->origin().revision==99);check(rewrite.replacement->residual()==source.residual());
    for(unsigned x=0;x<8;++x)for(unsigned y=0;y<8;++y)
        check(std::abs(number(SliceReferenceEvaluator::value(source,x,y))-number(SliceReferenceEvaluator::value(*rewrite.replacement,x,y)))<3e-5);
    check(std::get<OperationSlicePayload>(source.payload()).operations==mixed);
    // Real registry dispatch and ordinary public circuit compilation.
    bool registered=false;
    for(const auto& rule:circuit::Registry::rules())if(rule.id=="diagonal-accumulation-lifting") {
        registered=true;check(rule.transform(source,65536).replacement.has_value());
    }
    check(registered);
    auto circuit=QuantumCircuit(2).appended(Gate::h(0)).appended_many(repeated).appended(Gate::h(0));
    auto compiled=circuit.compile(on);
    for(unsigned key=0;key<4;++key) {
        check(std::abs(number(AmplitudePlan(compiled,on).evaluate(key))-(key==0?1.0:0.0))<3e-5);
    }
    std::vector<QuantumOperation> public_ops{Gate::h(0),Gate::h(2),Gate({2,0},diagonal),Gate::phase(2,theta),Gate::h(0)};
    const auto expected=reference(public_ops,3,0);
    for(const auto policy:{on,off}) {
        auto actual=QuantumCircuit(3).appended_many(public_ops).compile(policy);
        for(unsigned key=0;key<8;++key)
            check(std::abs(number(AmplitudePlan(actual,policy).evaluate(key))-expected[key])<3e-5);
    }
    std::cout<<"diagonal accumulation: independent operator oracle, ON/OFF, budgets, boundaries, wide masks, registry and compiler passed\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
