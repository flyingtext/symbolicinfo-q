#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
namespace carrier {
namespace {Complex trace_mul(const Complex& a,const Complex& b){return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}Complex trace_conjugated(const Complex& a){return {a.real,Real(-a.imag)};}Real trace_norm(const Complex& a){return a.real*a.real+a.imag*a.imag;}}
FactorGraph PhaseTracePlan::reduced_graph(const Integer& observed) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(observed<0 || (observed&~register_mask_)!=0)throw std::out_of_range("phase trace observation outside register");
    std::call_once(phase_once_,[&]{rotations_=phases_.trigonometric_terms(optimizations_);});
    const auto n=input_.size();
    Integer next=n;
    std::vector<Integer> bra(n),outputs;
    std::vector<Factor> factors;
    for(std::size_t q=0;q<n;++q) {
        if(!bits.test(observed,q)) {
            bra[q]=q;
            factors.push_back({{Integer(q)},{{0,Number(trace_norm(input_[q][0]))},{1,Number(trace_norm(input_[q][1]))}}});
        } else {
            bra[q]=next++;outputs.push_back(next++);
            // Keep the two boundary amplitudes factored. Once the output is
            // assigned they become independent unary factors, not a spurious
            // ket/bra edge. In particular, a fully assigned Born graph splits
            // into an amplitude graph and its conjugate.
            Factor ket{{Integer(q),outputs.back()},{}},back{{bra[q],outputs.back()},{}};
            for(std::size_t out=0;out<2;++out)for(std::size_t a=0;a<2;++a) {
                const auto value=trace_mul(output_[q][out*2+a],input_[q][a]);
                if(value.real!=0 || value.imag!=0) {
                    ket.entries.emplace(Integer(a+2*out),Number(value));
                    back.entries.emplace(Integer(a+2*out),Number(trace_conjugated(value)));
                }
            }
            factors.push_back(std::move(ket));factors.push_back(std::move(back));
        }
    }
    for(const auto& [mask,rotation]:rotations_) {
        // The same diagonal unitary on both sides of a trace cancels exactly.
        if((mask&observed)==0)continue;
        for(bool back:{false,true}) {
            Factor factor;Integer rest=mask;
            while(rest!=0) {
                const auto q=boost::multiprecision::lsb(rest);rest&=rest-1;
                factor.variables.push_back(back?bra[q]:Integer(q));
            }
            factor.spectrum=std::map<Integer,Number>{{0,Number(rotation.real)},
                {(Integer(1)<<factor.variables.size())-1,Number(Complex{0,back?Real(-rotation.imag):rotation.imag})}};
            factors.push_back(std::move(factor));
        }
    }
    return FactorGraph::from_factors(std::move(factors),std::move(outputs),optimizations_);
}
}
