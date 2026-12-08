#include "representation/individual/back/numeric-bit-operations/strategy.hpp"
#include "contraction/distribution/back/phase-trace/strategy.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/contraction/distribution/back/factor_contraction.hpp"
#include "carrier/common/numeric/born_mass.hpp"
#include "carrier/contraction/distribution/back/phase_bound_plan.hpp"
#include <cstdlib>
#include "carrier/contraction/deferred/back/contraction_plan.hpp"
#include <cmath>

namespace carrier {
namespace {
Complex add(const Complex& a,const Complex& b) {return {Real(a.real+b.real),Real(a.imag+b.imag)};}
Complex mul(const Complex& a,const Complex& b) {return {Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};}
Complex conjugated(const Complex& a) {return {a.real,Real(-a.imag)};}
Real norm(const Complex& a) {return a.real*a.real+a.imag*a.imag;}
Integer packed(const Integer& value,Integer mask,const optimization::NumericBitOperations& bits) {
    Integer result=0;std::size_t bit=0;
    while(mask!=0) {
        const auto q=boost::multiprecision::lsb(mask);mask&=mask-1;
        if(bits.test(value,q))bits.set(result,bit);
        ++bit;
    }
    return result;
}
}
std::shared_ptr<const PhaseTracePlan> PhaseTracePlan::compile(const QuantumCircuit& circuit,optimization::Policy optimizations) {
    const optimization::NumericBitOperations bits(optimizations);
    if(circuit.initial_state() || circuit.qubits()<1) return {};
    const auto n=detail::index(circuit.qubits());
    auto result=std::shared_ptr<PhaseTracePlan>(new PhaseTracePlan);
    result->optimizations_=optimizations;result->source_=circuit.with_matrix_sharing(optimizations.enabled("0162",circuit.matrix_sharing()));
    result->register_mask_=(Integer(1)<<n)-1;
    result->input_.resize(n);
    result->output_.resize(n,{Complex{1,0},Complex{0,0},Complex{0,0},Complex{1,0}});
    for(std::size_t q=0;q<n;++q)result->input_[q][bits.test(circuit.basis(),q)]={1,0};
    bool seen=false;
    for(const auto& op:circuit.operations()) {
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            if(seen)return {};
            result->phases_=*phase;seen=true;
        } else if(const auto* gate=std::get_if<Gate>(&op);gate && gate->targets().size()==1) {
            const auto q=detail::index(gate->targets()[0]);
            std::array<Complex,4> m;for(std::size_t i=0;i<4;++i)m[i]=gate->matrix()[i].complex();
            if(!seen) {
                const auto a=result->input_[q];
                result->input_[q]={add(mul(m[0],a[0]),mul(m[1],a[1])),add(mul(m[2],a[0]),mul(m[3],a[1]))};
            } else {
                const auto a=result->output_[q];
                for(std::size_t r=0;r<2;++r)for(std::size_t c=0;c<2;++c)
                    result->output_[q][r*2+c]=add(mul(m[r*2],a[c]),mul(m[r*2+1],a[2+c]));
            }
        } else return {};
    }
    // Identifying unobserved ket/bra wires requires unitary output gates.
    const Real tolerance=Real(128)*std::numeric_limits<Real>::epsilon()*Real(circuit.operations().size()+1);
    for(const auto& m:result->output_) {
        const auto overlap=add(mul(conjugated(m[0]),m[1]),mul(conjugated(m[2]),m[3]));
        if(abs(norm(m[0])+norm(m[2])-1)>tolerance || abs(norm(m[1])+norm(m[3])-1)>tolerance ||
           abs(overlap.real)>tolerance || abs(overlap.imag)>tolerance)return {};
    }
    return seen?result:nullptr;
}
FactorGraph PhaseTracePlan::graph(const Integer& observed) const {
    if(observed<0 || (observed&~register_mask_)!=0)throw std::out_of_range("phase trace observation outside register");
    return optimization::phase_trace_graph(optimizations_).execute({*this,observed});
}
struct PhaseTracePlan::Query {
    FactorContraction frontier;
    std::vector<AdaptiveFactor> conditional_factors;
    ConditionalPlanCache absolute,projective;
    std::vector<Integer> outputs;
    mutable ContractionPlan::FloatSession numeric;
    std::optional<std::array<Real,2>> numeric_split(const Integer& mask,const Integer& pattern,std::size_t bit) const {
        const optimization::NumericBitOperations bits(numeric.optimizations());
        std::array<Real,2> masses{};
        std::array<std::int64_t,2> exponents{};
        for(std::size_t branch=0;branch<2;++branch) {
            if(bits.test(mask,bit) && bits.test(pattern,bit)!=bool(branch))continue;
            const Integer assigned=mask|(Integer(1)<<bit);
            Integer value=pattern;
            if(branch)bits.set(value,bit);
            else bits.unset(value,bit);
            auto factors=conditional_factors;
            for(std::size_t q=0;q<outputs.size();++q)if(bits.test(assigned,q))
                for(auto& factor:factors)factor=factor.conditioned(outputs[q],bits.test(value,q),numeric.optimizations());
            auto result=ContractionPlan::floating_sum(factors,22,0,nullptr,&numeric,nullptr,true,&exponents[branch]);
            if(!result)return {};
            try { masses[branch]=checked_born_mass(*result,"invalid numeric phase trace split"); }
            catch(const InvalidBornMass&) { return {}; }
            // Numeric local compaction may underflow before exponent tracking.
            // Confirm zero branches with the projective contraction.
            if(masses[branch]==0)return {};
        }
        // Keep the common power of two out of the conditional probability.
        // An impossible branch must not set the common exponent.
        const auto common=masses[0]==0?exponents[1]:masses[1]==0?exponents[0]:std::max(exponents[0],exponents[1]);
        for(std::size_t branch=0;branch<2;++branch)if(masses[branch]!=0) {
            const auto shift=exponents[branch]-common;
            const auto underflow=std::numeric_limits<Real>::min_exponent-std::numeric_limits<Real>::max_exponent-std::numeric_limits<Real>::digits;
            masses[branch]=shift < underflow?Real(0):std::scalbn(masses[branch],static_cast<int>(shift));
        }
        const Real total=masses[0]+masses[1];
        if(total==0)return {}; // Retry zeros through the independently rescaled cache.
        for(auto& mass:masses)mass/=total;
        return masses;
    }
    explicit Query(const FactorGraph& graph,optimization::Policy optimizations)
        :frontier(FactorContraction::prepare_queries(graph,4,false,optimizations)),
         conditional_factors(FactorContraction(graph,RepresentationPolicy{.optimizations=optimizations}).factors()),
         absolute(frontier.factors(),graph.outputs(),false,optimizations),projective(conditional_factors,graph.outputs(),true,optimizations),outputs(graph.outputs()),numeric(optimizations) {}
};
std::shared_ptr<const PhaseTracePlan::Query> PhaseTracePlan::query(const Integer& observed) const {
    {
        std::lock_guard lock(mutex_);
        if(auto it=queries_.find(observed);it!=queries_.end())return it->second;
    }
    // Never hold a publication lock while contraction submits parallel work.
    auto candidate=std::make_shared<const Query>(graph(observed),optimizations_);
    std::lock_guard lock(mutex_);
    if(auto it=queries_.find(observed);it!=queries_.end())return it->second;
    if(queries_.size()>=4)queries_.erase(queries_.begin());
    queries_.emplace(observed,candidate);return candidate;
}
Real PhaseTracePlan::mass(const Integer& mask,const Integer& pattern) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(mask<0 || pattern<0)throw std::invalid_argument("negative phase trace assignment");
    const Integer observed=mask&register_mask_;
    if((pattern&observed)!=pattern)return 0;
    const auto all=packed(observed,observed,bits);
    return checked_born_mass(query(observed)->absolute.mass(all,packed(pattern,observed,bits)),"invalid phase trace mass");
}
std::array<Real,2> PhaseTracePlan::split(const Integer& mask,const Integer& pattern,std::size_t bit,bool projective) const {
    const optimization::NumericBitOperations bits(optimizations_);
    if(bit>=input_.size())throw std::out_of_range("phase trace split outside register");
    if(mask<0 || pattern<0)throw std::invalid_argument("negative phase trace assignment");
    const Integer fixed=mask&register_mask_;
    if((pattern&fixed)!=pattern)return {0,0};
    const Integer observed=fixed|(Integer(1)<<bit);
    const auto local_bit=boost::multiprecision::lsb(packed(Integer(1)<<bit,observed,bits));
    const auto prepared=query(observed);
    if(projective)if(auto values=prepared->numeric_split(packed(fixed,observed,bits),packed(pattern,observed,bits),local_bit))return *values;
    const auto values=projective?prepared->projective.conditional_split(packed(fixed,observed,bits),packed(pattern,observed,bits),local_bit):
                                prepared->absolute.split(packed(fixed,observed,bits),packed(pattern,observed,bits),local_bit);
    return {checked_born_mass(values[0],"invalid phase trace split"),checked_born_mass(values[1],"invalid phase trace split")};
}
}
