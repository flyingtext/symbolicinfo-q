#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <map>
#include <span>
#include <vector>
namespace carrier::optimization {
struct PreparedPhaseTerms {
    struct Term {Integer upper;std::size_t index;Complex value;};
    std::vector<Complex> fixed;
    std::vector<Term> varying;
    void apply(const Integer& upper,std::span<std::pair<std::uint32_t,Complex>> spectrum) const {
        for(std::size_t i=0;i<fixed.size();++i)spectrum[i].second=fixed[i];
        for(const auto& term:varying) {
            Integer bits=term.upper&upper;bool negative=false;
            while(bits!=0){negative=!negative;bits&=bits-1;}
            auto& value=spectrum[term.index].second;
            if(negative){value.real-=term.value.real;value.imag-=term.value.imag;}
            else {value.real+=term.value.real;value.imag+=term.value.imag;}
        }
    }
};
struct PhaseTermsRequest {
    const std::map<Integer,Complex>& terms;
    const std::map<Integer,std::size_t>& positions;
    std::size_t block_width;
};
class PhaseTermsCommand : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    virtual PreparedPhaseTerms execute(PhaseTermsRequest) const=0;
};
template<bool Hoist>
class PreparePhaseTerms final : public PhaseTermsCommand {
public:
    PreparedPhaseTerms execute(PhaseTermsRequest request) const override {
        PreparedPhaseTerms result;result.fixed.resize(request.positions.size());
        const Integer low_mask=(Integer(1)<<request.block_width)-1;
        for(const auto& [mask,value]:request.terms) {
            const auto index=request.positions.at(Integer(mask&low_mask));
            const Integer upper=mask>>request.block_width;
            if(Hoist && upper==0) {result.fixed[index].real+=value.real;result.fixed[index].imag+=value.imag;}
            else result.varying.push_back({upper,index,value});
        }
        return result;
    }
};
inline PreparedPhaseTerms prepare_phase_terms(PhaseTermsRequest request,const Policy& policy) {
    static const PreparePhaseTerms<true> optimized;
    static const PreparePhaseTerms<false> reference;
    const PhaseTermsCommand& command=policy.enabled("0128")?static_cast<const PhaseTermsCommand&>(optimized):reference;
    return command.execute(request);
}
}
