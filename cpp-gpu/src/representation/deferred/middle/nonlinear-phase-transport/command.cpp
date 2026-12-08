#include "representation/deferred/middle/nonlinear-phase-transport/command.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier::optimization {
std::optional<PhasePolynomial> TransportNonlinearPhase::execute(NonlinearPhaseRequest r) const {
const auto& source=r.source;const auto& gate=r.gate;const auto& inverse=r.inverse;const auto& target_mask=r.target_mask;
const auto width=gate.targets().size();const auto dim=std::size_t(1)<<width;PhasePolynomial result;

        if(source.angles.size()+source.exact_angles.size()>16) return {};
        auto transform=[&](const Integer& mask) {
            std::size_t local=0;for(std::size_t q=0;q<width;++q) if((mask&detail::bit(gate.targets()[q]))!=0) local|=std::size_t(1)<<q;
            std::vector<Integer> coefficients(dim);
            for(std::size_t y=0;y<dim;++y) coefficients[y]=tensor_detail::parity(Integer(local&inverse[y]))?-1:1;
            for(std::size_t stride=1;stride<dim;stride*=2) for(std::size_t base=0;base<dim;base+=stride*2)
                for(std::size_t j=0;j<stride;++j) {Integer a=coefficients[base+j],b=coefficients[base+j+stride];coefficients[base+j]=a+b;coefficients[base+j+stride]=a-b;}
            std::vector<std::pair<Integer,Rational>> terms;
            for(std::size_t i=0;i<dim;++i) if(coefficients[i]!=0) {
                Integer character=mask&~target_mask;for(std::size_t q=0;q<width;++q) if((i>>q)&1) character|=detail::bit(gate.targets()[q]);
                terms.emplace_back(std::move(character),Rational(coefficients[i])/dim);
            }
            return terms;
        };
        for(const auto& [mask,angle]:source.angles) for(const auto& [character,c]:transform(mask)) result.angles[character]+=angle*decimal_value(c);
        for(const auto& [mask,angle]:source.exact_angles) for(const auto& [character,c]:transform(mask)) result.exact_angles[character]=result.exact_angles[character]+angle*SymbolicReal::rational(c);
        if(result.angles.size()+result.exact_angles.size()>64) return {};
        return result;

}
}
