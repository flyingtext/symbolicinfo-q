#include "carrier/representation/deferred/front/phase_slice_recognition.hpp"
#include "carrier/contraction/deferred/middle/lowering/phase_slice.hpp"
#include <set>
namespace carrier {
std::optional<circuit::Candidate> PhaseSliceRecognition::apply(std::span<const QuantumOperation> ops,const Integer& qubits,optimization::Policy policy,std::size_t* scanned) {
    if(scanned)*scanned=0;
    auto finish=[&](PhaseRejection reason,std::optional<circuit::Candidate> candidate={}) {
        PhaseSliceLowering::record(PhaseTrialStage::front,reason);return candidate;
    };
    if(!policy.enabled("0176"))return finish(PhaseRejection::disabled);
    if(ops.empty())return finish(PhaseRejection::empty);
    if(!std::holds_alternative<PhasePolynomial>(ops.front())) {
        const auto* gate=std::get_if<Gate>(&ops.front());
        if(!gate || gate->targets().size()!=2 || !gate->monomial())return finish(PhaseRejection::unsupported_start);
    }
    const auto cx=Gate::cx(0,1,policy).matrix();
    std::set<Integer> touched;std::size_t consumed=0;Integer terms=0;
    for(const auto& op:ops) {
        auto next=touched;Integer added=0;
        if(const auto* phase=std::get_if<PhasePolynomial>(&op)) {
            auto collect=[&](const auto& entries){for(const auto& [key,value]:entries){(void)value;Integer mask=key;
                if(mask<0 || (mask>>detail::index(qubits))!=0)throw std::out_of_range("phase recognition mask outside register");
                while(mask!=0){next.insert(Integer(boost::multiprecision::lsb(mask)));mask&=mask-1;}++added;}};
            collect(phase->angles);collect(phase->exact_angles);
        } else if(const auto* gate=std::get_if<Gate>(&op);gate && gate->targets().size()==2 && gate->matrix()==cx) {
            for(const auto& q:gate->targets()){if(q<0 || q>=qubits)throw std::out_of_range("phase recognition wire outside register");next.insert(q);}
        } else break;
        // Limit the candidate boundary, not the total register or backend width.
        if(next.size()>16) {
            if(consumed==0){if(scanned)*scanned=1;return finish(PhaseRejection::support_limit);}
            break;
        }
        touched=std::move(next);terms+=added;++consumed;
        if(scanned)*scanned=consumed;
    }
    if(consumed==0)return finish(PhaseRejection::unsupported_start);
    if(terms<4)return finish(PhaseRejection::too_few_terms);
    return finish(PhaseRejection::none,circuit::Candidate{consumed,{touched.begin(),touched.end()}});
}
}
