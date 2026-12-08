#include "carrier/contraction/deferred/middle/lifting/diagonal-accumulation/strategy.hpp"
#include "contraction/deferred/middle/lowering/diagonal-accumulation/command.hpp"
#include "representation/deferred/middle/walsh-sorted-runs/strategy.hpp"
namespace carrier::optimization {
Integer diagonal_cost(std::span<const QuantumOperation> operations) {
    Integer cost=operations.size();
    for(const auto& op:operations) {
        if(const auto* p=std::get_if<PhasePolynomial>(&op))cost+=p->angles.size()+p->exact_angles.size();
        else if(const auto* w=std::get_if<WalshDiagonal>(&op))cost+=w->coefficients.size();
        else if(const auto* g=std::get_if<Gate>(&op))cost+=g->matrix().size();
    }
    return cost;
}
namespace {
void normalize(PhasePolynomial& phase,Policy policy) {
    SymbolicReal global;
    for(auto it=phase.angles.begin();it!=phase.angles.end();) {
        (void)Number(it->second);
        if(it->second==0)it=phase.angles.erase(it);else ++it;
    }
    for(auto it=phase.exact_angles.begin();it!=phase.exact_angles.end();) {
        it->second=it->second.phase_reduced(policy);
        // exp(i*pi*chi_mask) = -1 for every assignment: retain that sign globally.
        if(it->first!=0 && policy.enabled("0025")) {
            const auto term=it->second.terms().find({1,1});
            if(term!=it->second.terms().end() && term->second>=1) {
                it->second=it->second-SymbolicReal::pi();
                global=global+SymbolicReal::pi();
            }
        }
        if(it->second.zero())it=phase.exact_angles.erase(it);else ++it;
    }
    if(!global.zero()) {
        auto value=(phase.exact_angles[0]+global).phase_reduced(policy);
        if(value.zero())phase.exact_angles.erase(0);
        else phase.exact_angles[0]=std::move(value);
    }
}
bool identity(const WalshDiagonal& w) {
    return w.coefficients.size()==1 && w.coefficients.begin()->first==0 && w.coefficients.begin()->second.is_one();
}
}
std::vector<QuantumOperation> AccumulateDiagonalOperations::execute(DiagonalAccumulationRequest request) const {
    const auto source=request.operations;
    if(!request.policy.enabled("0178") || !request.work)return {source.begin(),source.end()};
    try {
    auto runs=PrepareDiagonalRuns{}.execute(source,request.work);
    if(!runs)return {source.begin(),source.end()};
    std::vector<std::optional<QuantumOperation>> slots;
    slots.reserve(source.size());
    for(const auto& run:*runs) {
        const auto first=slots.size();
        const auto original=source.subspan(run.begin,run.end-run.begin);
        const auto lowered=PrepareDiagonalRuns{}.lower(original,request.work,request.policy);
        std::optional<std::size_t> phase_slot,walsh_slot;
        for(const auto& op:lowered) {
            if(const auto* incoming=std::get_if<PhasePolynomial>(&op)) {
                auto phase=*incoming;
                if(phase_slot) {
                    const auto& previous=std::get<PhasePolynomial>(*slots[*phase_slot]);
                    const auto cost=previous.angles.size()+previous.exact_angles.size()+phase.angles.size()+phase.exact_angles.size();
                    if(cost>request.work)phase_slot.reset();
                    else {
                        request.work-=cost;
                        phase=previous;
                        for(const auto& [mask,angle]:incoming->angles)phase.angles[mask]+=angle;
                        for(const auto& [mask,angle]:incoming->exact_angles)phase.exact_angles[mask]=phase.exact_angles[mask]+angle;
                    }
                }
                normalize(phase,request.policy);
                if(phase.angles.empty() && phase.exact_angles.empty()) {
                    if(phase_slot)slots[*phase_slot].reset();
                    phase_slot.reset();
                } else if(phase_slot)slots[*phase_slot]=std::move(phase);
                else {phase_slot=slots.size();slots.emplace_back(std::move(phase));}
            } else if(const auto* incoming=std::get_if<WalshDiagonal>(&op)) {
                auto next=*incoming;
                std::erase_if(next.coefficients,[](const auto& term){return term.second.is_zero();});
                if(identity(next))continue;
                bool merged=false;
                if(walsh_slot) {
                    const auto& previous=std::get<WalshDiagonal>(*slots[*walsh_slot]);
                    const Integer cost=Integer(previous.coefficients.size())*next.coefficients.size();
                    if(cost<=request.work) {
                        request.work-=cost.convert_to<std::size_t>();
                        WalshTerms left,right;
                        for(const auto& [mask,value]:previous.coefficients)left.emplace_back(mask,&value);
                        for(const auto& [mask,value]:next.coefficients)right.emplace_back(mask,&value);
                        // Product of diagonal multipliers: XOR convolution, never coefficient addition.
                        WalshDiagonal candidate{sparse_product(request.policy).execute({left,right})};
                        {
                            merged=true;
                            if(identity(candidate)){slots[*walsh_slot].reset();walsh_slot.reset();}
                            else slots[*walsh_slot]=std::move(candidate);
                        }
                    }
                }
                if(!merged){walsh_slot=slots.size();slots.emplace_back(std::move(next));}
            } else slots.emplace_back(op);
        }
        // Permit bounded intermediate growth; accept only a cheaper complete run.
        std::vector<QuantumOperation> candidate;
        for(std::size_t i=first;i<slots.size();++i)if(slots[i])candidate.push_back(*slots[i]);
        if(diagonal_cost(candidate)>=diagonal_cost(original)) {
            slots.resize(first);
            for(const auto& op:original)slots.emplace_back(op);
        }
    }
    std::vector<QuantumOperation> result;result.reserve(slots.size());
    for(auto& slot:slots)if(slot)result.push_back(std::move(*slot));
    return result;
    } catch(const std::domain_error&) {
        // Optional numeric folding must not introduce a non-finite intermediate
        // that the original ordered execution did not need to materialize.
        return {source.begin(),source.end()};
    }
}
QuantumCircuit accumulate_diagonals(const QuantumCircuit& source,Policy policy,std::size_t work) {
    if(!policy.enabled("0178"))return source;
    std::vector<QuantumOperation> result;
    std::vector<std::size_t> ends;
    std::size_t begin=0;
    auto append=[&](std::size_t end) {
        const auto ops=std::span<const QuantumOperation>(source.operations()).subspan(begin,end-begin);
        auto next=AccumulateDiagonalOperations{}.execute({ops,policy,work});
        result.insert(result.end(),std::make_move_iterator(next.begin()),std::make_move_iterator(next.end()));
        begin=end;
    };
    for(auto end:source.layer_ends()){append(end);ends.push_back(result.size());}
    append(source.operations().size());
    if(result==source.operations())return source;
    return source.with_operations(std::move(result)).with_layer_ends(std::move(ends));
}
}
namespace carrier {
circuit::Rewrite lift_diagonal_accumulation(const CarrierSlice& source,std::size_t work) {
    circuit::Rewrite result;
    if(!source.context().policy.enabled("0178"))return result;
    const auto& ops=std::get<OperationSlicePayload>(source.payload()).operations;
    auto next=optimization::AccumulateDiagonalOperations{}.execute({ops,source.context().policy,work});
    result.before=optimization::diagonal_cost(ops);result.after=optimization::diagonal_cost(next);
    if(result.after>=result.before){result.outcome=circuit::Outcome::non_improving;return result;}
    result.replacement=CarrierSlice::operations(source.boundary(),std::move(next),source.context(),source.scale(),source.residual(),source.origin());
    result.outcome=circuit::Outcome::applied;
    return result;
}
}
