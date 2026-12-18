#include "carrier/contraction/deferred/middle/lifting/gauss_phase.hpp"
#include "carrier/contraction/deferred/middle/lifting/diagonal-accumulation/strategy.hpp"
#include "representation/deferred/middle/mixed-basis-dd/strategy.hpp"
#include "representation/deferred/middle/nonlinear-phase-transport/command.hpp"
#include "representation/deferred/middle/parity-phase/command.hpp"
#include "contraction/deferred/middle/compile-search/command.hpp"
#include "contraction/deferred/middle/iteration-depth-compilation/strategy.hpp"
#include "contraction/deferred/middle/local-fusion/command.hpp"
#include "carrier/contraction/distribution/back/phase_trace_plan.hpp"
#include "carrier/representation/deferred/front/diagonal_product_mixer.hpp"
#include "carrier/contraction/deferred/middle/slice_optimizer.hpp"
#include "carrier/contraction/deferred/middle/prefix_absorber.hpp"
#include "carrier/contraction/deferred/middle/circuit_compiler.hpp"
#include <set>
#include "carrier/common/execution/progress.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
#include "carrier/contraction/deferred/middle/compiled_iteration.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
#include "carrier/common/execution/parallel.hpp"
#include "carrier/representation/deferred/middle/circuit_compile_checkpoint.hpp"
#include "representation/deferred/back/tensor_utils.hpp"
namespace carrier {
namespace {

bool diagonal_gate(const Gate& gate) { return gate.diagonal(); }
std::optional<PhasePolynomial> pull_phase(const PhasePolynomial& source,const Gate& gate,optimization::Policy policy) {
    if(diagonal_gate(gate)) return source;
    const auto width=gate.targets().size();
    if(width>4 || !gate.monomial()) return {};
    const std::size_t dim=std::size_t(1)<<width;
    std::vector<std::size_t> inverse(dim,dim);
    for(std::size_t in=0;in<dim;++in) {
        std::size_t out=dim;
        for(std::size_t r=0;r<dim;++r) {
            const auto& value=gate.matrix()[r*dim+in];
            if(value.is_zero()) continue;
            if(out!=dim) return {};
            out=r;
        }
        if(out==dim || inverse[out]!=dim) return {};
        inverse[out]=in;
    }
    bool affine=true;
    for(std::size_t y=0;y<dim;++y) {
        auto predicted=inverse[0];
        for(std::size_t j=0;j<width;++j) if((y>>j)&1) predicted^=inverse[std::size_t(1)<<j]^inverse[0];
        if(predicted!=inverse[y]) {affine=false;break;}
    }
    Integer target_mask=0;
    for(const auto& q:gate.targets()) target_mask |= detail::bit(q);
    PhasePolynomial result;
    if(!affine) return optimization::nonlinear_phase(policy).execute({source,gate,inverse,target_mask});
    for(const auto& [mask,angle]:source.angles) {
        std::size_t local=0;
        for(std::size_t j=0;j<width;++j) if((mask & detail::bit(gate.targets()[j]))!=0) local|=std::size_t(1)<<j;
        Integer transformed=mask & ~target_mask;
        for(std::size_t j=0;j<width;++j)
            if(tensor_detail::parity(Integer(local & (inverse[std::size_t(1)<<j]^inverse[0])))) transformed|=detail::bit(gate.targets()[j]);
        result.angles[transformed]+=tensor_detail::parity(Integer(local & inverse[0])) ? Real(-angle) : angle;
    }
    for(const auto& [mask,angle]:source.exact_angles) {
        std::size_t local=0;
        for(std::size_t j=0;j<width;++j) if((mask&detail::bit(gate.targets()[j]))!=0) local|=std::size_t(1)<<j;
        Integer transformed=mask&~target_mask;
        for(std::size_t j=0;j<width;++j)
            if(tensor_detail::parity(Integer(local&(inverse[std::size_t(1)<<j]^inverse[0])))) transformed|=detail::bit(gate.targets()[j]);
        result.exact_angles[transformed]=result.exact_angles[transformed]+(tensor_detail::parity(Integer(local&inverse[0]))?-angle:angle);
    }
    return result;
}

}
CircuitCompileCheckpoint::CircuitCompileCheckpoint(QuantumCircuit source,optimization::Policy policy) : optimizations_(policy),current_(source.with_matrix_sharing(policy.enabled("0162",source.matrix_sharing()))), complete_(current_.operations().empty()) {}
CircuitCompileCheckpoint CircuitCompileCheckpoint::advance(Integer budget) const {
    if (budget < 0) throw std::invalid_argument("negative circuit contraction budget");
    auto next = *this;
    while(budget > 0 && !next.complete_) { next.step(); ++next.work_; --budget; }
    return next;
}
QuantumCircuit CircuitCompileCheckpoint::snapshot() const {
    if(complete_) return current_;
    auto result=current_;
    result.operations_=next_;
    result.operations_.insert(result.operations_.end(),current_.operations_.begin()+cursor_,current_.operations_.end());
    return result;
}
void CircuitCompileCheckpoint::step() {
    if(cursor_ == current_.operations_.size()) {
        ++passes_;
        complete_ = next_ == current_.operations_;
        current_.operations_ = std::move(next_); next_.clear(); cursor_=0;
        return;
    }
    const auto& op=current_.operations_[cursor_++];
    if(std::holds_alternative<ControlledGate>(op)){next_.push_back(op);return;}
    if(const auto* gate=std::get_if<Gate>(&op)) {
        std::optional<PhasePolynomial> trailing;
        if(!next_.empty()) if(const auto* phase=std::get_if<PhasePolynomial>(&next_.back())) {
            trailing=pull_phase(*phase,*gate,optimizations_);
            if(trailing) next_.pop_back();
        }
        optimization::local_fusion(optimizations_).execute({next_,*gate,optimizations_});
        if(trailing) next_.emplace_back(std::move(*trailing));
        return;
    }
    if(const auto* incoming=std::get_if<PhasePolynomial>(&op)) {
        auto phase=*incoming;
        if(!next_.empty()) if(const auto* previous=std::get_if<PhasePolynomial>(&next_.back())) {
            for(const auto& [mask,angle]:previous->angles) phase.angles[mask]+=angle;
            for(const auto& [mask,angle]:previous->exact_angles) phase.exact_angles[mask]=phase.exact_angles[mask]+angle;
            next_.pop_back();
        }
        for(auto it=phase.angles.begin();it!=phase.angles.end();) {
            (void)Number(it->second);
            if(it->second==0) it=phase.angles.erase(it); else ++it;
        }
        for(auto it=phase.exact_angles.begin();it!=phase.exact_angles.end();) {
            it->second=it->second.phase_reduced(optimizations_);
            if(it->second.zero()) it=phase.exact_angles.erase(it);else ++it;
        }
        if(!phase.angles.empty() || !phase.exact_angles.empty()) next_.emplace_back(std::move(phase));
        return;
    }
    if(const auto* filter=std::get_if<QuantumFilter>(&op)) {
        if(filter->event.is_all() || (!next_.empty() && next_.back()==op)) return;
    }
    // Diagonal filters commute with the analytic phase. Orient the rewrite
    // towards filters first so phases meet without representation oscillation.
    if(!next_.empty() && std::holds_alternative<PhasePolynomial>(next_.back())) {
        auto phase=next_.back(); next_.pop_back(); next_.push_back(op); next_.push_back(std::move(phase));
    } else next_.push_back(op);

}
QuantumCircuit CircuitCompiler::local(const QuantumCircuit& input_source,bool frames,std::size_t block_depth,optimization::Policy policy) {
    if(has_controlled(input_source.operations())){return input_source;}
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
    auto flatten=[&](const QuantumCircuit& circuit) {
        CircuitCompileCheckpoint state(circuit,policy);
        while(!state.complete_) { state.step(); ++state.work_; }
        return state.snapshot();
    };
    const auto parity_compact=optimization::parity_phase(policy).execute({source});
    // Keep recognized diagonal/mixer boundaries intact. Local gate fusion or
    // input absorption can otherwise hide a much cheaper direct phase plan.
    const bool structured=circuit::registered_execution_region(parity_compact,policy);
    auto compact=parity_compact;
    if(!structured)compact.operations_=optimization::iteration(policy).compact(parity_compact.operations_,policy);
    auto result=structured?compact:flatten(compact);
    if(!frames || structured) return result;
    return optimization::mixed_basis(policy).execute({result,block_depth,policy}).with_matrix_sharing(source.matrix_sharing());
}
QuantumCircuit CircuitCompiler::search(const QuantumCircuit& input_source,std::size_t rounds,std::size_t max_operations,std::size_t max_wires,std::size_t max_nodes,SearchReport* report,optimization::Policy policy) {
    if(has_controlled(input_source.operations())){if(report)*report={};return input_source;}
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
 return optimization::compile_search(policy).execute({source,rounds,max_operations,max_wires,max_nodes,report,policy});
}
QuantumCircuit CircuitCompiler::local_only(const QuantumCircuit& source,SearchReport* report,optimization::Policy policy) {
 if(report)*report={};
 auto result=local(source,true,0,policy);result.slice_slot_=std::make_shared<CircuitSliceSlot>();result.compiled_=true;(void)compile_slice_program(result,policy);return result;
}
QuantumCircuit CircuitCompiler::compile(const QuantumCircuit& input_source,optimization::Policy policy) {
    if(has_controlled(input_source.operations())) {
        auto result=input_source;
        if(input_source.layer_ends().empty() && policy.enabled("0033")) {
            const auto& ops=input_source.operations();
            std::size_t permutations=0;
            bool diagonal=false,controlled_permutation=false;
            for(const auto& op:ops) {
                if(const auto* gate=std::get_if<Gate>(&op)) permutations+=gate->monomial();
                if(const auto* c=std::get_if<ControlledGate>(&op)) {
                    const auto& kernel=c->kernel();
                    diagonal|=kernel.diagonal() && kernel.targets().size()<=1;
                    controlled_permutation|=kernel.monomial() && kernel.targets().size()==1 && !kernel.diagonal();
                    permutations+=kernel.monomial();
                }
            }
            // Permutations preserve support. Extend the trial while its DD
            // stays compact, retaining only profitable train checkpoints.
            const bool extend=controlled_permutation && permutations>ops.size()/2;
            if(extend || diagonal) {
                ProgressScope trial("cpu.compile.compressed",0,true,
                    extend?"monomial majority with controlled permutations":"controlled diagonal prefix");
                result=PrefixAbsorber::absorb_compressed(input_source,extend?ops.size():32,2048,262144,nullptr,policy);
            }
        }
        result.compiled_=true;result.slice_slot_=std::make_shared<CircuitSliceSlot>();
        (void)compile_slice_program(result,policy);return result;
    }
    const auto source=input_source.with_matrix_sharing(policy.enabled("0162",input_source.matrix_sharing()));
    auto accumulated=optimization::accumulate_diagonals(source,policy);
    // 0178 can lower unitary diagonals to general Walsh multipliers, which
    // the phase/mixer binder cannot consume. Keep its recognized input when
    // the smaller local representation would erase that execution path.
    if(policy.enabled("0178") && policy.enabled("0101") &&
       std::any_of(accumulated.operations().begin(),accumulated.operations().end(),
                   [](const auto& op){return std::holds_alternative<WalshDiagonal>(op);}) &&
       circuit::recognize_diagonal_product_mixer(source.operations(),source.qubits(),policy,nullptr) &&
       !circuit::recognize_diagonal_product_mixer(accumulated.operations(),accumulated.qubits(),policy,nullptr))
        accumulated=source;
    // Exact single-wire fusion can cancel an entire gate sequence across
    // non-diagonal boundaries. Test that bounded candidate before 0178's
    // representation changes hide the symbolic gate products.
    if(policy.enabled("0178") && source.qubits()==1 && source.operations().size()<=32 &&
       std::all_of(source.operations().begin(),source.operations().end(),
                   [](const auto& op){return std::holds_alternative<Gate>(op);}) &&
       accumulated.operations()!=source.operations()) {
        const auto fused=local(source,true,0,policy);
        if(fused.operations().empty() && !fused.initial_state()) accumulated=source;
    }
    if(!source.layer_ends_.empty()) {
        // Carrier identity is source provenance, not an optimization barrier.
        auto input=source;
        if(input.layer_ends_.back()<input.operations_.size()) input.layer_ends_.push_back(input.operations_.size());
        const auto flat=accumulated.with_operations(accumulated.operations_);
        auto result=flat.operations().size()>=32?search(flat,4,32,10,2048,nullptr,policy):local(flat,true,0,policy);
        result.compiled_=true;
        result.layered_source_=std::make_shared<const QuantumCircuit>(std::move(input));
        result.slice_slot_=std::make_shared<CircuitSliceSlot>();
        (void)compile_slice_program(result,policy);
        return result;
    }
    auto result=accumulated.operations().size()>=32?search(accumulated,4,32,10,2048,nullptr,policy):local(accumulated,true,0,policy);
    // A deep succession of mixers and phase layers can make the doubled
    // Born graph expensive even when its evolving ket is compact.
    if(policy.enabled("0033") && !circuit::registered_execution_region(result,policy)) {
        std::size_t phases=0,mixers=0;
        for(const auto& op:result.operations()) {
            phases+=std::holds_alternative<PhasePolynomial>(op);
            if(const auto* g=std::get_if<Gate>(&op)) mixers+=!g->monomial();
        }
        if(std::min(phases,mixers)>4*result.qubits() &&
           !GaussPhasePlan::compile(source,policy,GaussPhasePlan::Use::probability)) {
            ProgressScope trial("cpu.compile.compressed",0,true,"repeated phase and mixing layers");
            auto candidate=PrefixAbsorber::absorb_compressed(result,result.operations().size(),32768,1048576,nullptr,policy);
            if(candidate.operations().empty()) result=std::move(candidate);
        }
    }
    // As for explicit layers, retain the phase boundary witness before
    // large local rewrites replace CZ or coalesce the two Hadamard layers.
    if(GaussPhasePlan::has_boundaries(source,policy))
        result.layered_source_=std::make_shared<const QuantumCircuit>(source);
    result.slice_slot_=std::make_shared<CircuitSliceSlot>();result.compiled_=true;(void)compile_slice_program(result,policy);return result;
}
} // namespace carrier
