#include "contraction/deferred/middle/local-fusion/command.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
#include "carrier/contraction/deferred/back/local_matrix_product.hpp"
namespace carrier::optimization {
namespace {
bool identity(const Gate& gate) {
    const std::size_t dim = std::size_t(1) << gate.targets().size();
    for (std::size_t r = 0; r < dim; ++r) for (std::size_t c = 0; c < dim; ++c)
        if (!(gate.matrix()[r*dim+c] == Number(r == c ? 1 : 0))) return false;
    return true;
}
}
void FuseLocalGates::execute(LocalFusionRequest r) const {
 const auto selected=r.gate.with_matrix_sharing(r.policy.enabled("0162",r.gate.matrix_sharing()));
 const auto* gate=&selected;

            if(identity(*gate)) return;
            // Search through disjoint gates only; filters and phase operations are barriers.
            std::size_t previous=r.operations.size();
            for(std::size_t i=r.operations.size();i-->0;) {
                const auto* candidate=std::get_if<Gate>(&r.operations[i]);
                if(!candidate) break;
                if(candidate->targets()==gate->targets()) {previous=i;break;}
                bool overlap=false;
                for(const auto& q:candidate->targets())
                    if(std::find(gate->targets().begin(),gate->targets().end(),q)!=gate->targets().end()) {overlap=true;break;}
                if(overlap) break;
            }
            if(previous<r.operations.size()) {
                const auto* prev=std::get_if<Gate>(&r.operations[previous]);
                if(prev->hadamard_ && gate->hadamard_) { r.operations.erase(r.operations.begin()+previous); return; }
                if(r.policy.enabled("0075") && prev->symbolic_phase_ && gate->symbolic_phase_) {
                    auto fused=Gate::phase(gate->targets()[0],*prev->symbolic_phase_+*gate->symbolic_phase_,r.policy).with_matrix_sharing(gate->matrix_sharing());
                    if(identity(fused)) r.operations.erase(r.operations.begin()+previous);else r.operations[previous]=std::move(fused);
                    return;
                }
                const std::size_t dim=std::size_t(1)<<gate->targets().size();
                auto fused=*gate; fused.hadamard_=false; fused.symbolic_phase_.reset();
                fused.symbolic_matrix_.reset();
                if(gate->symbolic_matrix_ && prev->symbolic_matrix_)
                    fused.symbolic_matrix_=SymbolicGateMatrix::multiply(*gate->symbolic_matrix_,*prev->symbolic_matrix_,r.policy);
                if(fused.symbolic_matrix_) fused.matrix_=fused.symbolic_matrix_->numbers(r.policy);
                else fused.matrix_=local_matrix_product(gate->matrix(),prev->matrix(),dim,r.policy);
                fused.refresh_structure();
                if(identity(fused)) r.operations.erase(r.operations.begin()+previous);
                else r.operations[previous]=std::move(fused);
                return;
            }
            r.operations.push_back(selected);

}
}
