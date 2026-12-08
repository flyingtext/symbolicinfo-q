#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"
#include "contraction/deferred/middle/local-fusion/command.hpp"
#include "carrier/representation/deferred/middle/symbolic_gate.hpp"
#include "carrier/common/execution/parallel.hpp"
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
 const NumberProduct product(r.policy);
 const auto* gate=&r.gate;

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
                    auto fused=Gate::phase(gate->targets()[0],*prev->symbolic_phase_+*gate->symbolic_phase_,r.policy);
                    if(identity(fused)) r.operations.erase(r.operations.begin()+previous);else r.operations[previous]=std::move(fused);
                    return;
                }
                const std::size_t dim=std::size_t(1)<<gate->targets().size();
                auto fused=*gate; fused.hadamard_=false; fused.symbolic_phase_.reset();
                fused.symbolic_matrix_.reset();
                if(gate->symbolic_matrix_ && prev->symbolic_matrix_)
                    fused.symbolic_matrix_=SymbolicGateMatrix::multiply(*gate->symbolic_matrix_,*prev->symbolic_matrix_,r.policy);
                if(fused.symbolic_matrix_) fused.matrix_=fused.symbolic_matrix_->numbers(r.policy);
                else {
                fused.matrix_.assign(dim*dim,Number(0));
                Parallel::for_each(dim*dim,64,[&](std::size_t cell) {
                    const auto r=cell/dim,c=cell%dim;
                    for(std::size_t k=0;k<dim;++k)
                        fused.matrix_[cell]=fused.matrix_[cell]+product(gate->matrix()[r*dim+k],prev->matrix()[k*dim+c]);
                },r.policy);
                }
                fused.refresh_structure();
                if(identity(fused)) r.operations.erase(r.operations.begin()+previous);
                else r.operations[previous]=std::move(fused);
                return;
            }
            r.operations.push_back(r.gate);

}
}
