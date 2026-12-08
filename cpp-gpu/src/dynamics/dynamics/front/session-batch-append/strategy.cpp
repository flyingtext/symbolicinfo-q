#include "dynamics/dynamics/front/session-batch-append/strategy.hpp"
#include <algorithm>
namespace carrier {
QuantumCircuit QuantumCircuit::appended_many(std::vector<QuantumOperation> operations) const {
    if(layered_source_) return layered_source_->appended_many(std::move(operations));
    for(auto& op:operations) {validate_operation(op);if(auto* gate=std::get_if<Gate>(&op)) *gate=gate->with_matrix_sharing(matrix_sharing_);}
    auto next=*this; next.compiled_=false;
    next.operations_.reserve(next.operations_.size()+operations.size());
    for(auto& op:operations) next.operations_.push_back(std::move(op));
    return next;
}
QuantumCircuit QuantumCircuit::appended_layers(std::vector<QuantumOperation> operations,std::vector<std::size_t> ends) const {
    if(layered_source_)return layered_source_->appended_layers(std::move(operations),std::move(ends));
    if(!std::is_sorted(ends.begin(),ends.end())||(!ends.empty()&&ends.back()>operations.size()))
        throw std::invalid_argument("invalid appended layer boundaries");
    for(auto& op:operations) {validate_operation(op);if(auto* gate=std::get_if<Gate>(&op)) *gate=gate->with_matrix_sharing(matrix_sharing_);}
    auto next=*this;next.compiled_=false;
    const auto offset=next.operations_.size();
    next.operations_.reserve(offset+operations.size());
    for(auto& op:operations)next.operations_.push_back(std::move(op));
    for(auto end:ends)next.layer_ends_.push_back(offset+end);
    return next;
}
}
namespace carrier::optimization {
std::size_t AppendSessionBatch::execute(SessionAppendRequest r) const {
            std::vector<QuantumOperation> batch;
            std::vector<std::size_t> boundaries;
            auto end=r.first;
            while(end<r.operations.size()) {
                const bool quantum=std::visit([&](const auto& op) {
                    using T=std::decay_t<decltype(op)>;
                    if constexpr(std::is_same_v<T,Gate> || std::is_same_v<T,ControlledGate> || std::is_same_v<T,QuantumFilter> ||
                                 std::is_same_v<T,PhasePolynomial> || std::is_same_v<T,WalshDiagonal>) {
                        batch.emplace_back(op); return true;
                    } else if constexpr(std::is_same_v<T,LayerBoundary>) {boundaries.push_back(batch.size());return true;}
                    else return false;
                },r.operations[end]);
                if(!quantum) break;
                ++end;
            }
            if(!batch.empty() || !boundaries.empty()) {
                r.circuit=r.circuit.appended_layers(std::move(batch),std::move(boundaries));
                return end-r.first;
            }    return 0;
}
}
