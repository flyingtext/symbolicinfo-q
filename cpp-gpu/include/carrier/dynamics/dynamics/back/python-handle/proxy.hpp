#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <memory>
#include <stdexcept>
#include <vector>
namespace carrier::optimization {
template<class Operation>
class PreparedSnapshot final : public StageAction<Semantic::dynamics,Engine::dynamics> {
    int qubits_;
    std::shared_ptr<const std::vector<Operation>> operations_;
public:
    PreparedSnapshot(int qubits,std::shared_ptr<const std::vector<Operation>> operations)
        :qubits_(qubits),operations_(std::move(operations)) {
        if(qubits<1 || !operations_)throw std::invalid_argument("invalid prepared circuit");
    }
    std::shared_ptr<const std::vector<Operation>> resolve(int qubits,const Policy& policy={}) const {
        if(qubits!=qubits_)throw std::invalid_argument("prepared circuit qubit count mismatch");
        if(policy.enabled("0133"))return operations_;
        // A direct native caller can still supply a capsule with reuse disabled.
        // Preserve its snapshot value while giving this execution a fresh owner.
        return std::make_shared<const std::vector<Operation>>(*operations_);
    }
};
}
