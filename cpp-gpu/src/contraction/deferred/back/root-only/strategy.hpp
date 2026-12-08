#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
namespace carrier::optimization {
struct DenseExecutionRequest {
    const DenseProgram& program;
    const std::vector<AdaptiveFactor>& factors;
    const RepresentationPolicy& policy;
    DenseProgram::ExecutionStats* stats;
};
using DenseExecutionStrategy=Strategy<Semantic::deferred,Engine::contraction,DenseExecutionRequest,std::optional<std::vector<AdaptiveFactor>>>;
class RootOnlyExecution final : public DenseExecutionStrategy {
public: std::optional<std::vector<AdaptiveFactor>> execute(DenseExecutionRequest) const override;
};
class MaterializedExecution final : public DenseExecutionStrategy {
public: std::optional<std::vector<AdaptiveFactor>> execute(DenseExecutionRequest) const override;
};
inline const DenseExecutionStrategy& dense_execution(const Policy& policy) {
    static const RootOnlyExecution roots;static const MaterializedExecution materialized;
    return policy.enabled("0159")?static_cast<const DenseExecutionStrategy&>(roots):materialized;
}
}
