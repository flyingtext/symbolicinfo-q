#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/middle/compiled_iteration.hpp"
namespace carrier::optimization {
class IterationStrategy : public StageAction<Semantic::deferred,Engine::contraction> {
public:
 virtual std::optional<CompiledIteration> compile(const std::vector<Gate>&,std::size_t,Policy) const=0;
 virtual CompiledIteration power(const CompiledIteration&,Integer) const=0;
 virtual std::vector<QuantumOperation> compact(const std::vector<QuantumOperation>&,Policy) const=0;
};
class CompiledBlockPower final : public IterationStrategy {
public:
 std::optional<CompiledIteration> compile(const std::vector<Gate>&,std::size_t,Policy) const override;
 CompiledIteration power(const CompiledIteration&,Integer) const override;
 std::vector<QuantumOperation> compact(const std::vector<QuantumOperation>&,Policy) const override;
};
class OriginalBlockRepeat final : public IterationStrategy {
public:
 std::optional<CompiledIteration> compile(const std::vector<Gate>&,std::size_t,Policy) const override;
 CompiledIteration power(const CompiledIteration&,Integer) const override;
 std::vector<QuantumOperation> compact(const std::vector<QuantumOperation>&,Policy) const override;
};
inline const IterationStrategy& iteration(const Policy& policy) {
 static const CompiledBlockPower compiled;static const OriginalBlockRepeat original;
 return policy.enabled("0013")?static_cast<const IterationStrategy&>(compiled):original;
}
}
