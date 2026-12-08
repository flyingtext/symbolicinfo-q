#pragma once
#include "carrier/contraction/deferred/back/dense_kernel.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {class RootOnlyExecution;class MaterializedExecution;}
namespace carrier {
// Runtime-only immutable schedule. Bounded arenas retain float32 values and exact integer coefficients.
class DenseProgram final : public std::enable_shared_from_this<DenseProgram> {
public:
    struct ExecutionStats {std::size_t restored_factors=0;bool used_arena=false,cache_hit=false;};
    struct Step {Integer variable;std::vector<std::size_t> inputs;std::size_t level;};
    static std::shared_ptr<const DenseProgram> compile(const DenseKernel::Scopes&,const std::vector<Step>&,
        const std::vector<std::size_t>& outputs,std::size_t budget=65536,optimization::Policy policy = {});
    std::optional<std::vector<AdaptiveFactor>> execute(const std::vector<AdaptiveFactor>&,
        const RepresentationPolicy&,ExecutionStats* stats=nullptr) const;
    std::size_t arena_cells() const {return cells_;}
    std::size_t fused_steps() const {return fused_;}
private:
    friend class optimization::RootOnlyExecution;
    friend class optimization::MaterializedExecution;
    std::optional<std::vector<AdaptiveFactor>> execute_arena(const std::vector<AdaptiveFactor>&,const RepresentationPolicy&,ExecutionStats*) const;
    std::optional<std::vector<AdaptiveFactor>> execute_materialized(const std::vector<AdaptiveFactor>&,const RepresentationPolicy&,ExecutionStats*) const;
    struct Slot {std::size_t offset=0,size=0;};
    struct Instruction {
        std::shared_ptr<const DenseKernel> kernel,producer;
        std::vector<std::size_t> inputs;
        bool skip=false;
    };
    std::size_t inputs_=0,cells_=0,fused_=0;
    DenseKernel::Scopes scopes_;
    std::vector<Slot> slots_;
    std::vector<Instruction> instructions_;
    std::vector<std::vector<std::size_t>> layers_;
    std::vector<std::size_t> outputs_;
};
}
