#pragma once
#include "carrier/representation/deferred/front/operations.hpp"

namespace carrier {
class OperationCompiler;
// Value checkpoint: completed prefix and untouched suffix retain full semantics.
// Advancing returns a new checkpoint; shared const checkpoints need no lock.
class OperationCompileCheckpoint {
public:
    explicit OperationCompileCheckpoint(std::vector<Operation> operations, optimization::Policy policy = {});
    OperationCompileCheckpoint advance(Integer work_budget) const;
    std::vector<Operation> expression() const;
    bool complete() const { return complete_; }
    Integer passes() const { return passes_; }
    Integer work() const { return work_; }
private:
    friend class OperationCompiler;
    enum class Phase { inspect, reorder, fold };
    optimization::Policy optimizations_;
    std::vector<Operation> current_, next_;
    std::size_t cursor_ = 0; // Memory offset, not a simulation integer.
    Phase phase_ = Phase::inspect;
    bool pure_ = true, complete_ = false;
    Number scale_ = 1;
    Integer passes_ = 0, work_ = 0;
    void tick();
};
} // namespace carrier
