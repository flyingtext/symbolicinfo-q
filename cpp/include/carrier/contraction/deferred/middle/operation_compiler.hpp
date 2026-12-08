#pragma once
#include "carrier/representation/deferred/middle/operation_compile_checkpoint.hpp"

namespace carrier {
// Pure contraction: returns a normalized deferred expression, never enumerates keys.
class OperationCompiler {
public:
    static OperationCompileCheckpoint start(std::vector<Operation> operations, optimization::Policy policy = {}) {
        return OperationCompileCheckpoint(std::move(operations),policy);
    }
    static std::vector<Operation> compile(const std::vector<Operation>& operations, optimization::Policy policy = {});
};
} // namespace carrier
