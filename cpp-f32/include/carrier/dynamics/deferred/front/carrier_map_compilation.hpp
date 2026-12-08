#pragma once
#include "carrier/representation/deferred/middle/carrier_map.hpp"
#include "carrier/representation/deferred/middle/operation_compile_checkpoint.hpp"

namespace carrier {
// An independent resumable compilation, bound to a source snapshot.
class CarrierMapCompilation {
public:
    explicit CarrierMapCompilation(const CarrierMap& source)
        : source_(source), checkpoint_(source_.operations(),source_.optimizations()) {}
    CarrierMapCompilation advance(Integer budget) const {
        return CarrierMapCompilation(source_, checkpoint_.advance(std::move(budget)));
    }
    bool complete() const { return checkpoint_.complete(); }
    Integer passes() const { return checkpoint_.passes(); }
    Integer work() const { return checkpoint_.work(); }
    CarrierMap snapshot() const;
private:
    CarrierMap source_;
    OperationCompileCheckpoint checkpoint_;
    CarrierMapCompilation(const CarrierMap& source, OperationCompileCheckpoint slice)
        : source_(source), checkpoint_(std::move(slice)) {}
};
} // namespace carrier
