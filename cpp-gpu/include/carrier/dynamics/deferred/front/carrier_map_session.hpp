#pragma once
#include "carrier/representation/deferred/middle/carrier_map.hpp"

namespace carrier {

// Each worker normally owns a session. Sharing is also safe at method boundaries.
// No RAII scope holds a lock while caller code runs.
class CarrierMapSession {
public:
    explicit CarrierMapSession(const CarrierMap& source);
    CarrierMapSession(const CarrierMapSession&) = delete;
    CarrierMapSession& operator=(const CarrierMapSession&) = delete;
    CarrierMapSession& modulate(Predicate where, Number operand, Arithmetic op = Arithmetic::add);
    CarrierMapSession& flip(Integer target, Integer control = 0);
    CarrierMapSession& swap(Integer first, Integer second, Integer control = 0);
    CarrierMapSession& rollback();
    std::vector<Operation> pending() const;
    CarrierMap compile();
    CarrierMap commit() { return compile(); }
private:
    mutable std::mutex mutex_;
    std::mutex compilation_mutex_;
    CarrierMap current_;
    std::vector<Operation> pending_;
    CarrierMapSession& append(Operation operation);
};

} // namespace carrier
