#pragma once
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
#include <functional>

namespace carrier {
// One process-wide pool. CARRIER_THREADS optionally overrides hardware_concurrency.
class Parallel final {
public:
    static std::size_t concurrency();
    static bool worker_thread() noexcept;
    static void for_each(std::size_t count, std::size_t grain,
                         const std::function<void(std::size_t)>& operation,optimization::Policy policy={});
    // A caller holding a cache lock helps its own group, so queued callers
    // waiting on that lock cannot exhaust every worker and deadlock it.
    static void for_each_cooperative(std::size_t count,std::size_t grain,const std::function<void(std::size_t)>& operation,optimization::Policy policy={});
private:
    static void execute(std::size_t,std::size_t,const std::function<void(std::size_t)>&,bool,optimization::Policy policy={});
};
} // namespace carrier
