#include <mutex>
#include <algorithm>
#include <stdexcept>
#include "carrier/common/execution/workspace_budget.hpp"
#include "contraction/deferred/back/budget/strategy.hpp"
namespace carrier {
std::optional<std::size_t> WorkspaceBudget::available() {
    return optimization::WorkspaceAllowance::available();
}
std::size_t WorkspaceBudget::automatic(const optimization::Policy& policy) {
    const auto* text=std::getenv("CARRIER_WORKSPACE_MIB");
    const bool adaptive=policy.enabled("0099");
    return optimization::WorkspaceAllowance::choose(text,(text || !adaptive)?std::nullopt:available(),adaptive);
}
}

namespace carrier {
namespace {
struct WorkspaceReservations {std::mutex mutex;std::size_t limit=0,used=0;};
WorkspaceReservations& workspace_reservations(){static WorkspaceReservations value;return value;}
}
void WorkspaceBudget::Reservation::release() noexcept {
    if(bytes_ && tracked_){auto& state=workspace_reservations();std::lock_guard lock(state.mutex);state.used-=bytes_;}
    bytes_=0;
}
WorkspaceBudget::Reservation WorkspaceBudget::try_reserve(std::size_t desired,std::size_t minimum,const optimization::Policy& policy) {
    if(minimum>desired)throw std::invalid_argument("workspace minimum exceeds request");
    if(!desired)return {};
    if(!policy.enabled("0099"))return Reservation(desired,false);
    const auto default_limit=[] {static const auto value=WorkspaceBudget::automatic();return value;};
    // Freeze the process pool's automatic allowance at first use. Re-reading
    // /proc on every tiny shot wave is unnecessary; explicit limits stay live.
    const auto budget=std::getenv("CARRIER_WORKSPACE_MIB")?automatic(policy):default_limit();
    auto& state=workspace_reservations();std::lock_guard lock(state.mutex);
    if(!state.used)state.limit=budget;
    const auto limit=std::min(state.limit,budget);
    const auto available=limit>state.used?limit-state.used:0;
    const auto granted=std::min(desired,available);
    if(granted<minimum)return {};
    state.used+=granted;return Reservation(granted,true);
}
std::size_t WorkspaceBudget::reserved_bytes(){auto& state=workspace_reservations();std::lock_guard lock(state.mutex);return state.used;}
}
