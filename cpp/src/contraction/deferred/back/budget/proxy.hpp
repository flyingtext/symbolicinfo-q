#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <array>
#include <memory>
#include <mutex>
namespace carrier::optimization {
// Lazy process owners are separate for adaptive and fixed budget policies.
template<class T> class BudgetOwners final : public StageAction<Semantic::deferred,Engine::contraction> {
    mutable std::array<std::once_flag,2> once_;
    mutable std::array<std::unique_ptr<T>,2> owners_;
public:
    template<class Factory> const T& get(bool adaptive,Factory factory) const {
        const auto slot=adaptive?1u:0u;
        std::call_once(once_[slot],[&]{owners_[slot]=factory();});
        return *owners_[slot];
    }
    static bool exceeds(std::size_t stored,std::size_t added,std::size_t budget) {
        return stored>budget || added>budget-stored;
    }
};
}
