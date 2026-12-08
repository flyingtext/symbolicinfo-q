#pragma once
#include "carrier/common/optimization/flow.hpp"
#include <mutex>
namespace carrier::optimization {
// One immutable hardware fact per kernel instance. OFF neither reads nor fills it.
template<class Value>
class IsaProbeCache final : public StageAction<Semantic::deferred, Engine::contraction> {
    mutable std::once_flag once_;
    mutable Value value_{};
public:
    template<class Probe> Value get(bool enabled, Probe probe) const {
        if (!enabled) return probe();
        std::call_once(once_, [&] { value_ = probe(); });
        return value_;
    }
};
}
