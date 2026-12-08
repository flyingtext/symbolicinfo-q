#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <memory>
namespace carrier::optimization {
class ImmutableFactorStorage final : public StageAction<Semantic::deferred,Engine::representation> {
    bool shared_;
public:
    explicit ImmutableFactorStorage(const Policy& policy):shared_(policy.enabled("0002")){}
    template<class Storage,class Clone>
    std::shared_ptr<const Storage> copy(const std::shared_ptr<const Storage>& source,Clone clone) const {
        if(!source || shared_) return source;
        return std::make_shared<const Storage>(clone(*source));
    }
};
}
