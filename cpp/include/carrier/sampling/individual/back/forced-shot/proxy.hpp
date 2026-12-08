#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/sampling/individual/back/sample_result.hpp"
#include <optional>
namespace carrier::optimization {
// Sampler-local Proxy: only a fully deterministic traversal can publish a key.
class ForcedShot final : public StageAction<Semantic::individual,Engine::sampling> {
    bool enabled_;
    std::optional<Integer> key_;
public:
    explicit ForcedShot(const Policy& policy):enabled_(policy.enabled("0089")) {}
    explicit operator bool() const {return key_.has_value();}
    const Integer& operator*() const {return *key_;}
    void remember(const Integer& key) {if(enabled_)key_=key;}
    bool aggregate(SampleResult& result,const Integer& remaining,bool callback) const {
        if(!key_ || callback)return false;
        result.counts[*key_]+=remaining;
        return true;
    }
};
}
