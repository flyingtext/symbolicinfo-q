#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
// A tensor-local Proxy selects when observation takes place. OFF defers all
// observation until the finished output is scanned; it never discards facts.
class OutputFacts final : public StageAction<Semantic::deferred,Engine::contraction> {
    bool fused_;
public:
    explicit OutputFacts(bool fused):fused_(fused) {}
    explicit OutputFacts(const Policy& policy):fused_(policy.enabled("0161")) {}
    template<class Value,class Observer> void write_with(const Value& value,Observer observe) const {
        if(fused_)observe(value);
    }
    template<class Range,class Observer> void finish_with(const Range& values,Observer observe) const {
        if(!fused_)for(const auto& value:values)observe(value);
    }
    bool fused() const {return fused_;}
    template<class Summary,class Value> void write(Summary& summary,const Value& value) const {
        if(fused_)summary.observe(value);
    }
    template<class Summary,class Range> void finish(Summary& summary,const Range& values) const {
        if(!fused_)for(const auto& value:values)summary.observe(value);
    }
};
}
