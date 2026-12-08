#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
namespace carrier::optimization {
// Capture once at the plan boundary; no mutable process or thread context.
class NumberProduct final : public StageAction<Semantic::deferred,Engine::contraction> {
    const bool identities_;
public:
    explicit NumberProduct(const Policy& policy):identities_(policy.enabled("0028")) {}
    Number operator()(const Number& a,const Number& b)const {
        return Number::multiply(a,b,identities_);
    }
    bool structural_identities()const{return identities_;}
};
}
