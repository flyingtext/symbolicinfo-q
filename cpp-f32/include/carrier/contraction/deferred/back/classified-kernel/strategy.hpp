#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
namespace carrier::optimization {
using ClassificationStrategy=Strategy<Semantic::deferred,Engine::contraction,bool,bool>;
class ClassifiedArithmetic final : public ClassificationStrategy {public: bool execute(bool eligible) const override {return eligible;}};
class GeneralArithmetic final : public ClassificationStrategy {public: bool execute(bool) const override {return false;}};
inline const ClassificationStrategy& classification(const Policy& policy) {
    static const ClassifiedArithmetic classified;static const GeneralArithmetic general;
    return policy.enabled("0078")?static_cast<const ClassificationStrategy&>(classified):general;
}
}
