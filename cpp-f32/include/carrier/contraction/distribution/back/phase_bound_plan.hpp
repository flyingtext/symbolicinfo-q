#pragma once
#include "carrier/common/numeric/exact_complex.hpp"
#include <array>
#include "carrier/common/optimization/policy.hpp"
#include <memory>
#include <vector>

namespace carrier {
namespace optimization {class CertifiedPhaseBound;}
class PhaseTracePlan;
// A separable reference plus a certified norm enclosure of deferred phases.
// The reference is never returned as the simulated distribution.
class PhaseBoundPlan final {
public:
    static std::shared_ptr<const PhaseBoundPlan> compile(const PhaseTracePlan&);
    std::array<Rational,2> mass_bounds(const Integer& mask,const Integer& pattern) const;
private:
    friend class optimization::CertifiedPhaseBound;
    static std::shared_ptr<const PhaseBoundPlan> compile_impl(const PhaseTracePlan&);
    std::vector<std::array<Rational,2>> weights_;
    Rational error_;
    optimization::Policy optimizations_;
};
}
