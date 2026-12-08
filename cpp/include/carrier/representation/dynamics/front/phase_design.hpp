#pragma once
#include "carrier/common/numeric/number.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <array>
#include <memory>
#include <optional>

namespace carrier {
struct DynamicsParameters {
    Real period = 64;
    Real beta = Real("3.5");
    Real gamma = 1;
    std::array<Real, 4> gain{Real(1), Real(0), Real(0), Real(0)};
    Real total = 10;
    Real ground = 2;
    std::optional<Real> amplitude;
    Real amplitude_epsilon = Real("1e-20");
};

class PhaseFamily final {
public:
    Real beta, gamma, alpha, total, ground, equilibrium, c;
    Real gain_g, gain_e, gain_p, gain_r, coupling;
    bool touches_register;
private:
    explicit PhaseFamily(const DynamicsParameters&);
    friend class PhaseDesign;
};

// Created privately and exposed only through shared_ptr<const ...>.
class PhaseDesign final {
public:
    static std::shared_ptr<const PhaseDesign> create(const DynamicsParameters&, optimization::Policy policy = {});
    const DynamicsParameters& parameters() const noexcept { return parameters_; }
    const PhaseFamily& family() const noexcept { return *family_; }
    const Real& theta() const noexcept { return theta_; }
    const Real& rho() const noexcept { return rho_; }
    const Real& amplitude() const noexcept { return amplitude_; }
    const Real& pa() const noexcept { return pa_; }
    const Real& pb() const noexcept { return pb_; }
    const Real& pc() const noexcept { return pc_; }
    bool closed_form() const;
    Real rotation(const Integer& cycles) const;
    std::array<std::array<Real, 2>, 2> matrix() const;
private:
    PhaseDesign(DynamicsParameters, std::shared_ptr<const PhaseFamily>);
    DynamicsParameters parameters_;
    std::shared_ptr<const PhaseFamily> family_;
    Real theta_, rho_, amplitude_, pa_, pb_, pc_;
    Integer period_numerator_, period_denominator_;
};
struct DesignCacheInfo { std::size_t designs, families; };
DesignCacheInfo design_cache_info();
void clear_design_cache();
Real wrap_phase(const Real& phase);
} // namespace carrier
