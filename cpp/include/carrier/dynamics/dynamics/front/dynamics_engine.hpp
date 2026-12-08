#pragma once
#include "carrier/representation/dynamics/front/phase_design.hpp"

namespace carrier {
struct CloseOptions {
    bool graceful = false;
    Real gamma = Real("0.9");
    Real floor = Real("1e-12");
    Integer max_cycles = 1000000;
};

// Immutable value object: every transition returns a new engine.
class DynamicsEngine final {
public:
    explicit DynamicsEngine(DynamicsParameters parameters = {}, Real phase = 0, Number tag = 0, optimization::Policy policy = {});
    DynamicsEngine with_optimizations(optimization::Policy policy) const;
    bool deleted() const noexcept { return !design_; }
    const Integer& cycles() const noexcept { return cycles_; }
    const Integer& close_cycles() const noexcept { return close_cycles_; }
    const PhaseDesign& design() const;
    Real phase_raw() const;
    Real read() const;
    Number tag() const;
    std::array<Number, 4> state() const;
    std::pair<Real, Real> invariants() const;
    DynamicsEngine evolved(const Integer& cycles, bool iterate = false) const;
    DynamicsEngine written(const Real& phase) const;
    DynamicsEngine tagged(const Number& value) const;
    DynamicsEngine register_added(const Number& value) const;
    DynamicsEngine closed(const CloseOptions& options = {}) const;
private:
    struct Coordinates { Real g, e, p; Number r; };
    struct Observed { Real amplitude, phase; Number tag; };
    Coordinates materialize() const;
    static Coordinates cycle(Coordinates, const PhaseDesign&);
    Observed observe(const Coordinates&) const;
    optimization::Policy optimizations_;
    std::shared_ptr<const PhaseDesign> design_;
    Integer cycles_ = 0, close_cycles_ = 0;
    Real phase_;
    Number tag_;
};
} // namespace carrier
