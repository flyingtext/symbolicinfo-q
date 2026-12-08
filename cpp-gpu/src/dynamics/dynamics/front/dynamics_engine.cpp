#include "carrier/dynamics/dynamics/front/dynamics_engine.hpp"
#include <stdexcept>

namespace carrier {
DynamicsEngine::DynamicsEngine(DynamicsParameters parameters, Real phase, Number tag, optimization::Policy policy)
    : optimizations_(policy), design_(PhaseDesign::create(parameters,policy)), phase_(wrap_phase(phase)), tag_(std::move(tag)) {
    if(std::holds_alternative<Complex>(tag_.value())) throw std::domain_error("complex dynamics tag");
}
DynamicsEngine DynamicsEngine::with_optimizations(optimization::Policy policy) const {
    auto next=*this;
    next.optimizations_=std::move(policy);
    if(design_)next.design_=PhaseDesign::create(design_->parameters(),next.optimizations_);
    return next;
}
const PhaseDesign& DynamicsEngine::design() const {
    if (!design_) throw std::logic_error("carrier dynamics is closed");
    return *design_;
}
Real DynamicsEngine::phase_raw() const { (void)design(); return phase_; }
Real DynamicsEngine::read() const { return wrap_phase(phase_ - design().rotation(cycles_)); }
Number DynamicsEngine::tag() const { (void)design(); return tag_; }
DynamicsEngine::Coordinates DynamicsEngine::materialize() const {
    const auto& d = design(); const auto& f = d.family();
    Real i = d.amplitude()*cos(phase_), q = d.amplitude()*sin(phase_);
    Real dd = d.pa()*i, rr = d.pb()*i+d.pc()*q;
    Real g = (dd-rr-f.equilibrium+f.total)/(f.equilibrium+1);
    return {g, f.equilibrium, Real(f.total-rr-g-f.equilibrium), tag_, dd, rr};
}
DynamicsEngine::Coordinates DynamicsEngine::cycle(Coordinates x, const PhaseDesign& d) {
    const auto& f = d.family();
    const Real dd=x.dd, q=(1-d.rho())*f.beta*dd;
    const Real before_e=x.e;
    if (x.e == 0) throw std::domain_error("zero E during cycle");
    x.g -= q/(2*x.e);
    if (x.g == 0) throw std::domain_error("zero G during cycle");
    x.e -= q/(2*x.g);
    x.p += d.rho()*f.beta*dd;
    // Track deviations directly: subtracting O(1) coordinates destroys the
    // default O(1e-23) signal in float32. This is the same cycle algebra.
    const Real rr=x.rr+q/(2*before_e)+q/(2*x.g)-d.rho()*f.beta*dd;
    Real residual=f.alpha*rr;
    x.dd=(1-f.beta)*dd+residual*(x.g*f.gain_e+x.e*f.gain_g-f.gain_p)
        +residual*residual*f.gain_g*f.gain_e;
    x.rr=rr-residual*(f.gain_g+f.gain_e+f.gain_p);
    x.g += residual*f.gain_g; x.e += residual*f.gain_e; x.p += residual*f.gain_p;
    if (f.touches_register) x.r = x.r+Number(Real(residual*f.gain_r));
    (void)Number(x.g); (void)Number(x.e); (void)Number(x.p);
    return x;
}
DynamicsEngine::Observed DynamicsEngine::observe(const Coordinates& x) const {
    const auto& d = design();
    Real dd=x.dd, rr=x.rr;
    Real i = dd/d.pa(), q = (rr-d.pb()*i)/d.pc();
    return {std::hypot(i,q), Real(atan2(q, i)), x.r};
}
std::array<Number, 4> DynamicsEngine::state() const {
    auto x = materialize();
    return {Number(x.g), Number(x.e), Number(Real(x.p/2))+x.r/Number(2),
            Number(Real(x.p/2))-x.r/Number(2)};
}
std::pair<Real, Real> DynamicsEngine::invariants() const {
    auto x = materialize();
    return {x.dd,x.rr};
}
DynamicsEngine DynamicsEngine::evolved(const Integer& count, bool iterate) const {
    const auto& d = design();
    if (count < 0) throw std::invalid_argument("cycle count must be nonnegative");
    auto next = *this;
    if (!iterate && d.closed_form()) next.phase_ = wrap_phase(phase_+d.rotation(count));
    else {
        for (Integer i = 0; i < count; ++i) {
            auto observed = next.observe(cycle(next.materialize(), d));
            // Match Python AGC: each cycle reconstructs using the design amplitude.
            next.phase_ = observed.phase; next.tag_ = observed.tag;
        }
    }
    next.cycles_ += count;
    return next;
}
DynamicsEngine DynamicsEngine::written(const Real& phase) const {
    auto next = *this; next.phase_ = wrap_phase(phase+design().rotation(cycles_)); return next;
}
DynamicsEngine DynamicsEngine::tagged(const Number& value) const {
    (void)design(); if(std::holds_alternative<Complex>(value.value())) throw std::domain_error("complex dynamics tag"); auto next = *this; next.tag_ = value; return next;
}
DynamicsEngine DynamicsEngine::register_added(const Number& value) const { return tagged(tag()+value); }
DynamicsEngine DynamicsEngine::closed(const CloseOptions& options) const {
    (void)design(); auto next = *this;
    if (options.graceful) {
        (void)Number(options.gamma); (void)Number(options.floor);
        if (options.gamma <= 0 || options.gamma >= 1 || options.floor <= 0 || options.floor >= 1 || options.max_cycles <= 0)
            throw std::invalid_argument("invalid graceful close parameters");
        auto parameters = design().parameters(); parameters.gamma = options.gamma;
        auto damping = PhaseDesign::create(parameters,optimizations_);
        auto coordinates = materialize(); Real amplitude = design().amplitude();
        const Real limit = options.floor*amplitude;
        while (amplitude > limit && next.close_cycles_ < options.max_cycles) {
            coordinates = cycle(coordinates, *damping);
            amplitude = observe(coordinates).amplitude;
            ++next.close_cycles_;
        }
    }
    next.design_.reset(); next.phase_ = 0; next.tag_ = Number(0);
    return next;
}
} // namespace carrier
