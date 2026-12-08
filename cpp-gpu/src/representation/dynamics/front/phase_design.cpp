#include "carrier/representation/dynamics/front/phase_design.hpp"
#include <numbers>
#include "carrier/common/numeric/exact_complex.hpp"
#include "representation/deferred/middle/local-gate-and-symbolic-cache/design_proxy.hpp"
#include <map>
#include <tuple>
#include <mutex>
#include <limits>
#include <stdexcept>

namespace carrier {
namespace {
std::mutex cache_mutex;
using FamilyKey=std::array<Real,8>;
using DesignKey=std::tuple<FamilyKey,Real,Real,std::optional<Real>>;
optimization::PhaseDesignCache<FamilyKey, PhaseFamily> families;
optimization::PhaseDesignCache<DesignKey, PhaseDesign> designs;
FamilyKey family_key(const DynamicsParameters& p) {
    FamilyKey key{p.beta,p.gamma,p.total,p.ground,p.gain[0],p.gain[1],p.gain[2],p.gain[3]};
    for(const auto& value:key) (void)Number(value);
    return key;
}

std::pair<Integer,Integer> decimal_fraction(Real value) {
    const auto exact=exact_decimal(value);
    if(!exact) throw std::domain_error("non-finite period");
    return {numerator(*exact),denominator(*exact)};
}
}

Real wrap_phase(const Real& phase) {
    (void)Number(phase);
    const Real pi = std::numbers::pi_v<Real>;
    const Real two_pi = 2*pi;
    Real value = std::fmod(phase,two_pi);
    if(value < -pi) value += two_pi;
    if (value > pi) value -= two_pi;
    return value;
}
PhaseFamily::PhaseFamily(const DynamicsParameters& p)
    : beta(p.beta), gamma(p.gamma), total(p.total), ground(p.ground),
      gain_g(p.gain[0]), gain_e(p.gain[1]), gain_p(p.gain[2]+p.gain[3]),
      gain_r(p.gain[2]-p.gain[3]), touches_register(gain_r != 0) {
    if (beta == 1 || gamma <= 0 || ground == 0 || ground == -1)
        throw std::invalid_argument("degenerate dynamics parameters");
    equilibrium = (total-ground)/(1+ground);
    if (equilibrium == 0 || equilibrium == -1) throw std::invalid_argument("zero equilibrium denominator");
    alpha = 1 + gamma/(beta-1);
    c = (1/ground + 1/equilibrium)/2;
    coupling = equilibrium*gain_g + ground*gain_e - gain_p;
    if (coupling == 0 || alpha == 0 || beta == 0 || 1+c == 0)
        throw std::invalid_argument("singular dynamics coupling");
}
PhaseDesign::PhaseDesign(DynamicsParameters p, std::shared_ptr<const PhaseFamily> f)
    : parameters_(std::move(p)), family_(std::move(f)) {
    const auto& x = *family_;
    auto fraction = decimal_fraction(parameters_.period);
    period_numerator_ = std::move(fraction.first); period_denominator_ = std::move(fraction.second);
    const Real pi = std::numbers::pi_v<Real>;
    theta_ = 2*pi/parameters_.period;
    Real root = sqrt(x.gamma);
    Real trace = 2*root*cos(theta_);
    Real k = (2-x.beta-x.alpha-trace)/x.alpha/x.coupling;
    rho_ = (k/x.beta+x.c)/(1+x.c);
    Real m00 = (1-x.beta)-x.alpha*k*x.coupling;
    pa_ = x.alpha*x.coupling;
    pb_ = root*cos(theta_)-m00;
    pc_ = -root*sin(theta_);
    if (pa_ == 0 || pc_ == 0 || (2*period_denominator_) % period_numerator_ == 0)
        throw std::invalid_argument("degenerate phase coordinates");
    amplitude_ = parameters_.amplitude ? *parameters_.amplitude : parameters_.amplitude_epsilon/parameters_.period;
    (void)Number(rho_); (void)Number(amplitude_);
}
std::shared_ptr<const PhaseDesign> PhaseDesign::create(const DynamicsParameters& p, optimization::Policy policy) {
    const auto fk = family_key(p);
    (void)Number(p.period); (void)Number(p.amplitude_epsilon);
    if(p.amplitude) (void)Number(*p.amplitude);
    const DesignKey key{fk,p.period,p.amplitude_epsilon,p.amplitude};
    if (p.period <= 0 || p.amplitude_epsilon <= 0 || (p.amplitude && *p.amplitude <= 0))
        throw std::invalid_argument("period and amplitude must be positive");
    const bool reuse=policy.enabled("0011");
    auto build=[&] {
        auto family=families.get(fk,reuse,[&] {
            return std::shared_ptr<const PhaseFamily>(new PhaseFamily(p));
        });
        return std::shared_ptr<const PhaseDesign>(new PhaseDesign(p,std::move(family)));
    };
    // OFF neither reads nor modifies shared caches.
    if(!reuse)return build();
    std::lock_guard lock(cache_mutex);
    families.prune();designs.prune();
    return designs.get(key,true,build);
}
bool PhaseDesign::closed_form() const { return family_->gamma == 1 && !family_->touches_register; }
Real PhaseDesign::rotation(const Integer& cycles) const {
    // Reduce in integer arithmetic even for a non-integral decimal period.
    // Converting a huge cycle counter to float32 first loses its residue.
    Integer reduced = ((cycles % period_numerator_)*period_denominator_) % period_numerator_;
    Real fraction = decimal_value(Rational(reduced)/period_numerator_);
    return wrap_phase(Real(fraction*2*std::numbers::pi_v<Real>));
}
std::array<std::array<Real, 2>, 2> PhaseDesign::matrix() const {
    Real m00 = sqrt(family_->gamma)*cos(theta_)-pb_;
    return {{{m00, pa_}, {(m00*(1-family_->alpha)-family_->gamma)/pa_, Real(1-family_->alpha)}}};
}
DesignCacheInfo design_cache_info() {
    std::lock_guard lock(cache_mutex); families.prune(); designs.prune();
    return {designs.size(), families.size()};
}
void clear_design_cache() {
    std::lock_guard lock(cache_mutex); designs.clear(); families.clear();
}
} // namespace carrier
