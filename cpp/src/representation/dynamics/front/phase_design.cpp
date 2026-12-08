#include "carrier/representation/dynamics/front/phase_design.hpp"
#include <boost/math/constants/constants.hpp>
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
std::string text(const Real& value) {
    (void)Number(value); // Reject NaN/Inf before constructing cache keys.
    return value.str(std::numeric_limits<Real>::max_digits10, std::ios_base::scientific);
}
FamilyKey family_key(const DynamicsParameters& p) {
    FamilyKey key{p.beta,p.gamma,p.total,p.ground,p.gain[0],p.gain[1],p.gain[2],p.gain[3]};
    for(const auto& value:key) (void)Number(value);
    return key;
}

Integer decimal_integer(const std::string& digits) {
    Integer result = 0;
    for (char digit : digits) { result *= 10; result += digit-'0'; }
    return result;
}
Integer power10(Integer exponent) {
    Integer result = 1, base = 10;
    while (exponent > 0) {
        if ((exponent & 1) != 0) result *= base;
        exponent >>= 1;
        if (exponent != 0) base *= base;
    }
    return result;
}
std::pair<Integer, Integer> decimal_fraction(const Real& value) {
    const auto encoded = text(value);
    const auto e = encoded.find('e');
    auto exponent_text = encoded.substr(e+1);
    bool negative = exponent_text.front() == '-';
    if (exponent_text.front() == '+' || negative) exponent_text.erase(0, 1);
    Integer exponent = decimal_integer(exponent_text);
    if (negative) exponent = -exponent;
    std::string digits;
    for (char digit : encoded.substr(0, e)) if (digit != '.') digits.push_back(digit);
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    exponent -= Integer(digits.size()-1);
    Integer numerator = decimal_integer(digits), denominator = 1;
    if (exponent >= 0) numerator *= power10(exponent);
    else denominator = power10(Integer(-exponent));
    Integer a = numerator, b = denominator;
    while (b != 0) { Integer remainder = a % b; a = b; b = remainder; }
    return {Integer(numerator/a), Integer(denominator/a)};
}
}

Real wrap_phase(const Real& phase) {
    (void)Number(phase);
    const Real pi = boost::math::constants::pi<Real>();
    const Real two_pi = 2*pi;
    Real value = phase - two_pi * floor(phase/two_pi);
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
    const Real pi = boost::math::constants::pi<Real>();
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
    // Converting a huge cycle counter to a 100-digit Real first loses its residue.
    Integer reduced = ((cycles % period_numerator_)*period_denominator_) % period_numerator_;
    Real fraction = Real(reduced.str())/Real(period_numerator_.str());
    return wrap_phase(Real(fraction*2*boost::math::constants::pi<Real>()));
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
