#pragma once
#include "carrier/common/numeric/number.hpp"
#include <stdexcept>
#include <boost/math/special_functions/fpclassify.hpp>

namespace carrier {
// Only this numerical failure permits an independent contraction retry.
class InvalidBornMass final : public std::domain_error {
public:
    explicit InvalidBornMass(const std::string& message) : std::domain_error(message) {}
};
inline Real checked_born_mass(const Number& number, const char* context) {
    const auto value = number.complex();
    if (!boost::math::isfinite(value.real) || !boost::math::isfinite(value.imag))
        throw InvalidBornMass(std::string(context) + ": non-finite value=" + number.str());
    const Real tolerance = (64*std::numeric_limits<Real>::epsilon()) * (1 + abs(value.real));
    if (abs(value.imag) > tolerance || value.real < -tolerance)
        throw InvalidBornMass(std::string(context) + ": value=" + number.str()
                              + ", tolerance=" + Number(tolerance).str());
    return value.real < 0 ? Real(0) : value.real;
}
} // namespace carrier
