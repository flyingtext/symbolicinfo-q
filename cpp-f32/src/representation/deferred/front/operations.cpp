#include "contraction/individual/back/owned-key-maps/strategy.hpp"
#include "carrier/representation/deferred/front/operations.hpp"
#include "representation/deferred/middle/power-of-two-modulo/predicate.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace carrier {
namespace {
bool parity(Integer mask) {
    bool odd = false;
    while (mask != 0) { odd = !odd; mask &= mask - 1; }
    return odd;
}
void nonnegative(const Integer& value) {
    if (value < 0) throw std::invalid_argument("bit masks must be nonnegative");
}
Integer unit(std::size_t position) { return Integer(1) << position; }

}

Predicate Predicate::every() { return Predicate(All{}); }
Predicate Predicate::parity(Integer mask, bool odd) {
    nonnegative(mask);
    if (mask == 0 && !odd) return every();
    return Predicate(Parity{std::move(mask), odd});
}
Predicate Predicate::subcube(Integer mask, Integer pattern) {
    nonnegative(mask); nonnegative(pattern);
    return Predicate(Subcube{std::move(mask), std::move(pattern)});
}
Predicate Predicate::between(std::optional<Integer> lower, std::optional<Integer> upper) {
    return Predicate(Range{std::move(lower), std::move(upper)});
}
Predicate Predicate::modulo(Integer modulus, Integer remainder) {
    if (modulus == 0) throw std::invalid_argument("zero modulus");
    return Predicate(Modulo{std::move(modulus), std::move(remainder)});
}
bool Predicate::matches(const Integer& key, optimization::Policy policy) const {
    return std::visit([&](const auto& p) -> bool {
        using P = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<P, All>) return true;
        else if constexpr (std::is_same_v<P, Parity>) return carrier::parity(Integer(key & p.mask)) == p.odd;
        else if constexpr (std::is_same_v<P, Subcube>) return (key & p.mask) == p.pattern;
        else if constexpr (std::is_same_v<P, Range>)
            return (!p.lower || key >= *p.lower) && (!p.upper || key < *p.upper);
        else return optimization::ModuloPredicate::matches(p,key,policy);
    }, data_);
}
bool Predicate::is_all() const { return std::holds_alternative<All>(data_); }
bool Predicate::is_empty() const {
    if (const auto* p = std::get_if<Parity>(&data_)) return p->mask == 0 && p->odd;
    if (const auto* p = std::get_if<Subcube>(&data_)) return (p->pattern & p->mask) != p->pattern;
    if (const auto* p = std::get_if<Range>(&data_)) return p->lower && p->upper && *p->lower >= *p->upper;
    return false;
}

namespace detail {
std::size_t index(const Integer& value) {
    if (value < 0 || value > std::numeric_limits<std::size_t>::max())
        throw std::out_of_range("bit/array offset cannot fit in size_t");
    return value.convert_to<std::size_t>();
}
Integer bit(const Integer& position) { return unit(index(position)); }
ValueTransform modulation(Predicate where, Number operand, Arithmetic arithmetic) {
    switch (arithmetic) {
    case Arithmetic::add: return {std::move(where), 1, std::move(operand)};
    case Arithmetic::subtract: return {std::move(where), 1, -operand};
    case Arithmetic::multiply: return {std::move(where), std::move(operand), 0};
    case Arithmetic::divide: return {std::move(where), Number(1) / operand, 0};
    }
    throw std::invalid_argument("unknown arithmetic operation");
}
Flip flip(Integer target, Integer control) {
    nonnegative(control);
    if ((control & bit(target)) != 0) throw std::invalid_argument("control overlaps target");
    return {std::move(target), std::move(control)};
}
Swap swap(Integer first, Integer second, Integer control) {
    nonnegative(control);
    if ((control & (bit(first) | bit(second))) != 0)
        throw std::invalid_argument("control overlaps swap targets");
    return {std::move(first), std::move(second), std::move(control)};
}
void map_key_in_place(const Operation& operation,Integer& key,bool inverse) {
    optimization::OwnedKeyMap::transform(operation,key,inverse);
}

Integer map_key(const Operation& operation,const Integer& key,bool inverse) {
    auto result=key;map_key_in_place(operation,result,inverse);return result;
}

} // namespace detail
} // namespace carrier
