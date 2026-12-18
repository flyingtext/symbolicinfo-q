#pragma once
#include "carrier/common/numeric/binary_scale.hpp"
#include "carrier/contraction/deferred/back/exact-identity-products/operation.hpp"

namespace carrier::detail {
// Keep the exponent outside Number until an absolute result is requested.
// Pure integer products stay in the arbitrary precision domain.
class ScalarProduct {
    Number value_=1;
    std::int64_t exponent_=0;

    Number normalize(const Number& value) {
        if(value.is_zero()) return value;
        const int shift=BinaryScale::exponent(value);
        exponent_+=shift;
        return BinaryScale::apply(value,shift);
    }
public:
    void multiply(const Number& rhs,const optimization::NumberProduct& product) {
        if(value_.is_zero() || rhs.is_one()) return;
        if(rhs.is_zero()) {value_=0;exponent_=0;return;}
        if(value_.is_one() && !exponent_) {value_=rhs;return;}
        if(value_.is_integer() && rhs.is_integer() && !exponent_) {
            value_=product(value_,rhs);
            return;
        }
        const auto left=normalize(value_);
        value_=product(left,normalize(rhs));
    }
    Number absolute() const {
        constexpr auto limit=std::numeric_limits<int>::max();
        if(exponent_>limit || exponent_<-limit) throw std::overflow_error("scalar exponent out of range");
        return BinaryScale::apply(value_,-static_cast<int>(exponent_));
    }
    // Frontier consumers take a vector of ordinary factors. Represent a large
    // scale as exact powers of two so copies and conversions keep its meaning.
    template<class Emit> void emit(Emit append) const {
        constexpr int step=std::numeric_limits<Real>::max_exponent/2;
        auto remaining=exponent_;
        while(remaining>step || remaining<-step) {
            const int chunk=remaining>0?step:-step;
            append(Number(std::scalbn(Real(1),chunk)));
            remaining-=chunk;
        }
        append(BinaryScale::apply(value_,-static_cast<int>(remaining)));
    }
};
}
