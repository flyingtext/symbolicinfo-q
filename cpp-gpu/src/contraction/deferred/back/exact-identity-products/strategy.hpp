#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/numeric/number.hpp"
#include <optional>
#include "carrier/common/numeric/complex_arithmetic.hpp"
namespace carrier::optimization {
// Inputs are finite Number values. The caller handles integer/integer first.
// Numeric promotion is retained even when no multiplication is necessary.
class StructuralProduct final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    static std::optional<Number> evaluate(const Number& a,const Number& b,bool complex) {
        if(a.is_zero() || b.is_zero())return complex?Number(Complex{0,0}):Number(Real(0));
        if(a.is_one())return complex?Number(b.complex()):Number(b.real());
        if(b.is_one())return complex?Number(a.complex()):Number(a.real());
        return {};
    }
};
class ProductArithmetic final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    static Number multiply(const Number& a,const Number& b,bool identities) {
        if(a.is_integer() && b.is_integer())
            return Integer(std::get<Integer>(a.value())*std::get<Integer>(b.value()));
        const bool complex=std::holds_alternative<Complex>(a.value()) || std::holds_alternative<Complex>(b.value());
        if(identities) {
            if(auto value=StructuralProduct::evaluate(a,b,complex))return *value;
        } else if((a.is_integer() && b.is_zero()) || (b.is_integer() && a.is_zero())) {
            // The exact mixed zero product is defined even when the integer is
            // outside Real's range. Multiply in Integer before numeric promotion.
            const auto& integer=std::get<Integer>((a.is_integer()?a:b).value());
            const Number exact{Integer(integer*Integer(0))};
            return complex?Number(exact.complex()):Number(exact.real());
        }
        if(complex) {
            auto x=a.complex(),y=b.complex();
            return finite_complex_product(x,y);
        }
        return Real(a.real()*b.real());
    }
};

}
