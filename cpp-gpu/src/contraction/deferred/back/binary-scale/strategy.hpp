#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/complex_arithmetic.hpp"
#include <cmath>
#include <cstdint>
#include <span>
namespace carrier::optimization {
// Scaled is an internal value/exponent pair. Unscaled arithmetic accepts
// exponent-zero inputs; conversion at a policy boundary is the owner's job.
template<bool SeparateExponent>
class BinaryScaleArithmetic final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    template<class Scaled> static Scaled normalize(Scaled x) {
        if constexpr(SeparateExponent) {
            const auto largest=std::max(std::abs(x.value.real),std::abs(x.value.imag));
            if(largest>0) {
                const auto shift=std::ilogb(largest);
                x.value={std::ldexp(x.value.real,-shift),std::ldexp(x.value.imag,-shift)};
                x.exponent+=shift;
            }
        }
        return x;
    }
    template<class Scaled> static Scaled add(Scaled a,Scaled b) {
        if constexpr(!SeparateExponent) return {{a.value.real+b.value.real,a.value.imag+b.value.imag},0};
        if(a.value.real==0 && a.value.imag==0) return b;
        if(b.value.real==0 && b.value.imag==0) return a;
        const auto exponent=std::max(a.exponent,b.exponent);
        auto align=[&](Scaled x) {
            const auto shift=x.exponent-exponent;
            return shift < -160 ? Complex{} : Complex{std::ldexp(x.value.real,int(shift)),std::ldexp(x.value.imag,int(shift))};
        };
        const auto x=align(a),y=align(b);
        return normalize(Scaled{{x.real+y.real,x.imag+y.imag},exponent});
    }
    template<class Scaled> static Scaled multiply(Scaled a,Scaled b) {
        a=normalize(a);b=normalize(b);
        return normalize(Scaled{finite_complex_product(a.value,b.value),a.exponent+b.exponent});
    }
    static int tensor_shift(Real largest) {
        if constexpr(SeparateExponent) {
            if(largest>0) {
                const auto shift=std::ilogb(largest);
                if(shift < -16 || shift > 16) return shift;
            }
        }
        return 0;
    }
    static bool tensor(std::span<Complex> values,Real largest,std::int64_t& exponent) {
        const auto shift=tensor_shift(largest);
        if(!shift) return false;
        for(auto& value:values) value={std::ldexp(value.real,-shift),std::ldexp(value.imag,-shift)};
        exponent+=shift;return true;
    }
    template<class Cells>
    static bool lane(Cells& values,std::size_t lane,Real largest,std::int64_t& exponent) {
        const auto shift=tensor_shift(largest);
        if(!shift) return false;
        for(auto& value:values) {
            value.real[lane]=std::ldexp(value.real[lane],-shift);
            value.imag[lane]=std::ldexp(value.imag[lane],-shift);
        }
        exponent+=shift;return true;
    }
};
using SeparatedBinaryScale=BinaryScaleArithmetic<true>;
using UnscaledArithmetic=BinaryScaleArithmetic<false>;
// Capture the immutable owner choice for every arithmetic consumer.
class BinaryScaleStrategy final : public StageAction<Semantic::deferred,Engine::contraction> {
    const bool separated_;
public:
    explicit BinaryScaleStrategy(const Policy& policy)
        :separated_(policy.enabled("0080")){}
    template<class Scaled> Scaled add(Scaled a,Scaled b) const {
        return separated_?SeparatedBinaryScale::add(a,b):UnscaledArithmetic::add(a,b);
    }
    template<class Scaled> Scaled multiply(Scaled a,Scaled b) const {
        return separated_?SeparatedBinaryScale::multiply(a,b):UnscaledArithmetic::multiply(a,b);
    }
    bool tensor(std::span<Complex> values,Real largest,std::int64_t& exponent) const {
        return separated_?SeparatedBinaryScale::tensor(values,largest,exponent):false;
    }
    template<class Cells> bool lane(Cells& values,std::size_t lane,Real largest,std::int64_t& exponent) const {
        return separated_?SeparatedBinaryScale::lane(values,lane,largest,exponent):false;
    }
};

// Hybrid and shader values use a fractional mantissa, unlike CPU tensors.
// Keep this convention explicit rather than changing rounding boundaries.
template<bool SeparateExponent>
class FractionalScaleArithmetic final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    template<class Scaled> static Scaled normalize(Scaled x) {
        const auto largest=std::max(std::abs(x.value.real),std::abs(x.value.imag));
        if(!std::isfinite(largest))
            throw std::overflow_error("CPU hybrid slice produced a non-finite value");
        if constexpr(SeparateExponent) {
            if(largest>0 && (largest<0.5f || largest>=1.0f)) {
                int shift;std::frexp(largest,&shift);
                x.value={std::ldexp(x.value.real,-shift),std::ldexp(x.value.imag,-shift)};
                x.exponent+=shift;
            }
        }
        return x;
    }
    template<class Scaled> static Scaled multiply(Scaled a,Scaled b) {
        return normalize(Scaled{finite_complex_product(a.value,b.value),a.exponent+b.exponent});
    }
    template<class Scaled> static Scaled add(Scaled a,Scaled b) {
        if constexpr(!SeparateExponent)
            return normalize(Scaled{{a.value.real+b.value.real,a.value.imag+b.value.imag},0});
        if(a.value.real==0 && a.value.imag==0)return b;
        if(b.value.real==0 && b.value.imag==0)return a;
        const auto exponent=std::max(a.exponent,b.exponent);
        auto align=[&](Scaled x) {
            const auto shift=x.exponent-exponent;
            return shift < -160 ? Complex{} : Complex{std::ldexp(x.value.real,int(shift)),std::ldexp(x.value.imag,int(shift))};
        };
        const auto x=align(a),y=align(b);
        return normalize(Scaled{{x.real+y.real,x.imag+y.imag},exponent});
    }
};
using SeparatedFractionalScale=FractionalScaleArithmetic<true>;
class FractionalScaleStrategy final : public StageAction<Semantic::deferred,Engine::contraction> {
    const bool separated_;
public:
    explicit FractionalScaleStrategy(const Policy& policy)
        :separated_(policy.enabled("0080")){}
    bool separated() const noexcept {return separated_;}
    template<class Scaled> Scaled one() const {
        return separated_?Scaled{{0.5f,0},1}:Scaled{{1,0},0};
    }
    template<class Scaled> Scaled normalize(Scaled value) const {
        return separated_?FractionalScaleArithmetic<true>::normalize(value):FractionalScaleArithmetic<false>::normalize(value);
    }
    template<class Scaled> Scaled add(Scaled a,Scaled b) const {
        return separated_?FractionalScaleArithmetic<true>::add(a,b):FractionalScaleArithmetic<false>::add(a,b);
    }
    template<class Scaled> Scaled multiply(Scaled a,Scaled b) const {
        return separated_?FractionalScaleArithmetic<true>::multiply(a,b):FractionalScaleArithmetic<false>::multiply(a,b);
    }
};

}
