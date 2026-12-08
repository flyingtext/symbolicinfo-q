#include "carrier/contraction/deferred/back/output-facts/proxy.hpp"
#pragma once
#include "carrier/contraction/deferred/back/arity-kernel/strategy.hpp"
#include "carrier/contraction/deferred/back/classified-kernel/strategy.hpp"
#include "carrier/contraction/deferred/back/float_tensor_class.hpp"
namespace carrier::optimization {
// Projection addresses and input pointers are resolved once per tensor, not per
// cell. Fixed arities allow the C++ compiler to unroll the inner loop.
struct ArityFloatKernel {
    static Complex seed(Complex b) {
        return {b.real - signed_zero_product(0, b.imag), b.imag + signed_zero_product(0, b.real)};
    }
    template <std::size_t Arity, bool Classified, class Projection>
    static FloatTensorClass run(std::span<const Complex *const> inputs,
                                std::span<const FloatTensorClass> classes,
                                const std::vector<Projection> &projections, std::size_t axis,
                                std::span<Complex> output, Real &largest,bool fused) {
        const OutputFacts collector(fused);
        auto observe=[&](Complex z){largest=std::max({largest,std::abs(z.real),std::abs(z.imag)});};
        const auto count = Arity ? Arity : inputs.size(), mask = axis - 1;
        FloatTensorClass result;
        result.unit = false;
        for (const auto &c : classes)
            result.real &= c.real;
        for (std::size_t key = 0; key < output.size(); ++key) {
            const auto low = (key & mask) | ((key & ~mask) << 1), high = low | axis;
            // Preserve the scalar executor's signed-zero behavior of 1 * input.
            Complex a = seed(inputs[0][projections[0].at(low)]);
            Complex b = seed(inputs[0][projections[0].at(high)]);
            for (std::size_t j = 1; j < count; ++j) {
                const auto x = inputs[j][projections[j].at(low)], y = inputs[j][projections[j].at(high)];
                if constexpr (Classified) {
                    if (a.real == 0 && a.imag == 0 && b.real == 0 && b.imag == 0)
                        break;
                    a = classes[j].multiply(a, x);
                    b = classes[j].multiply(b, y);
                } else {
                    a = {a.real * x.real - a.imag * x.imag, a.real * x.imag + a.imag * x.real};
                    b = {b.real * y.real - b.imag * y.imag, b.real * y.imag + b.imag * y.real};
                }
            }
            output[key] = {a.real + b.real, a.imag + b.imag};
            collector.write_with(output[key],observe);
        }
        collector.finish_with(output,observe);
        return result;
    }
    template <class Projection>
    static FloatTensorClass execute(std::span<const Complex *const> inputs,
                                    std::span<const FloatTensorClass> classes,
                                    const std::vector<Projection> &projections, std::size_t axis,
                                    std::span<Complex> output, Real &largest,Policy policy = {}) {
        const bool classified = classification(policy).execute(
            std::any_of(classes.begin() + 1, classes.end(), [](auto c) { return c.real || c.unit; }));
        auto dispatch = [&]<bool Classified>() {
            return dispatch_arity(inputs.size(),policy,[&]<std::size_t Arity>() {
                return run<Arity,Classified>(inputs,classes,projections,axis,output,largest,policy.enabled("0161"));
            });
        };
        return classified ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
    }
};

}
