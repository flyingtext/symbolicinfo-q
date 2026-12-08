#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <cstdlib>
namespace carrier::optimization {
using ProductWires=std::span<const std::array<Complex,2>>;
using UniformInputStrategy=Strategy<Semantic::deferred,Engine::contraction,ProductWires,std::optional<Complex>>;
class SeparateProductInput final : public UniformInputStrategy {
public:
    std::optional<Complex> execute(ProductWires) const override {return std::nullopt;}
};
class FusedUniformInput final : public UniformInputStrategy {
public:
    std::optional<Complex> execute(ProductWires input) const override {
        if(!std::all_of(input.begin(),input.end(),[](const auto& wire){return wire[0]==wire[1];})) return {};
        Complex product{1,0};
        for(const auto& wire:input) {
            const auto a=product,b=wire[0];
            product={Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};
        }
        return product;
    }
};
inline std::optional<Complex> uniform_input(ProductWires input,const Policy& policy) {
    const char* option=std::getenv("CARRIER_PHASE_FUSE_INPUT");
    static const FusedUniformInput optimized;
    static const SeparateProductInput reference;
    const UniformInputStrategy& strategy=policy.enabled("0121",!option || std::string_view(option)!="0")
        ?static_cast<const UniformInputStrategy&>(optimized):reference;
    return strategy.execute(input);
}
}
