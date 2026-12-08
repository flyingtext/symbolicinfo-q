#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/common/numeric/number.hpp"
#include <algorithm>
#include <array>
#include <span>
#include <vector>
#include <cstdlib>
#include <string_view>
namespace carrier::optimization {
using RxMatrices=std::span<const std::array<Complex,4>>;
using RxBoundaryStrategy=Strategy<Semantic::individual,Engine::contraction,RxMatrices,std::vector<Complex>>;
// Empty weights select the existing per-axis general boundary contraction.
class GeneralRxBoundary final : public RxBoundaryStrategy {
public:
    std::vector<Complex> execute(RxMatrices) const override { return {}; }
};
class DistanceRxBoundary final : public RxBoundaryStrategy {
public:
    std::vector<Complex> execute(RxMatrices matrices) const override {
        if(matrices.empty()) return {};
        const auto& m=matrices.front();
        if(m[0]!=m[3] || m[1]!=m[2] || m[0].imag!=0 || m[1].real!=0 ||
           !std::all_of(matrices.begin(),matrices.end(),[&](const auto& other){return other==m;})) return {};
        const auto mul=[](const Complex& a,const Complex& b) {
            return Complex{Real(a.real*b.real-a.imag*b.imag),Real(a.real*b.imag+a.imag*b.real)};
        };
        const auto width=matrices.size();
        std::vector<Complex> diagonal(width+1,Complex{1,0}),off(width+1,Complex{1,0}),result(width+1);
        for(std::size_t i=1;i<=width;++i) {diagonal[i]=mul(diagonal[i-1],m[0]);off[i]=mul(off[i-1],m[1]);}
        for(std::size_t d=0;d<=width;++d) result[d]=mul(diagonal[width-d],off[d]);
        return result;
    }
};
inline std::vector<Complex> distance_weights(RxMatrices matrices,const Policy& policy) {
    // Preserve the old environment switch only when no explicit choice exists.
    const char* option=std::getenv("CARRIER_PHASE_RX_DISTANCE");
    const bool enabled=policy.enabled("0120",!option || std::string_view(option)!="0");
    static const DistanceRxBoundary optimized;
    static const GeneralRxBoundary reference;
    const RxBoundaryStrategy& strategy=enabled?static_cast<const RxBoundaryStrategy&>(optimized):reference;
    return strategy.execute(matrices);
}
}
