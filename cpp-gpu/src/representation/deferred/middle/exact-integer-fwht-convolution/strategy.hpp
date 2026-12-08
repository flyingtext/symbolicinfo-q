#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/middle/walsh_spectrum.hpp"
namespace carrier::optimization {
using EmbeddedCoefficients=std::vector<std::pair<Integer,const Number*>>;
using IntegerConvolutionResult=std::optional<std::map<Integer,Number>>;
struct IntegerConvolutionRequest {
    const EmbeddedCoefficients& left;
    const EmbeddedCoefficients& right;
    const std::vector<std::size_t>& active;
    bool integers;
    Policy policy{};
};
using IntegerConvolutionStrategy=Strategy<Semantic::deferred,Engine::representation,IntegerConvolutionRequest,IntegerConvolutionResult>;
class ExactIntegerTransform final : public IntegerConvolutionStrategy {
public:
    IntegerConvolutionResult execute(IntegerConvolutionRequest) const override;
};
class DirectConvolutionFallback final : public IntegerConvolutionStrategy {
public:
    IntegerConvolutionResult execute(IntegerConvolutionRequest) const override {return {};}
};
inline IntegerConvolutionResult integer_convolution(IntegerConvolutionRequest request,const Policy& policy) {
    request.policy=policy;
    if(!policy.enabled("0003"))return DirectConvolutionFallback{}.execute(request);
    return ExactIntegerTransform{}.execute(request);
}
}
