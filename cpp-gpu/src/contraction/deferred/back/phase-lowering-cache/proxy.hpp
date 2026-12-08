#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <functional>
#include <memory>
#include <mutex>
namespace carrier::optimization {
using LoweredLayers=std::shared_ptr<const std::vector<PhaseComputeLayer>>;
using LayerProducer=std::function<LoweredLayers()>;
class PhaseLoweringQuery:public StageAction<Semantic::deferred,Engine::contraction>{public:virtual LoweredLayers get(const LayerProducer&) const=0;};
class CachedPhaseLowering final:public PhaseLoweringQuery {
 mutable std::once_flag once_;mutable LoweredLayers layers_;
public:LoweredLayers get(const LayerProducer& produce) const override{std::call_once(once_,[&]{layers_=produce();});return layers_;}
};
class DirectPhaseLowering final:public PhaseLoweringQuery {public:LoweredLayers get(const LayerProducer& produce) const override{return produce();}};
template<class Layers> LoweredLayers lower_phase_layers(const Layers& source, const Policy& policy){
    std::vector<PhaseComputeLayer> layers;layers.reserve(source.size());
    for(const auto& layer:source){
        PhaseComputeLayer gpu;gpu.output=layer.output;
        if constexpr(requires {layer.numeric_phase;})layer.numeric_phase.each([&](const Integer& mask,const Real& a){gpu.spectrum.emplace_back(mask.template convert_to<std::uint32_t>(),Complex{a,0});});
        for(const auto& [mask,a]:layer.phase.angles)gpu.spectrum.emplace_back(mask.template convert_to<std::uint32_t>(),Complex{a,0});
        for(const auto& [mask,a]:layer.phase.exact_angles)gpu.spectrum.emplace_back(mask.template convert_to<std::uint32_t>(),Complex{a.evaluate(policy),0});
        for(const auto& [mask,a]:layer.log_scales)gpu.spectrum.emplace_back(mask.template convert_to<std::uint32_t>(),Complex{0,a});
        layers.push_back(std::move(gpu));
    }
    return std::make_shared<const std::vector<PhaseComputeLayer>>(std::move(layers));
}
}
