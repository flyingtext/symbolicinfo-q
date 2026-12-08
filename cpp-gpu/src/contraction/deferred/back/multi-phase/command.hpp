#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <cstddef>
namespace carrier::optimization {
using LayerStorageStrategy=Strategy<Semantic::deferred,Engine::contraction,std::size_t,bool>;
class ReuseLayerStorage final:public LayerStorageStrategy {public:bool execute(std::size_t) const override{return false;}};
class FreshLayerStorage final:public LayerStorageStrategy {public:bool execute(std::size_t layer) const override{return layer!=0;}};
inline const LayerStorageStrategy& layer_storage(const Policy& p){static const ReuseLayerStorage reuse;static const FreshLayerStorage fresh;return p.enabled("0151")?static_cast<const LayerStorageStrategy&>(reuse):fresh;}
template<class State,class Layers,class Phase,class Mix>
void execute_phase_layers(State& state,const Layers& layers,const Policy& policy,Phase phase,Mix mix){
    const auto& storage=layer_storage(policy);
    for(std::size_t l=0;l<layers.size();++l){
        if(storage.execute(l)){State fresh(state);state.swap(fresh);}
        if(l)phase(layers[l],state);
        mix(state,layers[l].output);
    }
}
}
