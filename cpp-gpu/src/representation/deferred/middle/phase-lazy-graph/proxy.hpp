#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include "carrier/representation/deferred/back/factor_graph.hpp"
#include <atomic>
#include <functional>
#include <memory>
namespace carrier::optimization {
using GraphProducer=std::function<FactorGraph()>;
class PhaseGraphSource:public StageAction<Semantic::deferred,Engine::representation>{public:virtual std::shared_ptr<const FactorGraph> get() const=0;virtual bool ready() const=0;};
class DeferredPhaseGraph final:public PhaseGraphSource {
    GraphProducer produce_;mutable std::shared_ptr<const FactorGraph> graph_;
public:
    explicit DeferredPhaseGraph(GraphProducer p):produce_(std::move(p)){}
    bool ready() const override{return bool(std::atomic_load(&graph_));}
    std::shared_ptr<const FactorGraph> get() const override{
        if(auto existing=std::atomic_load(&graph_))return existing;
        auto candidate=std::make_shared<const FactorGraph>(produce_());
        std::shared_ptr<const FactorGraph> expected;
        if(std::atomic_compare_exchange_strong(&graph_,&expected,candidate))return candidate;
        return expected;
    }
};
class EagerPhaseGraph final:public PhaseGraphSource {
    std::shared_ptr<const FactorGraph> graph_;
public:
    explicit EagerPhaseGraph(GraphProducer p):graph_(std::make_shared<const FactorGraph>(p())){}
    bool ready() const override{return true;}
    std::shared_ptr<const FactorGraph> get() const override{return graph_;}
};
inline std::shared_ptr<const PhaseGraphSource> phase_graph_source(GraphProducer produce,const Policy& policy){
    if(policy.enabled("0102"))return std::make_shared<DeferredPhaseGraph>(std::move(produce));
    return std::make_shared<EagerPhaseGraph>(std::move(produce));
}
}
