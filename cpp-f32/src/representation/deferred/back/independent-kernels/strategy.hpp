#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "representation/deferred/back/compressed-state-evolution/kernel.hpp"
#include <set>
namespace carrier::optimization {
class IndependentKernels final : public StageAction<Semantic::deferred,Engine::representation> {
public:
    static void validate(const std::vector<Gate>& gates) {
        std::set<Integer> targets;
        for(const auto& g:gates) {
            if(g.targets().size()!=1 || !targets.insert(g.targets()[0]).second)
                throw std::invalid_argument("independent batch requires distinct single-qubit targets");
        }
    }
    template<class Builder> static DecisionDiagram execute(Builder& b,const DecisionDiagram& source,const std::vector<Gate>& gates) {
        auto root=b.import(source);
        for(const auto& gate:gates)root=act_compressed_root(b,source.variables(),root,gate);
        return b.finish(source.variables(),root);
    }
};
}
