#pragma once
#include "carrier/common/circuit/registry.hpp"
namespace carrier::optimization {
// A shared work allowance bounds candidate generation, not just accepted rewrites.
struct SurveyWork {
    std::size_t remaining;
    bool exhausted=false;
    bool spend(std::size_t n=1) {
        if(n>remaining){exhausted=true;return false;}
        remaining-=n;return true;
    }
};
class DependencyRegions final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    static std::vector<QuantumOperation> execute(const std::vector<QuantumOperation>&,SurveyWork&);
};
class BoundedRewriteSearch final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    static std::vector<QuantumOperation> execute(const std::vector<QuantumOperation>&,SurveyWork&,Policy);
};
class ExactLocalTemplates final : public StageAction<Semantic::deferred,Engine::contraction> {
public:
    static std::optional<CarrierSlice> execute(const CarrierSlice&,SurveyWork&);
};
struct SurveyRegionRewrite { circuit::Rewrite rewrite;std::size_t count=1; };
SurveyRegionRewrite optimize_survey_region(const SliceGraph&,std::size_t,std::size_t);
}
