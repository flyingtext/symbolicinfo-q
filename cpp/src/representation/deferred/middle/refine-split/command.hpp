#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/representation/deferred/middle/adaptive_factor.hpp"
namespace carrier::optimization {
class DecompositionCommand : public StageAction<Semantic::deferred,Engine::representation> {
public:
    virtual std::vector<AdaptiveFactor> execute(const AdaptiveFactor&,const RepresentationPolicy&) const=0;
};
class ExactDecomposition final : public DecompositionCommand {
public:
    std::vector<AdaptiveFactor> execute(const AdaptiveFactor&,const RepresentationPolicy&) const override;
};
class UnsplitFactor final : public DecompositionCommand {
public:
    std::vector<AdaptiveFactor> execute(const AdaptiveFactor& source,const RepresentationPolicy& policy) const override {return {source.with_optimizations(policy.optimizations)};}
};
}
