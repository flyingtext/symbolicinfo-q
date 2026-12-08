#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <functional>
#include "contraction/deferred/back/cut-exchange/kernel.hpp"
namespace carrier::optimization {
using CutExchangeStrategy=Strategy<Semantic::deferred,Engine::contraction,const std::function<void()>&,void>;
class ImproveCutSet final:public CutExchangeStrategy {public:void execute(const std::function<void()>& search) const override {search();}};
class KeepGreedyCuts final:public CutExchangeStrategy {public:void execute(const std::function<void()>&) const override {}};
inline const CutExchangeStrategy& cut_exchange(const Policy& p){static const ImproveCutSet improve;static const KeepGreedyCuts keep;return p.enabled("0167")?static_cast<const CutExchangeStrategy&>(improve):keep;}
}
