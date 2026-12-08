#pragma once
#include "carrier/common/execution/compute_backend.hpp"
#include "carrier/common/optimization/flow.hpp"
#include <algorithm>
#include <bit>
namespace carrier::optimization {
using QuadraticStrategy=Strategy<Semantic::deferred,Engine::contraction,const PhaseComputeLayer&,bool>;
class QuadraticPhase final:public QuadraticStrategy {public:bool execute(const PhaseComputeLayer& layer) const override{return std::all_of(layer.spectrum.begin(),layer.spectrum.end(),[](const auto& term){return std::popcount(term.first)<=2;});}};
class GeneralWalshPhase final:public QuadraticStrategy {public:bool execute(const PhaseComputeLayer&) const override{return false;}};
inline const QuadraticStrategy& phase_quadratic(const Policy& p,bool inherited){static const QuadraticPhase quadratic;static const GeneralWalshPhase general;return p.enabled("0109",inherited)?static_cast<const QuadraticStrategy&>(quadratic):general;}
}
