#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
namespace carrier::optimization {
struct PhaseDirectRequest {const CircuitSliceProgram& program;std::size_t extra_bytes;bool point_queries;Policy policy;};
using PhaseDirectStrategy=Strategy<Semantic::individual,Engine::contraction,PhaseDirectRequest,std::shared_ptr<DiagonalMixerKernel>>;
class BuildPhaseDirect final:public PhaseDirectStrategy {public:std::shared_ptr<DiagonalMixerKernel> execute(PhaseDirectRequest r) const override{return DiagonalMixerKernel::compile_impl(r.program,r.extra_bytes,r.point_queries,r.policy);}};
class GeneralAmplitude final:public PhaseDirectStrategy {public:std::shared_ptr<DiagonalMixerKernel> execute(PhaseDirectRequest) const override{return {};}};
inline const PhaseDirectStrategy& phase_direct(const Policy& p){static const BuildPhaseDirect direct;static const GeneralAmplitude general;return p.enabled("0101")?static_cast<const PhaseDirectStrategy&>(direct):general;}
}
