#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/individual/back/diagonal_mixer_kernel.hpp"
namespace carrier::optimization {
class PhaseStream final : public StageAction<Semantic::individual,Engine::contraction> {
public:
 static std::size_t block_width(bool gpu_queries,std::size_t width);
 std::vector<Number> execute(const DiagonalMixerKernel&,const std::vector<Integer>&)const;
};
}
