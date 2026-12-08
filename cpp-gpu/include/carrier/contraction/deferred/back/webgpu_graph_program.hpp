#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/contraction/deferred/back/dense_program.hpp"
#include "carrier/common/execution/compute_backend.hpp"
namespace carrier {
// Immutable graph layout; the executor owns a synchronized resident GPU arena.
class WebGpuGraphProgram final : public std::enable_shared_from_this<WebGpuGraphProgram>, public optimization::StageAction<optimization::Semantic::deferred,optimization::Engine::contraction> {
public:
    static std::shared_ptr<const WebGpuGraphProgram> compile(const DenseKernel::Scopes&,
        const std::vector<DenseProgram::Step>&,const std::vector<std::size_t>&,optimization::Policy policy = {});
    std::optional<std::vector<AdaptiveFactor>> execute(const std::vector<AdaptiveFactor>&,const RepresentationPolicy&) const;
    std::size_t arena_cells() const {return graph_.cells;}
private:
    std::optional<std::vector<AdaptiveFactor>> execute_prepared(const std::vector<AdaptiveFactor>&,const RepresentationPolicy&) const;
    std::vector<DenseProgram::Step> source_steps_;
    std::vector<std::size_t> source_roots_;
    DenseComputeGraph graph_;
    DenseKernel::Scopes scopes_;
    std::vector<std::pair<std::uint32_t,std::uint32_t>> inputs_;
    std::vector<std::vector<Integer>> outputs_;
    std::size_t work_=0;
};
}
