#pragma once
#include "carrier/common/optimization/flow.hpp"
#include "carrier/common/optimization/policy.hpp"
#include <array>
#include <cstddef>
namespace carrier::optimization {
struct WorkspaceRequest {std::size_t bytes,capacity;};
using WorkspaceStrategy=Strategy<Semantic::deferred,Engine::contraction,WorkspaceRequest,bool>;
class ReusePhaseWorkspace final:public WorkspaceStrategy {public:bool execute(WorkspaceRequest r) const override{return r.bytes>r.capacity;}};
class FreshPhaseWorkspace final:public WorkspaceStrategy {public:bool execute(WorkspaceRequest) const override{return true;}};
inline const WorkspaceStrategy& phase_workspace_strategy(const Policy& p){static const ReusePhaseWorkspace reuse;static const FreshPhaseWorkspace fresh;return p.enabled("0126")?static_cast<const WorkspaceStrategy&>(reuse):fresh;}
template<class Buffer> class PhaseWorkspace {
    std::array<Buffer,6> buffers_{};
    std::array<std::size_t,6> capacities_{};
public:
    template<class Allocate> Buffer& acquire(std::size_t index,std::size_t bytes,const Policy& policy,Allocate&& allocate){
        auto& resource=buffers_.at(index);auto& capacity=capacities_.at(index);
        if(phase_workspace_strategy(policy).execute({bytes,capacity})){
            resource=allocate(bytes);capacity=bytes;
        }
        return resource;
    }
};
}
